"""Read verified 2 MiB stripes into FITQ's existing pinned-reader destinations.

Only the isolated Windows render worker installs this adapter. No change to
the vendor tree, its descriptor ownership, tensor format or memory budgets.
"""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, ExitStack
import ctypes as ct
from ctypes import wintypes as wt
import os
from pathlib import Path
import re
import struct
import sys
import threading


BLOCK = 2 << 20
MIN_FILE = 32 << 20
MIN_READ = 256 << 10
LAYERS = range(2, 38)
MAGIC = 0x3153454C49544F46


def _stamp(fd):
    # Match the ready record's Win32 volume serial and file index. st_dev
    # alone may be a 64-bit serial on newer versions of Python.
    import msvcrt
    raw = (wt.DWORD * 13)()
    handle = wt.HANDLE(msvcrt.get_osfhandle(fd))
    if not ct.windll.kernel32.GetFileInformationByHandle(handle, ct.byref(raw)):
        raise ct.WinError()
    if raw[0] & (0x10 | 0x400):  # directory or FILE_ATTRIBUTE_REPARSE_POINT
        raise OSError("Expected a regular file")
    return raw[7], (raw[11] << 32) | raw[12], (raw[8] << 32) | raw[9], (raw[6] << 32) | raw[5]


def _pin(path):
    """Keep an approved cache file read-only and deny writers until close."""
    import msvcrt
    if path.resolve(strict=True) != path:
        raise OSError("Redirected stripe")
    create = ct.WinDLL("kernel32", use_last_error=True).CreateFileW
    create.argtypes = (wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE)
    create.restype = wt.HANDLE
    # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT
    h = create(str(path), 0x80000000, 1, None, 3, 0x00200000, None)
    if h == wt.HANDLE(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(h, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        ct.windll.kernel32.CloseHandle(wt.HANDLE(h))
        raise
    return os.fdopen(fd, "rb", buffering=0)


def _folder(raw):
    p = Path(raw)
    if not re.fullmatch(r"[A-Za-z]:\\TELA-MAGI2-Cache\\v2\\fitq135\\[0-9a-f]{16}", str(p)):
        raise ValueError("Invalid FITQ cache location")
    if p.resolve(strict=True) != p:
        raise ValueError("Redirected FITQ cache")
    return p


def _prepare(stack, root, folder):
    # checkpoint() has already validated the model manifest and dimensions.
    # Never use paths supplied by a marker or bind a cache by filename alone.
    paths = ([root] if root.is_file() else
             [root / f"moe_layer_{i:02}.safetensors" for i in LAYERS])
    stripes = {}
    cycle = None
    for path in paths:
        with path.open("rb", buffering=0) as src:
            original = _stamp(src.fileno())
        if original[2] < MIN_FILE:
            continue
        with _pin(folder / (path.name + ".ready")) as ready:
            if _stamp(ready.fileno())[2] != 112:
                raise ValueError("Missing FITQ marker")
            record = struct.unpack("<10Q32s", ready.read(112))
        ratio = record[1]
        if (record[0] != MAGIC or ratio not in (2, 3, 4, 6, 8, 10, 12)
                or cycle not in (None, ratio) or original != record[2:6]
                or original[0] == record[6] or original in stripes
                or record[8] != original[2] // (BLOCK * ratio) * BLOCK):
            raise ValueError("Mismatched FITQ cache")
        aux = stack.enter_context(_pin(folder / (path.name + ".stripe")))
        if _stamp(aux.fileno()) != record[6:10]:
            raise ValueError("Changed FITQ stripe")
        stripes[original] = (aux.fileno(), record[8])
        cycle = ratio
    if not stripes:
        raise ValueError("No FITQ stripes")
    return stripes, cycle


def _ranges(offset, length, period, capacity, secondary):
    """Yield (target begin, target end, physical offset) for one volume."""
    pos, end = offset, offset + length
    limit = capacity * (period // BLOCK)
    while pos < min(limit, end):
        index, delta = divmod(pos, period)
        cached = delta < BLOCK
        stop = min(end, pos + (BLOCK if cached else period) - delta)
        if cached == secondary:
            yield pos - offset, stop - offset, (index * BLOCK + delta if cached else pos)
        pos = stop
    if pos < end and not secondary:
        yield pos - offset, length, pos


class Reader:
    def __init__(self, mod, pool, stripes, cycle):
        self.original = mod._pread_exact_into
        self.read_range = mod._pread_range_exact
        self.pool, self.stripes, self.period = pool, stripes, cycle * BLOCK
        self.lock = threading.Lock()
        self.primary = self.secondary = self.fallback = 0

    def report(self):
        print(f"[magi2.dual] files={len(self.stripes)} primary_mib={self.primary >> 20} "
              f"secondary_mib={self.secondary >> 20} fallback={self.fallback}",
              file=sys.stderr, flush=True)

    def _copy(self, fd, mv, offset, capacity, second, stop_event, chunk_bytes):
        done = 0
        for lo, hi, pos in _ranges(offset, len(mv), self.period, capacity, second):
            self.read_range(fd, mv[lo:hi], pos, 0, hi - lo, stop_event=stop_event,
                            chunk_bytes=chunk_bytes)
            done += hi - lo
        return done

    def _both(self, fd, aux, mv, offset, capacity, stop_event, chunk_bytes):
        # Spans lying entirely on one drive don't need a thread handoff.
        _, delta = divmod(offset, self.period)
        if offset >= capacity * (self.period // BLOCK) or (delta >= BLOCK and delta + len(mv) <= self.period):
            return self._copy(fd, mv, offset, capacity, False, stop_event, chunk_bytes), 0
        if delta + len(mv) <= BLOCK:
            return 0, self._copy(aux, mv, offset, capacity, True, stop_event, chunk_bytes)
        # Separate executor from the vendor's prefetch pool. Both reads
        # populate disjoint slices, with no additional tensor-sized copy.
        future = self.pool.submit(self._copy, aux, mv, offset, capacity, True, stop_event, chunk_bytes)
        try:
            primary = self._copy(fd, mv, offset, capacity, False, stop_event, chunk_bytes)
        finally:
            # Never let an auxiliary read outlive a failed destination or
            # race a fallback read of the full span from the original.
            wait([future])
        return primary, future.result()

    def read(self, fd, mv, file_offset, *, chunk_bytes=16 << 20, stop_event=None, io_threads=1):
        if len(mv) >= MIN_READ and not self.fallback:
            try:
                item = self.stripes.get(_stamp(fd))
                if item:
                    aux, capacity = item
                    primary, secondary = self._both(fd, aux, mv, file_offset, capacity, stop_event, chunk_bytes)
                    with self.lock:
                        previous = self.secondary
                        self.primary += primary
                        self.secondary += secondary
                        if previous < (1 << 20) <= self.secondary or (previous >> 35) != (self.secondary >> 35):
                            self.report()
                    return
            except InterruptedError:
                raise
            except (OSError, EOFError, ValueError):
                with self.lock:
                    self.fallback += 1
                    self.report()
        return self.original(fd, mv, file_offset, chunk_bytes=chunk_bytes,
                             stop_event=stop_event, io_threads=io_threads)


@contextmanager
def dual_reads(root):
    raw = os.environ.get("TELA_MAGI2_STRIPES")
    if not raw or os.name != "nt":
        yield
        return
    from magi2_fitq.loader import nvme_streamer as nv
    with ExitStack() as stack:
        try:
            stripes, cycle = _prepare(stack, root, _folder(raw))
        except (OSError, ValueError, RuntimeError, struct.error):
            stack.close()
            print("[magi2.dual] files=0 primary_mib=0 secondary_mib=0 fallback=1",
                  file=sys.stderr, flush=True)
            yield
            return
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="fitq-cache"))
        reader = Reader(nv, pool, stripes, cycle)
        nv._pread_exact_into = reader.read
        try:
            yield
        finally:
            nv._pread_exact_into = reader.original
            reader.report()
