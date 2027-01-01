"""Build read-only striped acceleration data. Source checkpoints always remain intact."""
import ctypes as ct
import hashlib
import msvcrt
import os
from pathlib import Path
import struct
from ctypes import wintypes as wt
M = 1024**2
G = 1024**3
block = 2*M
def info(f):
    d = (wt.DWORD * 13)()
    if not ct.windll.kernel32.GetFileInformationByHandle(wt.HANDLE(msvcrt.get_osfhandle(f.fileno())),ct.byref(d)):
        raise ct.WinError()
    return (d[7],(d[11]<<32)|d[12],(d[8]<<32)|d[9],(d[6]<<32)|d[5])
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def marker(src, dest, cycle):
    return struct.pack('<10Q',0x3153454c49544f46,cycle,*info(src),*info(dest))
def check(p,cycle,folder,verify):
    out=folder/(p.name+'.stripe')
    tag=out.with_suffix('.ready')
    if not os.path.lexists(out) and not os.path.lexists(tag): return False
    if (not out.is_file() or not tag.is_file() or out.resolve()!=out or tag.resolve()!=tag
            or tag.stat().st_size != 112):
        raise ValueError('缓存不完整，需先检查文件 '+str(out))
    with p.open('rb') as f, out.open('rb') as g:
        raw=tag.read_bytes()
        if len(raw)!=112 or marker(f,g,cycle)!=raw[:80] or info(g)[2]!=info(f)[2]//(cycle*block)*block:
            raise ValueError('原权重或缓存已变化，请移走旧缓存后重建 '+str(out))
        if verify and digest(out)!=raw[80:].hex(): raise ValueError('缓存校验失败 '+str(out))
    return True


def disk_number(drive):
    """Identify the disk, not the volume serial (two partitions can share a disk)."""
    if len(drive) != 2 or drive[0].upper() not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" or drive[1] != ":":
        raise ValueError("需要本地盘符。")
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE]
    create.restype = wt.HANDLE
    ioctl = kernel.DeviceIoControl
    ioctl.argtypes = [wt.HANDLE, wt.DWORD, ct.c_void_p, wt.DWORD, ct.c_void_p, wt.DWORD,
                      ct.POINTER(wt.DWORD), ct.c_void_p]
    ioctl.restype = wt.BOOL

    class Extent(ct.Structure):
        _fields_ = [("number", wt.DWORD), ("start", ct.c_int64), ("length", ct.c_int64)]

    class Volume(ct.Structure):
        _fields_ = [("count", wt.DWORD), ("disk", Extent)]

    # Query only, no read/write access requested. Reject multi-extent volumes.
    h = create("\\\\.\\" + drive, 0, 3, None, 3, 0, None)
    if h == wt.HANDLE(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        volume, count = Volume(), wt.DWORD()
        if not ioctl(h, 0x560000, None, 0, ct.byref(volume), ct.sizeof(volume), ct.byref(count), None):
            raise ct.WinError(ct.get_last_error())
        if count.value != ct.sizeof(volume) or volume.count != 1:
            raise ValueError(f"无法确认 {drive} 所属的物理硬盘。")
        return volume.disk.number
    finally:
        kernel.CloseHandle(wt.HANDLE(h))


if __name__ == "__main__":
    # Legacy direct invocations also use the verified worker, including --verify.
    import runpy
    runpy.run_path(str(Path(__file__).resolve().with_name("transfer_worker.py")), run_name="__main__")
