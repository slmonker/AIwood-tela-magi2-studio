"""Read ONLY metadata and local ZIP headers. No torch import, unpickling or tensor extraction."""
import argparse, json, math, os, pickletools, stat, tempfile, zipfile
from pathlib import Path

EXTENSIONS = {"ear": ".pyt", "wan": ".pth"}
REQUIRED = {"ear": ("transformers.layers.0.pre_norm.gamma", "decoder.layers.0.bias"),
            "wan": ("encoder.conv1.weight", "conv1.weight")}
MAX_INDEX_BYTES = 2 << 20  # Same bound as the native .tmap reader.

def source_metadata(p, kind):
    resolved = p.resolve(strict=True)
    info = resolved.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("expected a regular " + kind + " archive")
    return {"role": kind, "source_path": str(resolved), "archive_bytes": info.st_size,
            "mtime_ns": str(info.st_mtime_ns), "file_id": f"{info.st_dev}:{info.st_ino}"}

def metadata(raw):
    mark, storage, ordered, rebuild = (object() for _ in range(4))
    allowed = {"collections OrderedDict": ordered, "torch FloatStorage": storage,
               "torch._utils _rebuild_tensor_v2": rebuild}
    stack, memo = [], {}
    def group():
        idx = len(stack) - 1
        while idx >= 0 and stack[idx] is not mark:
            idx -= 1
        if idx < 0: raise ValueError("invalid metadata group")
        result = stack[idx + 1:]
        del stack[idx:]
        return result
    for opcode, val, _ in pickletools.genops(raw):
        op = opcode.name
        if op == "PROTO":
            if val != 2: raise ValueError("unsupported archive protocol")
        elif op == "GLOBAL": stack.append(allowed[val])
        elif op == "MARK": stack.append(mark)
        elif op in ("BINPUT", "LONG_BINPUT"): memo[val] = stack[-1]
        elif op in ("BINGET", "LONG_BINGET"): stack.append(memo[val])
        elif op in ("BINUNICODE", "BININT", "BININT1", "BININT2"): stack.append(val)
        elif op == "EMPTY_DICT": stack.append({})
        elif op == "NEWFALSE": stack.append(False)
        elif op == "EMPTY_TUPLE": stack.append(())
        elif op == "TUPLE": stack.append(tuple(group()))
        elif op in ("TUPLE1","TUPLE2","TUPLE3"):
            size = int(op[-1])
            stack[-size:] = [tuple(stack[-size:])]
        elif op == "BINPERSID":
            tag, kind, key, _, size = stack.pop()
            if tag != "storage" or kind is not storage or not key.isdecimal():
                raise ValueError("only raw float storage is supported")
            stack.append((key, size))
        elif op == "REDUCE":
            args, tag = stack.pop(), stack.pop()
            if tag is ordered and args == (): stack.append({})
            elif tag is rebuild:
                (key, capacity), offset, shape, stride, _, _ = args
                if len(shape) != len(stride) or not 1 <= len(shape) <= 8:
                    raise ValueError("invalid tensor rank")
                for i, d in enumerate(shape):
                    if type(d) is not int or d <= 0 or (d > 1 and stride[i] != math.prod(shape[i+1:])):
                        raise ValueError("noncontiguous storage")
                if offset < 0 or offset + math.prod(shape) > capacity: raise ValueError("invalid storage offset")
                stack.append((key, capacity, offset, shape))
            else: raise ValueError("unsupported reducer")
        elif op in ("SETITEM","SETITEMS"):
            if op == "SETITEM": items = stack[-2:]; del stack[-2:]
            else: items = group()
            if len(items)%2 or type(stack[-1]) is not dict: raise ValueError("invalid dictionary")
            for k,v in zip(items[::2],items[1::2]):
                if type(k) is not str or k in stack[-1]: raise ValueError("invalid or repeated key")
                stack[-1][k] = v
        elif op == "BUILD":
            aux = stack.pop()
            if type(aux) is not dict or list(aux) != ["_metadata"]: raise ValueError("unsupported auxiliary metadata")
        elif op == "STOP" and len(stack)==1 and isinstance(stack[0],dict): return stack[0]
        else: raise ValueError("unsupported metadata instruction "+op)
    raise ValueError("truncated metadata")

def scan(p, kind, inspect_only=False):
    binding = source_metadata(p, kind)
    index = {"__metadata__": binding}
    with zipfile.ZipFile(p) as z:
        info, = [e for e in z.infolist() if e.filename.endswith('/data.pkl')]
        if info.file_size > 2**20: raise ValueError("oversized metadata")
        prefix = info.filename[:-8]
        tensors = metadata(z.read(info))
        if "__metadata__" in tensors: raise ValueError("reserved tensor name")
        for key in REQUIRED[kind]:
            if key not in tensors: raise ValueError("missing "+key)
        offsets = {}
        for name, (key,cap,off,shape) in tensors.items():
            if kind=="wan" and not name.startswith(("encoder.","conv1.")): continue
            if key not in offsets:
                entry = z.getinfo(prefix+"data/"+key)
                if entry.compress_type!=zipfile.ZIP_STORED or entry.file_size!=4*cap: raise ValueError("storage mismatch "+key)
                if inspect_only: offsets[key] = 0
                else:
                    with z.open(entry) as stream:
                        offsets[key] = z.fp.tell()
                    if offsets[key]%4 or offsets[key]+entry.file_size>binding["archive_bytes"]: raise ValueError("bad ZIP offset")
            lo = offsets[key]+4*off
            index[name] = dict(dtype="F32",shape=shape,data_offsets=[lo,lo+4*math.prod(shape)])
    if source_metadata(p, kind) != binding: raise ValueError("archive changed during scan")
    if inspect_only: return len(index)-1
    return index

def cache_matches(target, binding):
    try:
        if not target.is_file() or target.stat().st_size > MAX_INDEX_BYTES: return False
        data = json.loads(target.read_text(encoding="utf8"))
        return (isinstance(data, dict) and data.get("__metadata__") == binding
                and all(key in data for key in REQUIRED[binding["role"]]))
    except (OSError, ValueError, RecursionError):
        return False

def run(kind, inspect_only, source=None):
    if kind not in EXTENSIONS: raise ValueError(kind)
    src = Path(source if source is not None else os.environ.get("TELA_STUDIO_" + kind.upper(), ""))
    if not src.is_absolute() or src.suffix != EXTENSIONS[kind]:
        raise ValueError("expected absolute " + EXTENSIONS[kind] + " path for " + kind)
    if inspect_only: print(kind, scan(src,kind,True), "metadata entries"); return
    cache = Path(__file__).resolve().parents[1] / "cache"
    target = cache / (kind + ".tmap")
    if cache.resolve() != cache or target.is_symlink():
        raise ValueError("refusing redirected tensor map cache")
    binding = source_metadata(src, kind)
    if target.exists() and target.samefile(src):
        raise ValueError("tensor map and source archive must be different files")
    if cache_matches(target, binding): return
    data = scan(src, kind)
    payload = json.dumps(data, separators=(',', ':')).encode("utf8")
    if len(payload) > MAX_INDEX_BYTES: raise ValueError("oversized tensor map")
    cache.mkdir(exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=cache, prefix=kind + "-", suffix=".tmp", delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(payload)
        if source_metadata(src, kind) != data["__metadata__"]:
            raise ValueError("archive changed before tensor map commit")
        tmp.replace(target)
    finally:
        if tmp is not None: tmp.unlink(missing_ok=True)
    print(kind,len(data)-1,"tensor addresses indexed, no tensor data copied")

def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("roles", nargs="*", metavar="ear|wan")
    parser.add_argument("--inspect", action="store_true", help="check metadata without writing an index")
    for kind in EXTENSIONS:
        parser.add_argument("--" + kind + "-file", type=Path, metavar="ABSOLUTE_PATH")
    args = parser.parse_intermixed_args()
    files = {kind: getattr(args, kind + "_file") for kind in EXTENSIONS}
    roles = args.roles or [kind for kind, path in files.items() if path is not None]
    if not roles or any(kind not in EXTENSIONS for kind in roles):
        parser.error("select ear or wan, or supply --ear-file or --wan-file")
    for kind in dict.fromkeys(roles):
        run(kind, args.inspect, files[kind])

if __name__ == "__main__":
    main()
