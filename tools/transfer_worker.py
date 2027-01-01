"""Windows worker for preparing MAGI-2 stripes or a complete checkpoint.

The UI selects a drive, never a destination path. No existing file is replaced.
Only a verified, closed file is published, so stopping is resumable by shard.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass


def _load_cache():
    # -I omits the script directory. Only use the bundled v1 marker implementation.
    spec = importlib.util.spec_from_file_location(
        "dual_cache", Path(__file__).resolve().with_name("dual_cache.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cache = _load_cache()
INDEX = "model.safetensors.index.json"
NAMES = tuple(f"model-{i:05}-of-00041.safetensors" for i in range(1, 42))
ROLES = ("w4", "i8", "i4c", "w3", "fitq135", "qtip2", "e8p2", "qmix",
         "exl2", "exl3", "exl4", "exlm", "fp8", "nvfp4", "bf16", "gguf")
FITQ = "magi2_fitq_manifest.json"
STRIPE_MIN = 32 * cache.M
CYCLES = (2, 3, 4, 6, 8, 10, 12)
RESERVE = 26 * cache.G
LARGE = 4 * cache.G
CHUNK = 8 * cache.M


class Stopped(Exception):
    pass


class Progress:
    def __init__(self, cancel):
        self.cancel = cancel
        self.done = self.total = self.completed = self.count = 0
        self.next_update = 0

    def check(self):
        if self.cancel is not None and os.path.lexists(self.cancel):
            raise Stopped()

    def send(self, phase, message, *, force=True):
        now = time.monotonic()
        if not force and now < self.next_update:
            return
        self.next_update = now + 0.25
        print(json.dumps(dict(phase=phase, doneBytes=self.done, totalBytes=self.total,
                              completed=self.completed, count=self.count, message=message),
                         ensure_ascii=False), flush=True)


def plain(path, *, folder=False):
    s = path.lstat()
    fn = stat.S_ISDIR if folder else stat.S_ISREG
    if not fn(s.st_mode) or s.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"不支持重定向路径或特殊文件：{path}")
    if path.resolve(strict=True) != path:
        raise ValueError(f"目录与实际路径不符：{path}")
    return s


def directories(path, *, create=False):
    if not path.is_absolute() or ".." in path.parts or len(path.drive) != 2:
        raise ValueError("需要本地硬盘的绝对路径")
    for component in (*reversed(path.parents), path):
        if not os.path.lexists(component):
            if not create:
                return False
            component.mkdir()
        plain(component, folder=True)
    return True


def identity(path):
    plain(path)
    with path.open("rb") as f:
        return cache.info(f)


def unchanged(path, recorded):
    if identity(path) != recorded:
        raise OSError(f"传输期间文件已变更：{path.name}")


def valid_name(name):
    # Match the planner. Treat names from the checkpoint as untrusted leaf names.
    if (not isinstance(name, str) or not name or ".." in name or name.strip() != name
            or name.endswith(".") or re.search(r'[<>:"/\\|?*\x00-\x1f\ud800-\udfff]', name)
            or len(name.encode("utf-16-le")) > 248 * 2
            or re.fullmatch(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]",
                            name.split(".", 1)[0].strip().upper())):
        raise ValueError("请使用模型目录中的普通文件名，不支持子目录、设备名或重定向。")


def read_json(path, limit):
    if plain(path).st_size > limit:
        raise ValueError("分片索引或清单过大")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("读取期间分片索引或清单过大")
    doc = json.loads(data.decode("utf-8-sig"))
    if not isinstance(doc, dict):
        raise ValueError("分片索引或清单格式异常")
    return doc


def fitq_files(index):
    # The library has checked tensor format and quantization metadata already.
    # Never let a changed manifest introduce a different filename or layer set.
    doc = read_json(index, 256 * 1024)
    experts = doc.get("moe_shards")
    if (doc.get("format") != "magi2-fitq2-v1" or doc.get("variant") != "flagship"
            or not isinstance(experts, list) or len(experts) != 36
            or not all(isinstance(x, dict) and type(x.get("layer_idx")) is int for x in experts)):
        raise ValueError("FITQ 清单格式异常，需包含第 02 至 37 层专家")
    layers = {x["layer_idx"]: x for x in experts}
    names = {"core.safetensors": doc.get("core_shard")}
    names.update((f"moe_layer_{n:02}.safetensors", layers.get(n)) for n in range(2, 38))
    for name, entry in names.items():
        if (not isinstance(entry, dict) or entry.get("file") != name
                or type(entry.get("bytes")) is not int or entry["bytes"] < 1
                or not re.fullmatch(r"[0-9a-fA-F]{64}", str(entry.get("sha256", "")))):
            raise ValueError(f"FITQ 清单中的分片信息不符：{name}")
    sizes = {name: entry["bytes"] for name, entry in names.items()}
    total = sum(sizes.values())
    if doc.get("total_bytes") != total or doc.get("total_moe_bytes") != total - sizes["core.safetensors"]:
        raise ValueError("FITQ 清单中的分片大小总和不一致")
    return sizes


@dataclass
class Checkpoint:
    entry: Path
    kind: str
    files: list
    recorded: dict
    legacy: bool

    def folder(self, root, stripe):
        if stripe:
            base = root / "TELA-MAGI2-Cache" / ("v1" if self.legacy else "v2")
        else:
            base = root / "TELA-MAGI2-Models"
        role = base / self.kind
        if self.legacy:
            return role
        # Exact, case-preserving canonical absolute Windows path supplied by the UI.
        return role / hashlib.sha256(str(self.entry).encode("utf-8")).hexdigest()[:16]

    def targets(self, stripe):
        if not stripe:
            return self.files + ([self.entry] if self.entry not in self.files else [])
        if self.legacy:
            return self.files[3:39]
        fitq_shards = self.entry.name.lower() == FITQ
        selected = [p for p in self.files if self.recorded[p][2] >= STRIPE_MIN
                    and not (fitq_shards and p.name == "core.safetensors")]
        if not selected:
            raise ValueError("双盘加速需要至少一个达到 32 MiB 的可缓存权重文件。")
        return selected


def read_model(index, kind):
    if kind not in ROLES or not directories(index.parent):
        raise ValueError("请选择已接入的本机 MAGI-2 主模型。")
    valid_name(index.name)
    recorded = {index: identity(index)}
    if not recorded[index][2] or os.path.lexists(str(index) + ".aria2"):
        raise ValueError("主模型不存在或尚未下载完成。")
    name = index.name.lower()
    legacy = False
    expected = {}
    if kind == "fitq135" and name == FITQ:
        expected = fitq_files(index)
        names = list(expected)
    elif name.endswith(".safetensors.index.json") and kind not in ("fitq135", "gguf"):
        tensors = read_json(index, 64 * cache.M).get("weight_map")
        if not isinstance(tensors, dict) or not tensors:
            raise ValueError("主模型索引缺少 weight_map 分片表。")
        unique = {}
        for leaf in tensors.values():
            # The native reader requires the exact lower-case suffix inside an index.
            if not isinstance(leaf, str) or not leaf.endswith(".safetensors"):
                raise ValueError("主模型分片需是 safetensors 文件。")
            unique[leaf] = None
            if len(unique) > 4096:
                raise ValueError("主模型分片数超出范围。")
        names = list(unique)
        for leaf in names:
            valid_name(leaf)
        if len({n.upper() for n in names}) != len(names):
            raise ValueError("分片文件名存在大小写冲突。")
        legacy = kind in ("w4", "i8") and index.name == INDEX and set(names) == set(NAMES)
        if legacy:
            suffix = ".weight_codebook" if kind == "w4" else ".weight_scale"
            if not any(k.endswith(suffix) for k in tensors):
                raise ValueError("分片索引与所选量化类型不匹配")
            names = list(NAMES)
    elif name.endswith(".gguf" if kind == "gguf" else ".safetensors"):
        return Checkpoint(index, kind, [index], recorded, False)
    else:
        raise ValueError("源文件格式与所选主模型不符。")
    files = [index.parent / n for n in names]
    seen = {recorded[index][:2]}
    for n, file in enumerate(files, 1):
        ident = recorded[file] = identity(file)
        size = ident[2]
        if ident[:2] in seen:
            raise ValueError(f"多个名称指向同一分片：{file.name}")
        seen.add(ident[:2])
        if not size or os.path.lexists(str(file) + ".aria2"):
            raise ValueError(f"分片为空或尚未下载完成：{file.name}")
        if expected and size != expected[file.name]:
            raise ValueError(f"FITQ 分片大小不匹配：{file.name}")
        # A repacked model can retain all 41 names yet move its large tensors.
        # Never reuse the old v1 selection or directory in that case.
        if legacy and (size > LARGE) != (4 <= n <= 39):
            legacy = False
    unchanged(index, recorded[index])
    return Checkpoint(index, kind, files, recorded, legacy)


@dataclass
class Item:
    src: Path
    dst: Path
    size: int
    cycle: int
    original: tuple
    existing: bool


def plan(model, folder, cycle):
    if cycle and cycle not in CYCLES:
        raise ValueError("缓存比例无效")
    recorded = model.recorded
    directories(folder)
    items = []
    for file in model.targets(bool(cycle)):
        size = recorded[file][2]
        dst = folder / (file.name + (".stripe" if cycle else ""))
        exists = os.path.lexists(dst)
        if cycle:
            size = size // (cache.block * cycle) * cache.block
            tag = dst.with_suffix(".ready")
            if os.path.lexists(tag) and plain(tag).st_size != 112:
                raise ValueError(f"已有缓存标记异常：{tag.name}")
        if exists and plain(dst).st_size != size:
            raise ValueError(f"目标文件已存在且大小不同，已保留原文件：{dst.name}")
        if cycle:
            exists = cache.check(file, cycle, folder, False)
        items.append(Item(file, dst, size, cycle, recorded[file], exists))
    return items


@contextmanager
def temporary(folder):
    # Only remove the unique temporary file this invocation actually created.
    plain(folder, folder=True)
    path = folder / (uuid.uuid4().hex + ".partial")
    f = path.open("xb", buffering=0)
    ident = None
    try:
        with f:
            ident = cache.info(f)[:2]
            yield path, f
    finally:
        if ident and os.path.lexists(path) and identity(path)[:2] == ident:
            path.unlink()


def reserve(folder, amount):
    if shutil.disk_usage(folder).free - amount < RESERVE:
        raise OSError("目标盘空间不足，需保留 26 GiB。已完成的分片可以复用。")


def stream(f, item, progress, *, source, output=None):
    chunk = cache.block if source and item.cycle else CHUNK
    stage = "copy" if output else "verify"
    action = "正在复制" if output else ("正在核对源文件" if source else "正在回读校验")
    message = action + " · " + item.src.name
    progress.send(stage, message)
    sha = hashlib.sha256()
    for offset in range(0, item.size, chunk):
        progress.check()
        if output and offset % (128 * cache.M) == 0:
            reserve(item.dst.parent, min(item.size - offset, 128 * cache.M))
        if source and item.cycle:
            f.seek(offset * item.cycle)
        count = min(chunk, item.size - offset)
        buf = f.read(count)
        if len(buf) != count or (output and output.write(buf) != count):
            raise OSError(f"读取或写入不完整：{item.src.name}")
        sha.update(buf)
        progress.done += count
        progress.send(stage, message, force=False)
    return sha.digest()


def verify(item, path, source, expected, progress):
    if plain(path).st_size != item.size:
        raise OSError(f"文件长度不匹配：{item.dst.name}")
    with path.open("rb", buffering=0) as f:
        before = cache.info(f)
        if stream(f, item, progress, source=False) != expected or before != cache.info(f):
            raise OSError(f"SHA-256 回读未通过，未覆盖目标文件：{item.dst.name}")
        if cache.info(source) != item.original:
            raise OSError(f"传输期间源文件已变化：{item.src.name}")
        marker = cache.marker(source, f, item.cycle) + expected if item.cycle else None
    return before, marker


def transfer(item, progress):
    folder = item.dst.parent
    progress.check()
    unchanged(item.src, item.original)
    plain(folder, folder=True)
    with item.src.open("rb", buffering=0) as source:
        if item.existing:
            expected = stream(source, item, progress, source=True)
            info, marker = verify(item, item.dst, source, expected, progress)
            if marker:
                tag = item.dst.with_suffix(".ready")
                if plain(tag).st_size != 112 or tag.read_bytes() != marker:
                    raise OSError(f"已有缓存校验未通过：{item.dst.name}")
            return info
        with temporary(folder) as (partial, out):
            with out:
                expected = stream(source, item, progress, source=True, output=out)
                os.fsync(out.fileno())
            info, marker = verify(item, partial, source, expected, progress)
            progress.check()
            plain(folder, folder=True)
            unchanged(partial, info)
            # Windows rename never replaces an existing destination. Do not
            # accept a cancellation between publishing the stripe and its tag.
            if marker:
                tag = item.dst.with_suffix(".ready")
                with temporary(folder) as (tmp_tag, f):
                    with f:
                        if f.write(marker) != len(marker):
                            raise OSError("无法写入缓存标记")
                        os.fsync(f.fileno())
                    if plain(tmp_tag).st_size != 112 or tmp_tag.read_bytes() != marker:
                        raise OSError("缓存标记回读未通过")
                    partial.rename(item.dst)
                    try:
                        tmp_tag.rename(tag)
                    except Exception:
                        unchanged(item.dst, info)
                        item.dst.unlink()
                        raise
                cache.check(item.src, item.cycle, folder, False)
            else:
                partial.rename(item.dst)
            return info


def run(index, kind, folder, cycle, progress):
    progress.check()
    execute(read_model(index, kind), folder, cycle, progress)


def execute(model, folder, cycle, progress, *, verify_only=False):
    originals = model.recorded
    items = plan(model, folder, cycle)
    if verify_only and any(not item.existing for item in items):
        raise ValueError("目标文件不完整，已停止只读校验。")
    progress.total = sum(i.size * 2 for i in items)
    progress.count = len(items) if cycle else len(model.files)
    required = sum(i.size for i in items if not i.existing)
    if required:
        reserve(Path(folder.anchor), required)
    progress.check()
    directories(folder, create=not verify_only)
    verified = {}
    for item in items:
        is_descriptor = item.src == model.entry and model.entry not in model.files
        if is_descriptor:
            # The index makes a new copy visible to model discovery.
            for path, ident in {**originals, **verified}.items():
                unchanged(path, ident)
        verified[item.dst] = transfer(item, progress)
        if not is_descriptor:
            progress.completed += 1
    for path, ident in {**originals, **verified}.items():
        unchanged(path, ident)
    if cycle:
        for item in items:
            if not cache.check(item.src, cycle, folder, False):
                raise OSError(f"缓存缺少分片：{item.src.name}")
    progress.check()
    progress.send("done", "双盘缓存已校验" if cycle else "主模型文件均已校验")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=ROLES)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--drive", choices=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), required=True)
    parser.add_argument("--mode", choices=["stripe", "full"], default="stripe")
    parser.add_argument("--cycle", type=int, choices=CYCLES, default=2)
    parser.add_argument("--cancel-file", type=Path)
    parser.add_argument("--verify", action="store_true", help="Only verify a previously completed transfer")
    args = parser.parse_args()
    progress = Progress(args.cancel_file)
    try:
        progress.check()
        root = Path(args.drive + ":/")
        if not directories(root) or not directories(args.index.parent):
            raise ValueError("源模型目录或目标盘不可用")
        if (root.drive.upper() == args.index.drive.upper()
                or root.stat().st_dev == args.index.parent.stat().st_dev):
            raise ValueError("请使用另一块物理硬盘")
        stripe = args.mode == "stripe"
        if stripe and cache.disk_number(root.drive) == cache.disk_number(args.index.drive):
            raise ValueError("双盘加速必须使用两块独立的物理硬盘，同一块盘的两个分区不行。")
        model = read_model(args.index, args.kind)
        folder = model.folder(root, stripe)
        execute(model, folder, args.cycle if stripe else 0, progress, verify_only=args.verify)
        return 0
    except Stopped:
        progress.send("cancelled", "传输已停止，已校验的分片可在下次继续使用")
        return 2
    except Exception as err:
        progress.send("error", str(err)[:400])
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
