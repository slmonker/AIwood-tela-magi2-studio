"""Opt-in portable CUDA support for TELA on Windows x64. No pip or system setup."""
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import urllib.request
import zipfile

# File sizes, URLs and SHA-256 pinned from NVIDIA's Windows wheels on PyPI.
# https://pypi.org/project/nvidia-cuda-runtime-cu12/12.8.90/#files
# https://pypi.org/project/nvidia-cublas-cu12/12.8.4.1/#files
PACKAGES = {
    "cudart64_12.dll": (
        "nvidia_cuda_runtime_cu12-12.8.90", 944318,
        "c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8",
        "30/a5/a515b7600ad361ea14bfa13fb4d6687abf500adc270f19e89849c0590492"),
    "cublasLt64_12.dll": (
        "nvidia_cublas_cu12-12.8.4.1", 567544208,
        "47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af",
        "70/61/7d7b3c70186fb651d0fbd35b01dbfc8e755f69fd58f817f3d0f642df20c3"),
}
MIB = 1024 * 1024


def download(package, target):
    name, size, expected, key = package
    url = "https://files.pythonhosted.org/packages/" + key + "/" + name + "-py3-none-win_amd64.whl"
    received, digest = 0, hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, target.open("xb") as file:
        if response.geturl() != url:
            raise ValueError("下载地址发生变化，已停止。")
        while True:
            block = response.read(MIB)
            if not block:
                break
            received += len(block)
            if received > size:
                raise ValueError("文件超过官方公布的大小，已停止。")
            digest.update(block)
            file.write(block)
            print(f"\r{name}  {received / MIB:.1f} / {size / MIB:.1f} MiB", end="", flush=True)
    print()
    if received != size or digest.hexdigest() != expected:
        raise ValueError("文件大小或 SHA-256 校验失败，未使用该文件。")


def stage_files(temp, dll):
    name = PACKAGES[dll][0]
    wheel = temp / (name + ".whl")
    download(PACKAGES[dll], wheel)
    # Only write to names defined here. Never use archive paths as destinations.
    files = []
    with zipfile.ZipFile(wheel) as archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        libs = [m for m in members if PurePosixPath(m.filename).name.lower() == dll.lower()]
        terms = [m for m in members if PurePosixPath(m.filename).name.lower().startswith(("license", "eula", "notice"))]
        if len(libs) != 1 or not terms:
            raise ValueError(name + " 缺少唯一的目标 DLL 或随附许可证，未安装。")
        for i, member in enumerate(terms + libs):
            runtime = i == len(terms)
            file = temp / (dll if runtime else f"{name}-LICENSE-{i+1}.txt")
            if not 0 < member.file_size <= (1024 if runtime else 10) * MIB:
                raise ValueError("压缩包内容大小异常。")
            with archive.open(member) as source, file.open("xb") as dest:
                shutil.copyfileobj(source, dest, MIB)
            files.append(file)
    wheel.unlink()
    return files


def install(root, missing):
    root = root.resolve()
    dest = root / "cuda12" / "bin"
    if dest.resolve() != dest:
        raise ValueError("cuda12 或 bin 指向其他位置，请使用普通目录。")
    todo = [dll for dll in PACKAGES if dll in missing and not (dest / dll).exists()]
    if not todo:
        print("本地已有所需文件，未下载。")
        return
    total = sum(PACKAGES[dll][1] for dll in todo)
    print("从 NVIDIA 在 PyPI 发布的 Windows x64 运行库中提取缺少的 DLL 和原许可证。")
    for dll in todo:
        name, size, *_ = PACKAGES[dll]
        print(f"  {dll}   {name}   {size:,} 字节")
    print(f"合计下载 {total:,} 字节（{total / MIB:.2f} MiB）。")
    print("保存目录", dest)
    print("临时压缩包也保存在整合包内，结束后清理。建议预留 2 GiB 空间。")
    print("不安装驱动或工具包，不改系统 PATH、Python 或已有 DLL。")
    print("许可条款见 https://docs.nvidia.com/cuda/eula/index.html")
    if input("同意许可并开始下载请输入 Y，其他按键或回车取消 > ").strip().lower() != "y":
        print("已取消，未联网。")
        return
    with tempfile.TemporaryDirectory(prefix=".cuda12-", dir=root) as folder:
        files = []
        for dll in todo:
            files.extend(stage_files(Path(folder), dll))
        dest.mkdir(parents=True, exist_ok=True)
        if dest.resolve() != dest:
            raise ValueError("目标目录已变化，已停止。")
        for file in files:
            out = dest / file.name
            if out.exists():
                if file.name in PACKAGES or out.is_symlink() or out.read_bytes() != file.read_bytes():
                    raise FileExistsError(f"已存在 {out}，未覆盖。")
            else:
                # On Windows rename on the same drive is atomic and never replaces a file.
                file.rename(out)
    print("已补齐。请重新打开工作台，或在「模型目录」里重新识别并保存。")


if __name__ == "__main__":
    if os.name != "nt" or sys.argv[1:2] != ["--missing"] or not sys.argv[2:] or set(sys.argv[2:]) - PACKAGES.keys():
        sys.exit("请从整合包根目录运行「可选-补齐CUDA12运行库.cmd」。")
    try:
        install(Path(__file__).resolve().parents[1], sys.argv[2:])
    except (EOFError, KeyboardInterrupt):
        sys.exit("\n已取消。")
    except Exception as error:
        sys.exit(f"\n未完成，请检查网络、可用空间和写入权限。{error}")
