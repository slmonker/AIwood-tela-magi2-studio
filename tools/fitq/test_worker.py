"""Standalone CPU regression tests. No real models, GPU, downloads or ComfyUI."""
import contextlib
import gc
import io
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import struct
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

os.environ.update(CUDA_VISIBLE_DEVICES="-1", CUDA_CACHE_DISABLE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import worker as w
interop = w.runtime()
import torch
from safetensors.torch import save_file
from magi2_fitq.config import magi2_flagship_config
from magi2_fitq.loader.model_loader import load_magi2_fitq2_checkpoint
import fitq_stripes as dual


@contextlib.contextmanager
def stripe_fixture(files, cycle=2):
    # Keep CI on one temporary volume. Only substitute the auxiliary serial
    # and the test folder. File ID, size, mtime and actual reads stay real.
    real = dual._stamp
    aux_ids = set()

    def identities(fd):
        stamp = real(fd)
        return (stamp[0] ^ 1, *stamp[1:]) if stamp[:2] in aux_ids else stamp

    with (tempfile.TemporaryDirectory() as tmp, patch.object(dual, "_stamp", identities),
          patch.object(dual, "_folder", return_value=Path(tmp).resolve()),
          patch.dict(os.environ, {"TELA_MAGI2_STRIPES": tmp})):
        folder = Path(tmp).resolve()
        for path in files:
            stripe = folder / (path.name + ".stripe")
            digest = hashlib.sha256()
            with path.open("rb") as src, stripe.open("wb") as aux:
                for n in range(path.stat().st_size // (cycle * dual.BLOCK)):
                    src.seek(n * cycle * dual.BLOCK)
                    block = src.read(dual.BLOCK)
                    aux.write(block)
                    digest.update(block)
            with path.open("rb") as src, stripe.open("rb") as aux:
                aux_ids.add(real(aux.fileno())[:2])
                record = struct.pack("<10Q32s", dual.MAGIC, cycle, *identities(src.fileno()),
                                     *identities(aux.fileno()), digest.digest())
            stripe.with_suffix(".ready").write_bytes(record)
        yield folder

def miniature(root):
    """Exercise the shipped sharded loader, with small deterministic FITQ2 expert banks."""
    from dataclasses import replace
    from magi2_fitq.config import magi2_flagship_config
    from magi2_fitq.loader import format as fmt
    from magi2_fitq.model.dit import Magi2Transformer
    from magi2_fitq.kernels.fitq2_moe_bank import Fitq2HeadWeights
    from fitq_comfy.spec import CODE_SPECS_V2

    cfg = magi2_flagship_config()
    moe = replace(cfg.moe, num_experts=4, top_k=2, num_heads=2, moe_layers=(1, 2),
                  expert_intermediate_size=32, shared_expert_intermediate_size=16,
                  modality_specific_expert_intermediate_size=16, split_merge_intermediate_size=32)
    cfg = replace(cfg, num_layers=4, hidden_size=32, head_dim=16, num_heads_q=2,
                  num_heads_kv=1, intermediate_size=32, mm_layers=(0, 3), moe=moe)
    gen = torch.Generator("cpu").manual_seed(340)
    model = Magi2Transformer(cfg, allocate_dense_experts=False, dtype=torch.float32)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.02, generator=gen)
    core = root / fmt.CORE_SHARD_NAME
    params = {k: v.contiguous() for k, v in model.state_dict().items()}
    # A 32×32 packed projection exercises the standalone 2D linear as well
    # as the 3D expert banks during both resident and streamed inference.
    stem = "block.layers.1.attention.linear_proj"
    linear = CODE_SPECS_V2["fq4"]
    params[stem+".weight"] = torch.randint(2**31 - 1, (2, 2*linear.W), dtype=torch.int32, generator=gen)
    params[stem+".weight_scale"] = torch.full((32,), 0.02)
    params[stem+".comfy_quant"] = fmt._encode_json_u8({
        "format":"fitq2", "version":"2.0", "code":"fq4", "unit":float(linear.default_unit),
        "rot_in":1, "rot_out":1,
    })
    save_file(params, str(core), metadata={"format":fmt.FORMAT_VERSION})
    header = {"file":core.name, "bytes":core.stat().st_size, "sha256":fmt.sha256_file(core)}
    code = "fq1p25"
    spec = CODE_SPECS_V2[code]

    def bank(n, k):
        return torch.randint(2**31 - 1, (4, n//16, (k//16)*spec.W), dtype=torch.int32, generator=gen)

    def head():
        return Fitq2HeadWeights(code_w13=code, unit_w13=float(spec.default_unit), rot_in_w13=1,
                                w13_streams=bank(64,16), w13_s_row=torch.full((4,64),0.05), w13_sign_in=None,
                                code_w2=code, unit_w2=float(spec.default_unit), rot_in_w2=1,
                                w2_streams=bank(16,32), w2_s_row=torch.full((4,16),0.05), w2_sign_in=None)

    shards = [fmt.write_moe_layer_shard(root, i, [head(),head()], num_experts=4, d_head=16, d_expert=32)
              for i in (1, 2)]
    fmt.write_manifest(root, cfg, header, shards, quant_summary={"preset":"ultra"})


def trial(**fields):
    return SimpleNamespace(**dict(dict(seconds=1, width=16, height=16, steps=2, seed=0, sampler="euler",
                                       fps=12.5, ram=None, vram=None), **fields))


class TestFITQ(unittest.TestCase):
    def test_striped_ranges(self):
        # Verify all selectable ratios, boundaries and the unstriped tail.
        source = bytes(range(251))
        with patch.object(dual, "BLOCK", 7):
            for cycle in (2, 3, 4, 6, 8, 10, 12):
                period = cycle * dual.BLOCK
                offsets = range(0, len(source) // period * period, period)
                cache = b"".join(source[k:k+dual.BLOCK] for k in offsets)
                for start in range(0, len(source), 3):
                    for size in (1, 7, 26, len(source) - start):
                        n = min(len(source) - start, size)
                        out = bytearray(n)
                        received = 0
                        for secondary, data in ((False, source), (True, cache)):
                            for lo, hi, pos in dual._ranges(start, n, period, len(cache), secondary):
                                out[lo:hi] = data[pos:pos+hi-lo]
                                received += hi-lo
                        self.assertEqual(received, n)
                        self.assertEqual(out, source[start:start+n])

    @unittest.skipUnless(os.name == "nt", "Windows stripe reader")
    def test_striped_pinned_reader(self):
        from magi2_fitq.loader import nvme_streamer as nv

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "模型.safetensors"
            sample = torch.arange((34 << 18) + 55, dtype=torch.int32)
            save_file({"data": sample}, str(source))
            original = nv._pread_exact_into
            with source.open("rb") as src, stripe_fixture([source], cycle=3) as folder:
                stop = threading.Event()
                reader = nv._PinnedSafeTensorsReader(src.fileno(), stop_event=stop)
                start = reader.data_base
                os.lseek(src.fileno(), 153, os.SEEK_SET)
                with contextlib.redirect_stderr(io.StringIO()) as log, dual.dual_reads(source):
                    self.assertTrue(torch.equal(sample, reader.get_tensor("data")))
                    self.assertEqual(os.lseek(src.fileno(), 0, os.SEEK_CUR), 153)
                    ranges = [(i * dual.BLOCK - 22, dual.BLOCK + 7) for i in (1, 5, 8, 12, 16)]

                    def verify(item):
                        lo, length = item
                        buff = bytearray(length)
                        nv._pread_exact_into(src.fileno(), memoryview(buff), start + lo)
                        self.assertEqual(buff, memoryview(sample.numpy()).cast("B")[lo:lo + length])

                    with ThreadPoolExecutor(4) as pool:
                        list(pool.map(verify, ranges))
                    stop.set()
                    with self.assertRaises(InterruptedError):
                        reader.get_tensor("data")
                    stop.clear()
                    reader.verify_unchanged()
                self.assertRegex(log.getvalue(), r"files=1 primary_mib=[1-9]\d* secondary_mib=[1-9]\d* fallback=0")
                self.assertIs(original, nv._pread_exact_into)

                # A failed secondary request must drain and replace the *whole* span.
                copy = dual.Reader._copy

                def fail(self, fd, mv, offset, capacity, second, stop_event, chunk_bytes):
                    if second:
                        mv[:5] = b"error"
                        raise EOFError("short read")
                    return copy(self, fd, mv, offset, capacity, second, stop_event, chunk_bytes)

                with (patch.object(dual.Reader, "_copy", fail), contextlib.redirect_stderr(io.StringIO()) as log,
                      dual.dual_reads(source)):
                    self.assertTrue(torch.equal(sample, reader.get_tensor("data")))
                self.assertIn("fallback=1", log.getvalue())
                marker = folder / (source.name + ".ready")
                marker.write_bytes(bytes(112))
                with contextlib.redirect_stderr(io.StringIO()) as log, dual.dual_reads(source):
                    self.assertIs(original, nv._pread_exact_into)
                self.assertIn("fallback=1", log.getvalue())
                with patch.dict(os.environ, {"TELA_MAGI2_STRIPES": ""}), dual.dual_reads(source):
                    self.assertIs(original, nv._pread_exact_into)

    @unittest.skipUnless(os.name == "nt", "Windows stripe reader")
    def test_striped_fitq_sampling(self):
        from magi2_fitq.loader.format import merge_sharded_to_single_safetensors
        from magi2_fitq.loader import nvme_streamer as nv

        # Tiny real FITQ model. Shrink the block and cutoffs to its tensor sizes.
        with (tempfile.TemporaryDirectory() as tmp, torch.no_grad(), patch.object(dual, "BLOCK", 128),
              patch.object(dual, "MIN_READ", 64), patch.object(dual, "MIN_FILE", 512),
              patch.object(dual, "LAYERS", range(1, 3))):
            root = Path(tmp)
            shards = root / "shards"
            shards.mkdir()
            miniature(shards)
            single = root / "merged.safetensors"
            merge_sharded_to_single_safetensors(shards, single)
            original = nv._pread_exact_into

            def run(path, mode):
                base = load_magi2_fitq2_checkpoint(path, device="cpu", dtype=torch.float32, load_mode=mode,
                                                   core_streaming=mode, activation_offload="none", interop=interop)
                try:
                    return w.sample(trial(), base, torch.ones((2, 5120), dtype=torch.bfloat16))
                finally:
                    base.close()

            reference = run(shards, "resident")
            for path in (shards, single):
                files = list(shards.glob("moe_layer_*.safetensors")) if path == shards else [single]
                with stripe_fixture(files):
                    for mode in ("resident", "nvme_streaming"):
                        with contextlib.redirect_stderr(io.StringIO()) as log, dual.dual_reads(path):
                            reader = nv._pread_exact_into.__self__
                            actual = run(path, mode)
                            self.assertGreater(reader.secondary, 0)
                            self.assertGreater(reader.primary, 0)
                        self.assertIn(f"files={len(files)} ", log.getvalue())
                        self.assertIn("fallback=0", log.getvalue())
                        self.assertIs(original, nv._pread_exact_into)
                        for a, b in zip(actual, reference):
                            torch.testing.assert_close(a, b, atol=0, rtol=0)
            self.assertFalse(torch.cuda.is_initialized())

    def test_cli(self):
        default = ["check", "--model", "m", "--turbo", "t"]
        self.assertIsNone(w.arguments(default).vram)
        self.assertEqual(w.arguments(default + ["--ram", "46"]).ram, 46)
        with contextlib.redirect_stderr(io.StringIO()):
            for invalid in [["--ear", "ear.pyt"], ["--stats", "stats"], ["--sampler", "res_2s"],
                            ["--fps", "30"], ["--vram", "0"], ["--lora-strength", "nan"], ["--spark"]]:
                with self.assertRaises(SystemExit):
                    w.arguments(default + invalid)
        self.assertNotIn("comfy", sys.modules)
        self.assertFalse(torch.cuda.is_initialized())

    def test_windows_optional_kernels(self):
        from magi2_fitq.kernels import triton_grouped_int8 as grouped, triton_mhc as mhc
        # Keep every allocation on the host while simulating a broken JIT.
        runtime = SimpleNamespace(cuda_rt=SimpleNamespace(is_v2_inference_runtime_available=lambda _: True))
        ones, tensor = torch.ones, torch.tensor
        with (patch.object(grouped, "_HAS_TRITON", True), patch.object(mhc, "_HAS_TRITON", True),
              patch.object(torch, "ones", side_effect=lambda size, **kw: ones(size, dtype=kw.get("dtype"))),
              patch.object(torch, "tensor", side_effect=lambda data, **kw: tensor(data, dtype=kw.get("dtype"))),
              patch.object(grouped, "grouped_int8_gemm", side_effect=RuntimeError("JIT unavailable"))):
            w.prepare_windows_kernels(runtime)
            self.assertFalse(grouped._HAS_TRITON)
            self.assertFalse(mhc._HAS_TRITON)
            self.assertFalse(torch.cuda.is_initialized())

    def test_pread(self):
        payload = bytes(range(256)) * 357
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "binary"
            path.write_bytes(payload)
            fd = os.open(str(path), os.O_RDONLY)
            try:
                os.lseek(fd, 33, os.SEEK_SET)
                offsets = [i * 255 for i in range(360)]
                with ThreadPoolExecutor(6) as pool:
                    read = pool.map(lambda off: w.locked_pread(fd, 857, off), offsets)
                    self.assertEqual(list(read), [payload[off:off+857] for off in offsets])
                self.assertEqual(os.lseek(fd, 0, os.SEEK_CUR), 33)
            finally:
                os.close(fd)
        if os.name == "nt":
            total, free = w.windows_memory()
            self.assertGreaterEqual(total, free)
            self.assertGreater(free, 0)

    def test_allocation(self):
        doc = {"core_shard": {"bytes": 24*w.GIB}, "moe_shards": [{"bytes": 2*w.GIB}]}
        def plan(args, *gib):
            return w.plan(args, doc, *(g*w.GIB for g in gib))
        roomy = plan(trial(), 7, 30, 32, 100, 128)
        self.assertEqual(roomy["core_streaming"], "resident")
        self.assertGreater(roomy["gpu_cache_gb"], 5)
        self.assertGreater(roomy["ram_cache_gb"], 40)
        small = plan(trial(), 7, 7, 8, 26, 32)
        self.assertEqual(small["core_streaming"], "nvme_streaming")
        self.assertEqual(small["activation_offload"], "cpu")
        self.assertEqual(small["gpu_cache_gb"], 0)
        restricted = plan(trial(vram=10, ram=21), 7, 30, 32, 100, 128)
        self.assertEqual(restricted["activation_offload"], "cpu")
        self.assertLess(restricted["ram_cache_gb"], 10)
        # Enough for a resident core alone, but not together with long-clip activations.
        self.assertEqual(plan(trial(), 12, 7, 8, 43, 64)["core_streaming"], "nvme_streaming")
        with self.assertRaisesRegex(ValueError, "内存"):
            plan(trial(), 12, 6, 8, 10, 32)

    def test_text(self):
        with tempfile.TemporaryDirectory() as temp:
            for i, (shape, dtype, ok) in enumerate([((2, 5120), torch.bfloat16, True),
                                                    ((3, 5120), torch.float32, True),
                                                    ((4, 5120), torch.int32, False),
                                                    ((2, 4096), torch.float32, False)]):
                path = Path(temp) / f"sample{i}.safetensors"
                save_file({"text": torch.ones(shape, dtype=dtype)}, str(path))
                if ok:
                    self.assertEqual(w.read_text(path).dtype, dtype)
                else:
                    with self.assertRaisesRegex(ValueError, "5120"):
                        w.read_text(path)

    def test_sharded_sampling(self):
        # The real loader, attention, scheduler and low-bit MoE use CPU tensors.
        # The tiny fixture has the same 48 / 64 / 5120 stream layout as Flagship.
        with tempfile.TemporaryDirectory() as temp, torch.no_grad():
            root = Path(temp)
            miniature(root)
            lora = root / "fixture.safetensors"
            save_file({"pre_adapter.video_embedder.lora_A": torch.full((2,48), 0.01),
                       "pre_adapter.video_embedder.lora_B": torch.full((128,2), 0.1)}, str(lora))
            args = trial(lora=lora, lora_strength=0.8)
            text = torch.ones((2,5120), dtype=torch.bfloat16)
            outputs = []
            for mode in ("resident", "nvme_streaming"):
                base = load_magi2_fitq2_checkpoint(root, device="cpu", dtype=torch.float32, load_mode=mode,
                                                   core_streaming=mode, activation_offload="none", interop=interop)
                try:
                    stack = w.read_lora(args, base.config)
                    handle = base.with_lora_stack(stack)
                    v, a = w.sample(args, handle, text)
                    self.assertEqual(v.shape, (48, 4, 1, 1))
                    self.assertEqual(a.shape, (45, 64))
                    outputs.append((v, a))
                    if mode == "resident":
                        self.assertFalse(torch.equal(v, w.sample(args, base, text)[0]))
                    else:
                        u, _ = w.sample(trial(sampler="unipc", fps=25), handle, text)
                        self.assertEqual(u.shape, (48, 7, 1, 1))
                    del handle, stack
                finally:
                    base.close()
            for actual, expected in zip(*outputs):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            with self.assertRaisesRegex(ValueError, "Flagship"):
                w.checkpoint(root)
            gc.collect()

    def test_unified_single_file(self):
        from magi2_fitq.loader.format import merge_sharded_to_single_safetensors
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            root = Path(folder)
            shards = root / "shards"
            shards.mkdir()
            miniature(shards)
            unified = root / "single.safetensors"
            merge_sharded_to_single_safetensors(shards, unified)
            sizes, cfg = w.single_layout(unified)
            self.assertEqual(sizes["total_bytes"], unified.stat().st_size)
            self.assertEqual(cfg.variant, "flagship")
            self.assertGreater(sizes["core_shard"]["bytes"], 0)
            self.assertGreater(sizes["moe_shards"][0]["bytes"], 0)
            with self.assertRaisesRegex(ValueError, "99,167"):
                w.checkpoint(unified)  # miniature cannot be used as a real production model
            with patch.object(w, "ULTRA_SINGLE_BYTES", unified.stat().st_size):
                with self.assertRaisesRegex(ValueError, "Flagship"):
                    w.checkpoint(unified)
                with patch.object(w, "require_flagship"):
                    self.assertEqual(w.checkpoint(unified)[0], unified)
            other = root / "unknown.safetensors"
            save_file({"matrix": torch.ones(1)}, str(other))
            with self.assertRaisesRegex(ValueError, "Ultra"):
                w.single_layout(other)
            outputs = []
            for checkpoint, mode in ((shards, "resident"), (unified, "resident"), (unified, "nvme_streaming")):
                h = load_magi2_fitq2_checkpoint(checkpoint, device="cpu", dtype=torch.float32, load_mode=mode,
                                                core_streaming=mode, activation_offload="none", interop=interop)
                try:
                    outputs.append(w.sample(trial(), h, torch.ones((2, 5120), dtype=torch.bfloat16)))
                finally:
                    h.close()
            for video_or_audio in zip(*outputs):
                for result in video_or_audio[1:]:
                    torch.testing.assert_close(result, video_or_audio[0], atol=0, rtol=0)
            self.assertFalse(torch.cuda.is_initialized())

    def test_ear_shape_and_audio_alignment(self):
        from magi2_fitq.model.audio_vae import EARVAEModel
        with torch.device("meta"):
            keys = EARVAEModel().state_dict()
        self.assertEqual([sum(k.startswith(p) for k in keys) for p in
                          ("encoder.", "decoder.", "transformers.")], [183, 182, 21])
        dec = SimpleNamespace(model=torch.nn.Identity(), decode=lambda _: torch.zeros(2, 46*1024))
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / "fixture.wav"
            w.write_audio(audio, dec, None, 13, 12.5, device="cpu")
            with wave.open(str(audio), "rb") as wav:
                self.assertEqual((wav.getnchannels(), wav.getframerate(), wav.getnframes()), (2,44100,45864))

    def test_stream_and_tail(self):
        class Sink(io.BytesIO):
            def close(self):
                self.out = self.getvalue()
                super().close()

        for fps, supplied, expected in [(12.5, 13, 13), (25, 24, 25), (25, 29, 25)]:
            args = trial(fps=fps, ffmpeg="ffmpeg.exe", output="test.mp4")
            sink = Sink()
            with patch.object(w.subprocess, "Popen") as popen:
                process = popen.return_value.__enter__.return_value
                process.stdin, process.wait.return_value = sink, 0
                w.pipe_video(args, [torch.zeros(3, supplied, 16, 16)], None)
                command = popen.call_args.args[0]
                self.assertIn("-n", command)
                self.assertEqual(len(sink.out), expected * 16 * 16 * 3)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
