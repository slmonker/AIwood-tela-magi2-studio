"""Offline Windows tests using only tiny files inside a disposable directory."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import transfer_worker as worker


class TransferTests(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(sandbox.cleanup)
        base = Path(sandbox.name)
        self.src = base / "源模型"
        self.src.mkdir()
        self.dst = base / "目标" / "w4"
        self.cancel = base / "cancel"
        self.index = self.src / worker.INDEX
        self.files = []
        for n, name in enumerate(worker.NAMES, 1):
            file = self.src / name
            file.write_bytes(bytes((n + b) % 256 for b in range(555 if 4 <= n <= 39 else 19)))
            self.files.append(file)
        self.write_index()
        for module, key, value in [(worker.cache, "block", 32), (worker, "LARGE", 80),
                                    (worker, "CHUNK", 64), (worker, "RESERVE", 0)]:
            p = patch.object(module, key, value)
            p.start()
            self.addCleanup(p.stop)
        self.output = io.StringIO()
        redirect = contextlib.redirect_stdout(self.output)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def write_index(self, role="w4"):
        suffix = ".weight_codebook" if role == "w4" else ".weight_scale"
        tensor_map = {str(i) + suffix: name for i, name in enumerate(worker.NAMES)}
        self.index.write_text(json.dumps({"weight_map": tensor_map}), encoding="utf-8")

    def run_job(self, cycle=2, role="w4", progress=None):
        p = progress or worker.Progress(self.cancel)
        self.output.truncate(0)
        self.output.seek(0)
        worker.run(self.index, role, self.dst, cycle, p)
        events = [json.loads(line) for line in self.output.getvalue().splitlines()]
        self.assertEqual(events[-1]["phase"], "done")
        self.assertEqual(events[-1]["completed"], 36 if cycle else 41)
        self.assertEqual(p.done, p.total)
        self.assertGreater(p.total, 0)
        self.assertEqual([e["doneBytes"] for e in events], sorted(e["doneBytes"] for e in events))
        return events

    def test_stripe_and_reuse_match_v1(self):
        self.run_job(3)
        self.assertEqual(len(list(self.dst.iterdir())), 72)
        for f in self.files[3:39]:
            src = f.read_bytes()
            projected = b"".join(src[i*96:i*96+32] for i in range(len(src)//96))
            self.assertEqual((self.dst/(f.name+".stripe")).read_bytes(), projected)
            self.assertTrue(worker.cache.check(f, 3, self.dst, True))
        saved = {p:worker.identity(p) for p in self.dst.iterdir()}
        events = self.run_job(3)
        self.assertTrue(all(e["phase"] != "copy" for e in events))
        self.assertEqual(saved, {p:worker.identity(p) for p in self.dst.iterdir()})
        with self.assertRaises(ValueError):
            self.run_job(2)

    def test_full_int8_publishes_index_last_and_leaves_source_alone(self):
        self.write_index("i8")
        before = {p:worker.identity(p) for p in self.src.iterdir()}
        events = self.run_job(0, "i8")
        self.assertTrue([e for e in events if e["phase"]=="copy"][-1]["message"].endswith(worker.INDEX))
        self.assertEqual(len(list(self.dst.iterdir())), 42)
        self.assertEqual(before, {p:worker.identity(p) for p in self.src.iterdir()})
        for p in before:
            self.assertEqual(p.read_bytes(), (self.dst / p.name).read_bytes())
        self.assertTrue(all(e["phase"] != "copy" for e in self.run_job(0,"i8")))

    def test_same_41_names_with_different_layout_get_private_v2_directory(self):
        for role in ["w4", "i8"]:
            self.write_index(role)
            small, large = self.files[0], self.files[3]
            small_data, large_data = small.read_bytes(), large.read_bytes()
            previous = worker.read_model(self.index, role)
            self.assertTrue(previous.legacy)
            small.write_bytes(large_data)
            large.write_bytes(small_data)
            with patch.object(worker, "STRIPE_MIN", 256):
                model = worker.read_model(self.index, role)
                self.assertFalse(model.legacy)
                self.assertNotEqual(model.folder(self.dst, True), previous.folder(self.dst, True))
                self.assertIn(small, model.targets(True))
                self.assertNotIn(large, model.targets(True))
            small.write_bytes(small_data)
            large.write_bytes(large_data)

    def test_cancel_mid_shard_then_resume(self):
        for cycle in (2, 0):
            self.dst = self.src.parent / f"job-{cycle}"
            p = worker.Progress(self.cancel)
            original = p.send
            def interrupt(phase, message, **opts):
                original(phase, message, **opts)
                if p.completed == 1 and phase == "copy":
                    self.cancel.touch()
            p.send = interrupt
            with self.assertRaises(worker.Stopped):
                self.run_job(cycle, progress=p)
            self.assertFalse((self.dst/worker.INDEX).exists())
            self.assertFalse(list(self.dst.glob("*.partial")))
            self.assertEqual(len(list(self.dst.iterdir())), 2 if cycle else 1)
            self.cancel.unlink()
            saved = {f:worker.identity(f) for f in self.dst.iterdir()}
            self.run_job(cycle)
            self.assertEqual(saved, {f:worker.identity(f) for f in saved})

    def test_target_conflict_never_overwritten(self):
        self.dst.mkdir(parents=True)
        f = self.dst / self.files[0].name
        other = b"x"*self.files[0].stat().st_size
        f.write_bytes(other)
        with self.assertRaisesRegex(OSError, "SHA-256"):
            self.run_job(0)
        self.assertEqual(f.read_bytes(), other)
        self.assertEqual(list(self.dst.iterdir()), [f])

    def test_existing_stripe_tag_must_match_verified_bytes(self):
        self.run_job()
        tag = self.dst / (self.files[3].name+".ready")
        raw = tag.read_bytes()
        bad = raw[:-1] + bytes([raw[-1]^1])
        tag.write_bytes(bad)
        with self.assertRaisesRegex(OSError,"已有缓存校验未通过"):
            self.run_job()
        self.assertEqual(tag.read_bytes(), bad)

    def test_existing_file_created_during_transfer_is_preserved(self):
        verify = worker.verify
        def race(item, *args):
            result = verify(item, *args)
            item.dst.write_bytes(b"other process")
            return result
        with patch.object(worker, "verify",race), self.assertRaises(FileExistsError):
            self.run_job(0)
        self.assertEqual((self.dst/self.files[0].name).read_bytes(), b"other process")
        self.assertFalse(list(self.dst.glob("*.partial")))

    def test_copy_corruption_is_not_published(self):
        stream = worker.stream
        def corrupt(f, item, p, *, source, output=None):
            digest = stream(f, item, p, source=source, output=output)
            if output:
                output.seek(0)
                output.write(b"!")
            return digest
        with patch.object(worker, "stream", corrupt), self.assertRaisesRegex(OSError, "SHA-256"):
            self.run_job()
        self.assertFalse(list(self.dst.iterdir()))

    def test_modified_source_blocks_publication(self):
        stream = worker.stream
        def modify(f, item, p, *, source, output=None):
            digest = stream(f, item, p, source=source, output=output)
            if output:
                with item.src.open("ab") as src:
                    src.write(b"x")
            return digest
        with patch.object(worker, "stream", modify), self.assertRaises(OSError):
            self.run_job(0)
        self.assertFalse(list(self.dst.iterdir()))

    def test_insufficient_space_does_not_start(self):
        with patch.object(worker,"RESERVE",2**60), self.assertRaisesRegex(OSError,"26 GiB"):
            self.run_job()
        self.assertFalse(self.dst.exists())

    def test_bad_index_and_wrong_model(self):
        with self.assertRaises(ValueError):
            self.run_job(0, "i8")
        data = json.loads(self.index.read_text(encoding="utf-8"))
        data["weight_map"]["extra"] = "../redirect.safetensors"
        self.index.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_job()
        self.assertFalse(self.dst.exists())

    def test_reparse_point_rejected(self):
        other = self.src.parent / "other"
        other.mkdir()
        try:
            self.dst.parent.symlink_to(other, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"No symlink privilege: {exc}")
        with self.assertRaises(ValueError):
            self.run_job()
        self.assertFalse(list(other.iterdir()))

    def test_cli_isolated_utf8_and_cancellation(self):
        for cancelled in (True,False):
            if cancelled:
                self.cancel.touch()
            else:
                self.cancel.unlink()
            p = subprocess.run([sys.executable, "-I", "-B", str(HERE/"transfer_worker.py"), "w4",
                                "--mode", "stripe", "--index", str(self.index),
                                "--drive",self.index.drive[0].upper(), "--cancel-file",str(self.cancel)],
                               capture_output=True,encoding="utf-8",timeout=10)
            self.assertEqual(p.returncode,2 if cancelled else 1,p.stderr)
            self.assertEqual(json.loads(p.stdout)["phase"],"cancelled" if cancelled else "error")


class DynamicLayoutTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.src = self.base / "模型地址"
        self.src.mkdir()
        self.dst = self.base / "目标"
        self.entry = self.src / "任意名称.safetensors.index.json"
        # Use a scaled-down block size and threshold without touching user files.
        for module, key, value in [(worker.cache, "block", 16), (worker, "STRIPE_MIN", 256),
                                   (worker, "CHUNK", 64), (worker, "RESERVE", 0)]:
            change = patch.object(module, key, value)
            change.start()
            self.addCleanup(change.stop)
        self.events = io.StringIO()
        redirect = contextlib.redirect_stdout(self.events)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def write(self, name, size=597):
        p = self.src / name
        p.write_bytes(bytes(i % 251 for i in range(size)))
        return p

    def index(self, *names):
        self.entry.write_text(json.dumps({"weight_map": dict(enumerate(names))}), encoding="utf-8-sig")

    def perform(self, model, cycle, *, check=False):
        folder = model.folder(self.dst, bool(cycle))
        progress = worker.Progress(None)
        worker.execute(model, folder, cycle, progress, verify_only=check)
        self.assertEqual(progress.done, progress.total)
        self.assertEqual(progress.completed, progress.count)
        data = model.targets(bool(cycle))
        self.assertEqual(progress.completed, len(data) if cycle else len(model.files))
        self.assertEqual(progress.done, 2 * sum(q.stat().st_size for q in folder.iterdir()
                                               if not q.name.endswith(".ready")))
        for src in data:
            if cycle:
                buf = src.read_bytes()
                expect = b"".join(buf[n:n+16] for n in range(0, len(buf)-16*cycle+1, 16*cycle))
                self.assertEqual((folder/(src.name+".stripe")).read_bytes(), expect)
                self.assertTrue(worker.cache.check(src, cycle, folder, True))
                self.assertEqual((folder/(src.name+".ready")).stat().st_size, 112)
            else:
                self.assertEqual((folder/src.name).read_bytes(), src.read_bytes())
        return folder

    def test_every_supported_role_single_file(self):
        for n, role in enumerate(worker.ROLES):
            with self.subTest(role=role):
                file = self.write("主权重-" + role + (".gguf" if role == "gguf" else ".safetensors"))
                model = worker.read_model(file, role)
                key = hashlib.sha256(str(file).encode("utf-8")).hexdigest()[:16]
                self.assertFalse(model.legacy)
                cycle = worker.CYCLES[n % len(worker.CYCLES)]
                with self.assertRaises(ValueError):
                    self.perform(model, cycle, check=True)
                self.assertFalse(model.folder(self.dst, True).exists())
                out = self.perform(model, cycle)
                self.assertEqual(out, self.dst / "TELA-MAGI2-Cache" / "v2" / role / key)
                self.assertEqual(self.perform(model, 0), self.dst / "TELA-MAGI2-Models" / role / key)
                old = {p: worker.identity(p) for p in out.iterdir()}
                self.perform(model, cycle, check=True)
                self.assertEqual(old, {p: worker.identity(p) for p in out.iterdir()})

    def test_nonstandard_shards_by_index_and_threshold(self):
        tiny = self.write("辅助.safetensors", 255)
        at_limit = self.write("A-003.safetensors", 256)
        large = self.write("x.4.safetensors")
        self.index(tiny.name, at_limit.name, large.name, at_limit.name)
        for role in set(worker.ROLES) - {"gguf", "fitq135"}:
            with self.subTest(role=role):
                model = worker.read_model(self.entry, role)
                self.assertFalse(model.legacy)
                self.assertEqual(set(model.targets(True)), {large, at_limit})
                self.assertEqual(len(model.targets(False)), 4)
                self.assertEqual(model.targets(False)[-1], self.entry)
                self.perform(model, 2)
        self.perform(model, 0)
        self.assertIn(self.entry.name, self.events.getvalue().splitlines()[-2])

    def test_manifest_caches_only_expert_banks_and_full_copy_preserves_manifest(self):
        def field(file):
            b = file.read_bytes()
            return dict(file=file.name, bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
        core = field(self.write("core.safetensors"))
        banks = [dict(layer_idx=i, **field(self.write(f"moe_layer_{i:02}.safetensors")))
                 for i in range(2, 38)]
        total = sum(b["bytes"] for b in banks)
        doc = dict(format="magi2-fitq2-v1", variant="flagship", core_shard=core,
                   moe_shards=banks, total_bytes=total+core["bytes"], total_moe_bytes=total)
        manifest = self.src / worker.FITQ
        manifest.write_text(json.dumps(doc), encoding="utf8")
        model = worker.read_model(manifest, "fitq135")
        self.assertEqual(len(model.targets(True)), 36)
        self.assertEqual(len(model.targets(False)), 38)
        self.assertNotIn(self.src / core["file"], model.targets(True))
        self.perform(model, 3)
        self.perform(model, 0)
        for field, value in [("file", r"..\core.safetensors"), ("layer_idx", 37), ("bytes", 1)]:
            old = banks[0][field]
            banks[0][field] = value
            manifest.write_text(json.dumps(doc), encoding="utf8")
            with self.assertRaises(ValueError):
                worker.read_model(manifest, "fitq135")
            banks[0][field] = old

    def test_reject_names_and_bad_layouts_before_output(self):
        item = self.write("first.safetensors")
        for bad in ("../file", r"x\file", "x:x", "x..y", "lpt1", "AUX", "COM¹", "NUL ", " bad",
                    "x" * 244, "x" * 126 + "🪐"*65, "bad\x00", "*", "?", "\ud800"):
            self.index(item.name, bad + ".safetensors")
            with self.assertRaises(ValueError):
                worker.read_model(self.entry, "w3")
        self.index(item.name, item.name.upper())
        with self.assertRaisesRegex(ValueError, "safetensors"):
            worker.read_model(self.entry, "fp8")
        self.index(item.name, item.name.capitalize())
        with self.assertRaisesRegex(ValueError, "大小写"):
            worker.read_model(self.entry, "fp8")
        self.index(*(f"shard-{i}.safetensors" for i in range(4097)))
        with self.assertRaisesRegex(ValueError, "分片数"):
            worker.read_model(self.entry, "qmix")
        for file, kind in [(item, "gguf"), (self.entry, "fitq135"), (item, "encoder"),
                           (self.write("x.gguf"), "bf16")]:
            with self.assertRaises(ValueError):
                worker.read_model(file, kind)
        self.index(item.name)
        Path(str(item)+".aria2").touch()
        with self.assertRaises(ValueError):
            worker.read_model(self.entry, "qtip2")
        self.assertFalse(self.dst.exists())

    def test_no_eligible_stripes_still_allows_copy(self):
        file = self.write("tiny.safetensors", 255)
        model = worker.read_model(file, "i4c")
        with self.assertRaisesRegex(ValueError, "32 MiB"):
            self.perform(model, 2)
        self.assertFalse(self.dst.exists())
        self.perform(model, 0)

    def test_hardlinked_shard_alias(self):
        file = self.write("bank.safetensors")
        alias = self.src / "alias.safetensors"
        alias.hardlink_to(file)
        self.index(file.name, alias.name)
        with self.assertRaisesRegex(ValueError, "同一分片"):
            worker.read_model(self.entry, "e8p2")

    def test_different_single_file_models_have_different_destinations(self):
        first, second = [worker.read_model(self.write(x + ".gguf"), "gguf") for x in ("模型 1", "模型 2")]
        for stripe in (False, True):
            self.assertNotEqual(first.folder(self.dst, stripe), second.folder(self.dst, stripe))


if __name__ == "__main__":
    unittest.main()
