"""CPU-only regression tests. No NVIDIA libraries or model files are opened."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SPEC = importlib.util.spec_from_file_location("worker", Path(__file__).with_name("rtx_interpolate.py"))
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)
FFMPEG = os.environ.get("TELA_FFMPEG") or shutil.which("ffmpeg")
FFPROBE = os.environ.get("TELA_FFPROBE") or shutil.which("ffprobe")


class ShotTests(unittest.TestCase):
    def test_spatial_cut_preserving_color_histogram(self):
        first = np.zeros((128, 256, 3), np.uint8)
        first[:, :128] = (190, 20, 60)
        first[:, 128:] = (30, 80, 160)
        shots = worker.ShotDetector(np, first)
        self.assertFalse(shots.is_cut(np.roll(first, 3, axis=1)))
        self.assertTrue(shots.is_cut(first[:, ::-1]))

    def test_dark_cut_same_histogram(self):
        first = np.full((96, 160, 3), 12, np.uint8)
        first[:, 80:] = 28
        shots = worker.ShotDetector(np, first)
        self.assertFalse(shots.is_cut(first + 2))
        self.assertTrue(shots.is_cut(first[:, ::-1]))

    def test_different_color_same_brightness_and_flash(self):
        black = np.zeros((64, 128, 3), np.uint8)
        red = black + np.array([255, 0, 0], np.uint8)
        green = black + np.array([0, 76, 0], np.uint8)
        shots = worker.ShotDetector(np, red)
        self.assertTrue(shots.is_cut(green))
        self.assertTrue(shots.is_cut(black))
        self.assertTrue(shots.is_cut(green))
        self.assertFalse(shots.is_cut(green))

    def test_real_pipes(self):
        for fps, audio in (("25/2", True), ("25", False)):
            with self.subTest(fps=fps), tempfile.TemporaryDirectory() as folder:
                original = Path(folder) / "原片 & 声音.mp4"
                output = Path(folder) / "补帧.mp4.part"
                levels = [20, 30, 40, 50, 190, 200, 210, 220]
                data = b"".join(bytes([v]) * (160 * 96 * 3) for v in levels)
                cmd = [FFMPEG, "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", "160x96", "-framerate", fps, "-i", "pipe:0"]
                if audio:
                    cmd += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.64",
                            "-c:a", "aac"]
                sp.run([*cmd, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-threads", "1", original],
                       input=data, check=True, timeout=20)
                submitted = []

                def fake_midpoint(a, b):
                    submitted.append((a.mean(), b.mean()))
                    self.assertLess(abs(a.mean() - b.mean()), 20)
                    return ((a.astype(np.uint16) + b) // 2).astype(np.uint8)

                log = io.StringIO()
                with patch.object(worker, "gpu_session", return_value=contextlib.nullcontext(fake_midpoint)), \
                        contextlib.redirect_stdout(log):
                    worker.process(original, output, FFMPEG, FFPROBE)
                self.assertEqual(len(submitted), 6)
                rate = 25 if audio else 50
                self.assertEqual(log.getvalue().splitlines()[-1], f"[rtx] frame=8 total=8 cuts=1 fps={rate}")
                a, b = (worker.probe(FFPROBE, path) for path in (original, output))
                self.assertEqual(b.frames, 16)
                self.assertEqual(b.fps, rate)
                self.assertEqual(a.frames / a.fps, b.frames / b.fps)
                self.assertEqual(b.audio, ("aac",) if audio else ())
                if audio:
                    def audio_bytes(path):
                        return sp.check_output([FFMPEG, "-v", "error", "-i", path, "-map", "0:a",
                                                "-c:a", "copy", "-f", "adts", "pipe:1"], timeout=20)
                    self.assertEqual(audio_bytes(original), audio_bytes(output))
                raw = sp.check_output([FFMPEG, "-v", "error", "-threads", "1", "-i", output,
                                       "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"], timeout=20)
                means = np.frombuffer(raw, np.uint8).reshape(16, -1).mean(axis=1)
                np.testing.assert_allclose(means, [20, 25, 30, 35, 40, 45, 50, 50,
                                                  190, 195, 200, 205, 210, 215, 220, 220], atol=4)
                with self.assertRaisesRegex(RuntimeError, "未覆盖"):
                    worker.process(original, output, FFMPEG, FFPROBE)


if __name__ == "__main__":
    unittest.main()
