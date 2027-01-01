# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Unified sequence construction and Dual-Shift Flow Matching sampling for MAGI-2 & MAGI-2-preview."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..config import Magi2Config
from .dit import Magi2Transformer
from .mhc import AUDIO, TEXT, VIDEO
from .rope import SequenceClock, get_coords, sinusoidal_embedding_1d, to_4axis

REFERENCE_VIDEO_FPS = 25.0


def _strip_empty_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: v
            for k, v in ((k, _strip_empty_json(v)) for k, v in obj.items())
            if v is not None and v != [] and v != {}
        }
    if isinstance(obj, list):
        return [_strip_empty_json(v) for v in obj if v is not None]
    return obj


def _one_line_str(val: Any) -> str:
    if val is None:
        return ""
    return " ".join(str(val).split())


def normalize_preview_prompt(prompt: str) -> str:
    """Normalize structured JSON Preview prompts into SandAI compact markdown (verbatim `Qwen35TextEncoder._normalize_prompt`)."""
    try:
        parsed = json.loads(prompt.strip())
    except (json.JSONDecodeError, TypeError):
        return prompt
    if not isinstance(parsed, (dict, list)):
        return prompt
    obj = _strip_empty_json(parsed)
    if not isinstance(obj, dict) or "global_layer" not in obj:
        return prompt

    global_layer = obj.get("global_layer") if isinstance(obj.get("global_layer"), dict) else {}
    dynamic_layer = obj.get("dynamic_layer") if isinstance(obj.get("dynamic_layer"), dict) else {}
    reference_layer = obj.get("reference_layer", [])
    lines: list[str] = []

    context = _one_line_str(global_layer.get("context"))
    desc = _one_line_str(global_layer.get("description"))
    if context or desc:
        lines.append(f"context: {context}" if context else "context")
        if desc:
            lines.append(desc)

    aesthetics = global_layer.get("aesthetics") if isinstance(global_layer.get("aesthetics"), dict) else {}
    a_parts = [f"{lbl}={_one_line_str(aesthetics.get(k))}" for lbl, k in (("style", "style"), ("mood", "mood_atmosphere"), ("color", "color_scheme")) if _one_line_str(aesthetics.get(k))]
    if a_parts:
        lines.append("aesthetics: " + "; ".join(a_parts))

    audio = global_layer.get("audio_baseline") if isinstance(global_layer.get("audio_baseline"), dict) else {}
    dialogue = audio.get("dialogue") if isinstance(audio.get("dialogue"), dict) else {}
    aud_parts: list[str] = []
    if _one_line_str(dialogue.get("language")):
        aud_parts.append(f"language={_one_line_str(dialogue.get('language'))}")
    spk_raw = dialogue.get("speaker_tags")
    spks = spk_raw if isinstance(spk_raw, list) else ([spk_raw] if spk_raw is not None else [])
    if spks:
        aud_parts.append("speakers=" + ",".join(_one_line_str(s) for s in spks))
    if _one_line_str(audio.get("ambience")):
        aud_parts.append(f"ambience={_one_line_str(audio.get('ambience'))}")
    if aud_parts:
        lines.append("audio: " + "; ".join(aud_parts))

    subjects = global_layer.get("alive_subjects_static")
    if isinstance(subjects, list) and subjects:
        lines.append("subjects:")
        for subj in subjects:
            if not isinstance(subj, dict):
                continue
            vis = subj.get("visual_attributes") if isinstance(subj.get("visual_attributes"), dict) else {}
            attrs = [f"{k}={_one_line_str(vis[k])}" for k in ("gender", "age_group", "ethnicity", "clothing", "appearance_details") if k in vis and _one_line_str(vis[k])]
            row = " - " + " | ".join(p for p in (_one_line_str(subj.get("subject_id")), _one_line_str(subj.get("description"))) if p)
            extra = "; ".join(p for p in (_one_line_str(subj.get("position")), _one_line_str(subj.get("orientation"))) if p)
            if extra:
                row += f" ({extra})"
            if attrs:
                row += " :: " + "; ".join(attrs)
            lines.append(row)

    objects = global_layer.get("objects_static")
    if isinstance(objects, list) and objects:
        lines.append("objects:")
        for item in objects:
            if not isinstance(item, dict):
                continue
            row = " - " + " | ".join(p for p in (_one_line_str(item.get("object_id")), _one_line_str(item.get("description"))) if p)
            det = "; ".join(p for p in (_one_line_str(item.get("shape_and_color")), _one_line_str(item.get("position"))) if p)
            if det:
                row += " :: " + det
            lines.append(row)

    segments = dynamic_layer.get("timeline_segments")
    if isinstance(segments, list) and segments:
        lines.append("timeline:")
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            basic = seg.get("segment_basic_info") if isinstance(seg.get("segment_basic_info"), dict) else {}
            ts = _one_line_str(basic.get("timestamp_range"))
            sd = _one_line_str(basic.get("segment_description"))
            head = f" - {ts}" if ts else " -"
            if sd:
                head += f" {sd}"
            lines.append(head.rstrip())
            seg_a = seg.get("audio") if isinstance(seg.get("audio"), dict) else {}
            for dl in seg_a.get("dialogue_lines", []) or []:
                if not isinstance(dl, dict):
                    continue
                txt = _one_line_str(dl.get("text"))
                if txt:
                    sp = _one_line_str(dl.get("speaker"))
                    line = (f"   - dialogue {sp}: " if sp else "   - dialogue: ") + txt
                    if _one_line_str(dl.get("timestamp")):
                        line += f" ({_one_line_str(dl.get('timestamp'))})"
                    lines.append(line)
            for al in seg.get("alive_subjects", []) or []:
                if not isinstance(al, dict):
                    continue
                act = al.get("action") if isinstance(al.get("action"), dict) else {}
                parts = [p for p in (_one_line_str(act.get("primary_action")), _one_line_str(act.get("interaction")), _one_line_str(act.get("facial_expression"))) if p]
                if parts:
                    lines.append(f"   - action {_one_line_str(al.get('subject_id'))}: " + "; ".join(parts))
            for ob in seg.get("objects", []) or []:
                if not isinstance(ob, dict):
                    continue
                st = ob.get("dynamic_state") if isinstance(ob.get("dynamic_state"), dict) else {}
                parts = [p for p in (_one_line_str(st.get("state_change")), _one_line_str(st.get("motion_detail"))) if p]
                if parts:
                    lines.append(f"   - objects {_one_line_str(ob.get('object_id'))}: " + "; ".join(parts))

    if isinstance(reference_layer, list):
        lines.extend(str(line) for line in reference_layer if str(line).strip())
    return "\n".join(line for line in lines if line.strip())


def ensure_preview_figure_tokens(prompt: str, num_images: int) -> str:
    """Ensure `<Figure 1>`..`<Figure M>` tokens exist in `prompt` and apply SandAI JSON markdown normalization."""
    if num_images <= 0:
        return normalize_preview_prompt(prompt)
    missing = [i for i in range(1, num_images + 1) if f"<Figure {i}>" not in prompt]
    if missing:
        hints = [
            ("The first frame refers to <Figure 1>" if i == 1 else f"Reference image {i} refers to <Figure {i}>")
            for i in missing
        ]
        try:
            obj = json.loads(prompt)
            if not isinstance(obj, dict):
                raise ValueError("not a JSON object")
            existing = list(obj.get("reference_layer", [])) if isinstance(obj.get("reference_layer"), list) else []
            obj["reference_layer"] = existing + hints
            prompt = json.dumps(obj, ensure_ascii=False)
        except (json.JSONDecodeError, TypeError, ValueError):
            prompt = prompt + "reference_layer:" + "; ".join(hints)
    return normalize_preview_prompt(prompt)


def _is_strict_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _extract_flat_token_ids(raw_tokens: Any) -> Optional[list[int]]:
    """Extract an unambiguous single token-ID sequence from a ComfyUI `clip.tokenize` output, or None."""
    if isinstance(raw_tokens, (list, tuple)) and raw_tokens and all(_is_strict_int(x) for x in raw_tokens):
        return list(raw_tokens)
    if isinstance(raw_tokens, dict) and len(raw_tokens) == 1:
        val = next(iter(raw_tokens.values()))
        if isinstance(val, list) and len(val) == 1 and isinstance(val[0], list):
            chunk = val[0]
            if chunk and all(isinstance(x, (tuple, list)) and len(x) >= 1 and _is_strict_int(x[0]) for x in chunk):
                return [int(x[0]) for x in chunk]
            if chunk and all(_is_strict_int(x) for x in chunk):
                return [int(x) for x in chunk]
    return None


def _extract_hf_batch0_token_ids(raw_ids: Any) -> Optional[list[int]]:
    """Extract the single-sequence token IDs from a HuggingFace tokenizer `input_ids` field (batch size 1)."""
    if isinstance(raw_ids, torch.Tensor):
        if raw_ids.dtype == torch.bool or raw_ids.is_floating_point():
            return None
        if raw_ids.ndim == 2 and raw_ids.shape[0] == 1 and raw_ids.shape[1] > 0:
            return [int(x) for x in raw_ids[0].tolist()]
        if raw_ids.ndim == 1 and raw_ids.shape[0] > 0:
            return [int(x) for x in raw_ids.tolist()]
        return None
    if isinstance(raw_ids, (list, tuple)) and len(raw_ids) == 1 and isinstance(raw_ids[0], (list, tuple)):
        row = raw_ids[0]
        if row and all(_is_strict_int(x) for x in row):
            return list(row)
        return None
    if isinstance(raw_ids, (list, tuple)) and raw_ids and all(_is_strict_int(x) for x in raw_ids):
        return list(raw_ids)
    return None


def extract_preview_figure_special_tokens(
    prompt: str,
    text_feature: torch.Tensor,
    num_images: int,
    *,
    tokenizer: Any = None,
    clip: Any = None,
    encoded_tokens: Any = None,
) -> list[torch.Tensor]:
    """Pool `text_feature [L, D]` over each `<Figure k>` span with STRICT 1:1 token-to-embedding alignment.

    Matches SandAI `Qwen35TextEncoder.get_special_token` without heuristic BOS shifts or independent
    prefix-length guesses:
      1. Normalizes structured JSON prompts via `normalize_preview_prompt`.
      2. Resolves exact spans via HF fast tokenizer `offset_mapping` ONLY when `len(offsets) == L`
         (and when conditioning token IDs are supplied, ONLY when HF `input_ids` matches them 1:1), OR
      3. Matches the exact unique contiguous token-ID subsequence for `<Figure k>` inside the exact
         `encoded_tokens` sequence ONLY when `len(full_ids) == L`.
      4. Raises `ValueError` whenever alignment is ambiguous, unparseable, or mismatched.
    """
    if num_images <= 0:
        return []
    norm_prompt = normalize_preview_prompt(prompt)
    feat = text_feature[0] if text_feature.ndim == 3 else text_feature
    if feat.ndim != 2 or feat.shape[0] <= 0:
        raise ValueError(f"Expected 2D [L, D] text_feature, got {tuple(text_feature.shape)}")
    seq_len = int(feat.shape[0])

    # Unwrap HuggingFace tokenizer from ComfyUI CLIP objects when present.
    hf_tok = tokenizer
    if hf_tok is None and clip is not None:
        tok_obj = getattr(clip, "tokenizer", None)
        for attr in ("tokenizer", "qwen", "qwen3", "qwen25", "clip_l", "t5xxl"):
            cand = getattr(tok_obj, attr, None) if tok_obj is not None else None
            inner = getattr(cand, "tokenizer", cand)
            if inner is not None and callable(inner):
                hf_tok = inner
                break
        if hf_tok is None and tok_obj is not None and callable(getattr(tok_obj, "tokenizer", None)):
            hf_tok = tok_obj.tokenizer

    # Precompute exact encoded token IDs FIRST if available.
    # Distinguish unavailable conditioning tokens (`encoded_tokens is None` and no `clip.tokenize`)
    # from supplied-but-unparseable (e.g. multi-chunk) conditioning tokens: NEVER fall back to
    # length-only offsets when conditioning tokens were supplied!
    full_ids: Optional[list[int]] = None
    if encoded_tokens is not None:
        full_ids = _extract_flat_token_ids(encoded_tokens)
        if full_ids is None:
            raise ValueError(
                "Supplied `encoded_tokens` has an unsupported or multi-chunk layout; cannot establish "
                "unambiguous 1:1 token-to-embedding alignment for Preview <Figure k> tokens."
            )
    elif clip is not None and hasattr(clip, "tokenize"):
        clip_tok_out = clip.tokenize(norm_prompt)
        full_ids = _extract_flat_token_ids(clip_tok_out)
        if full_ids is None:
            raise ValueError(
                "`clip.tokenize` returned an unsupported or multi-chunk layout; cannot establish "
                "unambiguous 1:1 token-to-embedding alignment for Preview <Figure k> tokens."
            )
    if full_ids is not None and len(full_ids) != seq_len:
        raise ValueError(
            f"Encoded token sequence length ({len(full_ids)}) != text_feature length ({seq_len}); "
            "cannot establish unambiguous 1:1 token-to-embedding alignment for Preview <Figure k> tokens."
        )

    # Precompute exact offset_mapping ONLY when:
    #   (a) len(offset_mapping) == seq_len, AND
    #   (b) whenever encoded token IDs (`full_ids`) are known, HF batch-0 `input_ids` matches `full_ids` EXACTLY!
    exact_offsets: Optional[list[tuple[int, int]]] = None
    if hf_tok is not None:
        try:
            enc = hf_tok([norm_prompt], return_offsets_mapping=True, truncation=False)
            raw_off = enc["offset_mapping"][0]
            if len(raw_off) == seq_len:
                if full_ids is not None:
                    raw_hf_ids = enc.get("input_ids") if (isinstance(enc, dict) or hasattr(enc, "get")) else None
                    hf_ids = _extract_hf_batch0_token_ids(raw_hf_ids)
                    if hf_ids is not None and hf_ids == full_ids:
                        exact_offsets = [(int(s), int(e)) for s, e in raw_off]
                else:
                    exact_offsets = [(int(s), int(e)) for s, e in raw_off]
        except (TypeError, KeyError, NotImplementedError, AttributeError):
            exact_offsets = None

    def _span_indices_for(target: str) -> list[int]:
        start_c = norm_prompt.find(target)
        if start_c < 0:
            raise ValueError(
                f"Preview reference-image token {target!r} not found in normalized prompt; "
                "include it in the prompt or run `ensure_preview_figure_tokens`."
            )
        end_c = start_c + len(target)

        if exact_offsets is not None:
            idxs = [
                i
                for i, (s, e) in enumerate(exact_offsets)
                if s < e and max(s, start_c) < min(e, end_c)
            ]
            if idxs:
                return idxs

        if full_ids is not None:
            target_ids: Optional[list[int]] = None
            if hf_tok is not None and hasattr(hf_tok, "encode"):
                try:
                    t_enc = hf_tok.encode(target, add_special_tokens=False)
                    if isinstance(t_enc, list) and t_enc and all(isinstance(x, int) for x in t_enc):
                        target_ids = t_enc
                except Exception:
                    target_ids = None
            if target_ids is None and clip is not None and hasattr(clip, "tokenize"):
                target_ids = _extract_flat_token_ids(clip.tokenize(target))
            if target_ids:
                matches = [
                    i
                    for i in range(len(full_ids) - len(target_ids) + 1)
                    if full_ids[i : i + len(target_ids)] == target_ids
                ]
                if len(matches) == 1:
                    st = matches[0]
                    return list(range(st, st + len(target_ids)))

        raise ValueError(
            f"Unable to establish unambiguous 1:1 token-to-embedding alignment for {target!r} "
            f"(text_feature length={seq_len}); connect a HuggingFace fast tokenizer with exact offset_mapping "
            "or pass `ref_image_special_token_embedding` explicitly."
        )

    out: list[torch.Tensor] = []
    for k in range(1, num_images + 1):
        idxs = _span_indices_for(f"<Figure {k}>")
        pooled = feat[idxs].float().mean(dim=0, keepdim=True).to(dtype=feat.dtype).detach().cpu()
        out.append(pooled)
    return out


@dataclass
class Magi2References:
    """Reference latents in slot order (`audio_parents[k] = video index` or `-1` for standalone audio).

    On MAGI-2-preview (`use_multimodal_rope=False`), each reference image may carry a leading
    text-encoder special-token embedding in `image_special_tokens` (`[1, text_in_channels]` each),
    routed as `TEXT` at coord `[t_off, -1, -1, 1, h_i, w_i, 1, h_i, w_i]` matching SandAI
    `SingleData.coords_to_cat`.
    """

    audios: list[torch.Tensor] = field(default_factory=list)   # [A_ref, 64]
    images: list[torch.Tensor] = field(default_factory=list)   # [C, 1, h, w]
    videos: list[torch.Tensor] = field(default_factory=list)   # [C, t, h, w]
    audio_parents: list[int] = field(default_factory=list)
    image_special_tokens: list[torch.Tensor] = field(default_factory=list)  # [1, text_dim] per ref image

    def normalized_audio_parents(self) -> list[int]:
        if not self.audios:
            if self.audio_parents:
                raise ValueError(f"audio_parents has {len(self.audio_parents)} entries but audios is empty")
            return []
        parents = [-1] * len(self.audios) if not self.audio_parents else list(self.audio_parents)
        if len(parents) != len(self.audios):
            raise ValueError(
                f"len(audio_parents) ({len(parents)}) != len(audios) ({len(self.audios)})"
            )
        n_vids = len(self.videos)
        for idx, p in enumerate(parents):
            if p != -1 and not (0 <= p < n_vids):
                raise ValueError(
                    f"audio_parents[{idx}]={p} out of range for {n_vids} reference videos (expected -1 or 0..{n_vids - 1})"
                )
        return parents

    def normalized_image_special_tokens(
        self, multimodal: bool, *, text_in_channels: Optional[int] = None
    ) -> list[torch.Tensor]:
        if not self.images:
            if self.image_special_tokens:
                raise ValueError(
                    f"image_special_tokens has {len(self.image_special_tokens)} entries but images is empty"
                )
            return []
        if not multimodal and not self.image_special_tokens:
            raise ValueError(
                "MAGI-2-preview reference images require one designated text-encoder special-token embedding "
                "per image in `Magi2References.image_special_tokens` (matching SandAI `SingleData`)."
            )
        if not self.image_special_tokens:
            return []
        if len(self.image_special_tokens) != len(self.images):
            raise ValueError(
                f"len(image_special_tokens) ({len(self.image_special_tokens)}) != len(images) ({len(self.images)})"
            )
        out: list[torch.Tensor] = []
        for tok in self.image_special_tokens:
            t2 = tok.unsqueeze(0) if tok.ndim == 1 else tok
            if t2.ndim != 2 or t2.shape[0] != 1 or not t2.is_floating_point() or not torch.isfinite(t2).all():
                raise ValueError(
                    f"Each image_special_token must be a finite float tensor of shape [1, D] or [D], "
                    f"got {tok.dtype} {tuple(tok.shape)}"
                )
            if text_in_channels is not None and int(t2.shape[1]) != int(text_in_channels):
                raise ValueError(
                    f"image_special_token width {int(t2.shape[1])} != text_in_channels {int(text_in_channels)}"
                )
            out.append(t2)
        return out


def _snap(frames: float) -> float:
    return round(frames) if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6) else frames


def tail_frames(fps: float) -> int:
    return 1 if math.isclose(float(fps), 25.0, abs_tol=1e-3) else 0


def latent_lengths(
    seconds: float,
    fps: float,
    config: Magi2Config,
    *,
    audio_latent_fps: float | None = None,
) -> tuple[int, int]:
    """Return `(video_latent_t, audio_latent_len)` for a request of `seconds` at `fps`.

    Matches official SandAI timing for all 3 variants:
      - Preview (`fps=12.5`, `vae_stride[0]=8` expressed in 25fps units while Wan2.2 VAE physical stride is 4):
        `video_t = (round(seconds * fps * 2) - 1) // 8 + 1`, `audio_len = round(seconds * audio_latent_fps)`.
      - Flagship & Refiner (`fps=25.0`, `vae_stride[0]=4`):
        `video_t = ceil((seconds * fps - 1 - tail) / 4) + 1`, `audio_len = ceil(clip_sec * audio_latent_fps)`.
    """
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(f"Duration must be positive and finite, got {seconds}")
    stride = config.sampling.vae_stride[0]
    a_fps = float(config.sampling.audio_latent_fps if audio_latent_fps is None else audio_latent_fps)
    if config.variant == "preview" and stride == 8:
        video_frame_length = int(round(seconds * float(fps) * 2.0))
        video_t = max(1, (video_frame_length - 1) // stride + 1)
        audio_len = max(1, int(round(seconds * a_fps)))
        return video_t, audio_len
    tail = tail_frames(fps)
    video_t = max(1, math.ceil((_snap(seconds * fps) - 1 - tail) / stride) + 1)
    clip_sec = (1 + stride * (video_t - 1) + tail) / float(fps)
    audio_len = max(1, math.ceil(clip_sec * a_fps))
    return video_t, audio_len


def sample_stream_noise(
    shape: tuple[int, ...],
    *,
    seed: int,
    stream: str,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Deterministic host-drawn Gaussian noise per stream (`base_video`, `base_audio`)."""
    digest = hashlib.sha256(f"{seed}:{stream}".encode("utf-8")).digest()
    gen = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return torch.randn(shape, generator=gen, dtype=torch.float32).to(device)


def shift_schedule(t: torch.Tensor, shift: float) -> torch.Tensor:
    return (shift * t) / (1.0 + (shift - 1.0) * t)


def patchify_video_latent(latent: torch.Tensor) -> torch.Tensor:
    """`[C, T, H, W]` -> `[T*H*W, C]`."""
    return latent.flatten(1).transpose(0, 1).contiguous()


class Magi2Sequence:
    """Constructs the unified `(video, audio, text, references)` token sequence for denoising."""

    def __init__(
        self,
        config: Magi2Config,
        *,
        grid: tuple[int, int, int],
        fps: float,
        audio_len: int,
        text: torch.Tensor,
        refs: Optional[Magi2References] = None,
        audio_latent_fps: Optional[float] = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.config = config
        self.grid = grid
        self.fps = float(fps)
        if not math.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError(f"Magi2Sequence fps must be positive and finite, got {fps}")
        self.audio_latent_fps = float(
            config.sampling.audio_latent_fps if audio_latent_fps is None else audio_latent_fps
        )
        if not math.isfinite(self.audio_latent_fps) or self.audio_latent_fps <= 0.0:
            raise ValueError(f"Magi2Sequence audio_latent_fps must be positive and finite, got {self.audio_latent_fps}")
        self.device = torch.device(device)
        self.refs = refs or Magi2References()
        self._audio_parents = self.refs.normalized_audio_parents()
        self._image_special_tokens = self.refs.normalized_image_special_tokens(
            config.use_multimodal_rope, text_in_channels=config.text_in_channels
        )
        self._use_preview_ref_img_tokens = (not config.use_multimodal_rope) and bool(self._image_special_tokens)

        self.v_tokens = math.prod(grid)
        self.a_tokens = int(audio_len)
        self.t_tokens = int(text.shape[0])

        chunks: list[tuple[int, Optional[torch.Tensor]]] = [(AUDIO, a.to(self.device)) for a in self.refs.audios]
        text_parts: list[torch.Tensor] = [text.to(self.device)]
        for k, img in enumerate(self.refs.images):
            if self._use_preview_ref_img_tokens:
                chunks.append((TEXT, None))
                text_parts.append(self._image_special_tokens[k].to(self.device))
            chunks.append((VIDEO, patchify_video_latent(img.to(self.device))))
        chunks += [(VIDEO, patchify_video_latent(v.to(self.device))) for v in self.refs.videos]

        sizes = [self.v_tokens, self.a_tokens, self.t_tokens] + [
            1 if rows is None else rows.shape[0] for _, rows in chunks
        ]
        self.valid = sum(sizes)
        self.total = self.valid

        modalities = [VIDEO, AUDIO, TEXT] + [m for m, _ in chunks]
        self.modality = torch.repeat_interleave(
            torch.tensor(modalities, device=self.device, dtype=torch.long),
            torch.tensor(sizes, device=self.device, dtype=torch.long),
        )
        self.coords = self._build_coords()

        self.static_x = torch.zeros((self.total, max(config.video_in_channels, config.audio_in_channels)), device=self.device)
        cursor = self.v_tokens + self.a_tokens + self.t_tokens
        for _, rows in chunks:
            if rows is None:
                cursor += 1
                continue
            self.static_x[cursor : cursor + rows.shape[0], : rows.shape[1]] = rows.float()
            cursor += rows.shape[0]
        self.text = torch.cat(text_parts, dim=0)

    def _build_coords(self) -> torch.Tensor:
        samp = self.config.sampling
        t_len, h_len, w_len = self.grid
        multimodal = self.config.use_multimodal_rope
        audio_parents = self._audio_parents

        if not multimodal:
            # Preview & Refiner 3-axis RoPE matching SandAI `SingleData.coords_to_cat`
            # (`time_aligned_rope=False`): integer frame indices on video, rescaled audio axis,
            # negative-offset text coords, and ref images placed at `t_len + 2 + k`.
            coords_list: list[torch.Tensor] = [
                get_coords(self.grid, self.grid, device=self.device)
            ]
            if self.a_tokens > 0:
                magic_audio_ref_t = (self.a_tokens - 1) // 8 + 1
                coords_list.append(
                    get_coords((self.a_tokens, 1, 1), (magic_audio_ref_t, 1, 1), device=self.device)
                )
            if self.t_tokens > 0:
                coords_list.append(
                    get_coords(
                        (self.t_tokens, 1, 1),
                        (1, 1, 1),
                        device=self.device,
                        offset_thw=(-float(self.t_tokens), 0.0, 0.0),
                    )
                )
            # Optional references on Preview (audios, images, videos in chunk order)
            t_cursor = float(t_len + 2)
            for k, (a, parent) in enumerate(zip(self.refs.audios, audio_parents)):
                n = a.shape[0]
                ref_a = (n - 1) // 8 + 1
                coords_list.append(
                    get_coords((n, 1, 1), (ref_a, 1, 1), device=self.device, offset_thw=(t_cursor, 0.0, 0.0))
                )
                t_cursor += float(ref_a + 2)
            for k, img in enumerate(self.refs.images):
                ih, iw = img.shape[-2:]
                t_off = float(t_len + 2 + k) if not self.refs.audios else t_cursor
                if self._use_preview_ref_img_tokens:
                    # Matches SandAI `SingleData.coords_to_cat`: leading TEXT special token at (t_off, -1, -1).
                    coords_list.append(
                        torch.tensor(
                            [[t_off, -1.0, -1.0, 1.0, float(ih), float(iw), 1.0, float(ih), float(iw)]],
                            device=self.device,
                            dtype=torch.float32,
                        )
                    )
                coords_list.append(
                    get_coords((1, ih, iw), (1, ih, iw), device=self.device, offset_thw=(t_off, 0.0, 0.0))
                )
                t_cursor = max(t_cursor, t_off + 1.0)
            for vid in self.refs.videos:
                vt, vh, vw = vid.shape[1:]
                t_cursor += 1.0
                coords_list.append(
                    get_coords((vt, vh, vw), (vt, vh, vw), device=self.device, offset_thw=(t_cursor, 0.0, 0.0))
                )
                t_cursor += float(vt + 1)
            return torch.cat(coords_list, dim=0)

        # Flagship 4-axis multimodal RoPE with shared SequenceClock (`gh_magi2_data_proxy.py`).
        clock = SequenceClock(self.audio_latent_fps, samp.time_pos_fps, samp.vae_stride[0], self.device)
        seconds = max(clock.video_seconds(t_len, self.fps), clock.audio_seconds(self.a_tokens))
        coords_list = []
        cursor = 0

        def _append(c9: torch.Tensor, group: int, *, is_text: bool = False) -> None:
            n = c9.shape[0]
            axis = (
                torch.arange(group, group + n, device=self.device)
                if is_text
                else torch.full((n,), group, device=self.device)
            )
            coords_list.append(to_4axis(c9, axis, zero_thw=is_text))

        _append(get_coords(self.grid, self.grid, clock.video_positions(t_len, self.fps, seconds), self.device), cursor)
        cursor += 1
        if self.a_tokens > 0:
            a_pos = clock.audio_positions(self.a_tokens, 0.0, seconds)
            _append(get_coords((self.a_tokens, 1, 1), (self.a_tokens, 1, 1), a_pos, self.device), cursor)
            cursor += 1
        if self.t_tokens > 0:
            _append(get_coords((self.t_tokens, 1, 1), (1, 1, 1), device=self.device), cursor, is_text=True)
            cursor += self.t_tokens + 1

        paired = {p: k for k, p in enumerate(audio_parents) if p != -1}
        slots: list[tuple[tuple[str, int], float]] = [
            (("audio", k), clock.audio_seconds(a.shape[0]))
            for k, (a, parent) in enumerate(zip(self.refs.audios, audio_parents))
            if parent == -1
        ]
        slots += [(("image", k), 0.0) for k in range(len(self.refs.images))]
        for k, v in enumerate(self.refs.videos):
            span = clock.video_seconds(v.shape[1], REFERENCE_VIDEO_FPS)
            if k in paired:
                span = max(span, clock.audio_seconds(self.refs.audios[paired[k]].shape[0]))
            slots.append((("video", k), span))

        where: dict[tuple[str, int], tuple[int, float]] = {}
        start_t = (seconds + 1.0) * samp.time_pos_fps
        for key, span in slots:
            where[key] = (cursor, start_t)
            cursor += 1
            start_t += (span + 1.0) * samp.time_pos_fps

        for k, (a, parent) in enumerate(zip(self.refs.audios, audio_parents)):
            group, t0 = where[("audio", k) if parent == -1 else ("video", parent)]
            n = a.shape[0]
            _append(get_coords((n, 1, 1), (n, 1, 1), clock.audio_positions(n, t0), self.device), group)
        for k, img in enumerate(self.refs.images):
            group, t0 = where[("image", k)]
            ih, iw = img.shape[-2:]
            _append(get_coords((1, ih, iw), (1, ih, iw), torch.tensor([t0], device=self.device), self.device), group)
        for k, vid in enumerate(self.refs.videos):
            group, t0 = where[("video", k)]
            vt, vh, vw = vid.shape[1:]
            _append(
                get_coords((vt, vh, vw), (vt, vh, vw), t0 + clock.video_positions(vt, REFERENCE_VIDEO_FPS), self.device),
                group,
            )
        return torch.cat(coords_list, dim=0)

    def build_step_inputs(
        self,
        video: torch.Tensor,
        video_t: torch.Tensor,
        audio: torch.Tensor,
        audio_t: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Assemble `(x [total, C], time_features [total, time_dim])` for one denoising step."""
        x = self.static_x.clone()
        x[: self.v_tokens, : video.shape[0]] = patchify_video_latent(video).float()
        raw_t = torch.zeros(self.total, device=self.device, dtype=torch.float32)
        raw_t[: self.v_tokens] = video_t.float().to(self.device).repeat_interleave(
            self.v_tokens // video_t.numel()
        )
        if self.a_tokens > 0:
            x[self.v_tokens : self.v_tokens + self.a_tokens, : audio.shape[1]] = audio.float()
            raw_t[self.v_tokens : self.v_tokens + self.a_tokens] = float(audio_t)
        time_dim = self.config.sampling.time_channel_dim
        if time_dim <= 0:
            time_features = torch.empty((self.total, 0), device=self.device, dtype=torch.float32)
        else:
            time_features = sinusoidal_embedding_1d(time_dim, raw_t)
        return x, time_features

    def forward(
        self,
        model: Magi2Transformer,
        video: torch.Tensor,
        video_t: torch.Tensor,
        audio: torch.Tensor,
        audio_t: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, time_features = self.build_step_inputs(video, video_t, audio, audio_t)
        out = model(x, self.text, self.coords, self.modality, time_features, self.valid)
        t_len, h_len, w_len = self.grid
        video_v = out[: self.v_tokens, : video.shape[0]].reshape(t_len, h_len, w_len, -1).permute(3, 0, 1, 2)
        audio_v = out[self.v_tokens : self.v_tokens + self.a_tokens, : audio.shape[1]]
        return video_v, audio_v


def _build_video_cfg_tensor(
    t_len: int,
    video_cfg_scale: float,
    *,
    cfg_trick_frames: int = 0,
    cfg_trick_value: float = 2.0,
    device: torch.device,
) -> torch.Tensor:
    """Per-frame video CFG tensor matching SandAI `Magi2PreviewSampler.precalculate_cfg`."""
    v_cfg = torch.full((1, t_len, 1, 1), float(video_cfg_scale), device=device, dtype=torch.float32)
    if int(cfg_trick_frames) > 0:
        n_trick = min(t_len, int(cfg_trick_frames))
        v_cfg[:, :n_trick] = min(float(cfg_trick_value), float(video_cfg_scale))
    return v_cfg


class FlowUniPCMultistepScheduler:
    """Self-contained pure-PyTorch Flow-Matching UniPC (bh2) scheduler matching SandAI MAGI-2-preview."""

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        solver_order: int = 2,
        shift: float = 5.0,
        solver_type: str = "bh2",
        predict_x0: bool = True,
        lower_order_final: bool = True,
    ) -> None:
        if solver_type not in ("bh1", "bh2"):
            raise ValueError(f"Unsupported solver_type {solver_type!r}; expected 'bh1' or 'bh2'")
        self.num_train_timesteps = int(num_train_timesteps)
        self.solver_order = max(1, int(solver_order))
        self.shift = float(shift)
        self.solver_type = solver_type
        self.predict_x0 = bool(predict_x0)
        self.lower_order_final = bool(lower_order_final)

        alphas = np.linspace(1.0, 1.0 / self.num_train_timesteps, self.num_train_timesteps)[::-1].copy()
        base_sigmas = 1.0 - alphas
        self.sigma_max = float(base_sigmas[0])
        self.sigma_min = float(base_sigmas[-1])
        self.sigmas: torch.Tensor = torch.empty(0, dtype=torch.float32)
        self.timesteps: torch.Tensor = torch.empty(0, dtype=torch.int64)
        self.num_inference_steps: int = 0
        self.model_outputs: list[Optional[torch.Tensor]] = [None] * self.solver_order
        self.lower_order_nums: int = 0
        self.this_order: int = 1
        self.last_sample: Optional[torch.Tensor] = None
        self.step_index: int = 0

    def set_timesteps(self, num_inference_steps: int, *, shift: Optional[float] = None) -> None:
        steps = max(1, int(num_inference_steps))
        s_val = self.shift if shift is None else float(shift)
        raw = np.linspace(self.sigma_max, self.sigma_min, steps + 1).copy()[:-1]
        shifted = s_val * raw / (1.0 + (s_val - 1.0) * raw)
        timesteps = (shifted * self.num_train_timesteps).astype(np.int64)
        sigmas = np.concatenate([shifted, [0.0]]).astype(np.float32)
        self.sigmas = torch.from_numpy(sigmas)
        self.timesteps = torch.from_numpy(timesteps)
        self.num_inference_steps = steps
        self.model_outputs = [None] * self.solver_order
        self.lower_order_nums = 0
        self.this_order = 1
        self.last_sample = None
        self.step_index = 0

    @staticmethod
    def _alpha_sigma(sigma: float) -> tuple[float, float]:
        return 1.0 - sigma, sigma

    def _convert_model_output(self, model_output: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        sigma_t = float(self.sigmas[self.step_index].item())
        if self.predict_x0:
            return sample.float() - sigma_t * model_output.float()
        return sample.float() - (1.0 - sigma_t) * model_output.float()

    def _uni_p_update(self, sample: torch.Tensor, order: int) -> torch.Tensor:
        m0 = self.model_outputs[-1]
        assert m0 is not None
        x = sample.float()
        sigma_t = float(self.sigmas[self.step_index + 1].item())
        sigma_s0 = float(self.sigmas[self.step_index].item())
        if sigma_t <= 1e-12:
            # Exact analytical limit as sigma_t -> 0+ with lower_order_final (order == 1).
            return m0.to(sample.dtype) if self.predict_x0 else (x - sigma_s0 * m0).to(sample.dtype)

        alpha_t, sigma_t = self._alpha_sigma(sigma_t)
        alpha_s0, sigma_s0 = self._alpha_sigma(sigma_s0)
        lambda_t = math.log(alpha_t) - math.log(sigma_t)
        lambda_s0 = math.log(alpha_s0) - math.log(sigma_s0)
        h = lambda_t - lambda_s0
        device = x.device

        rks: list[float] = []
        d1s: list[torch.Tensor] = []
        for i in range(1, order):
            si = self.step_index - i
            mi = self.model_outputs[-(i + 1)]
            assert mi is not None
            alpha_si, sigma_si = self._alpha_sigma(float(self.sigmas[si].item()))
            lambda_si = math.log(alpha_si) - math.log(sigma_si)
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            d1s.append((mi - m0) / rk)
        rks.append(1.0)
        rks_t = torch.tensor(rks, dtype=torch.float64, device=device)

        hh = -h if self.predict_x0 else h
        h_phi_1 = math.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1.0
        b_h = hh if self.solver_type == "bh1" else h_phi_1

        r_rows = []
        b_vals = []
        fact_i = 1.0
        for i in range(1, order + 1):
            r_rows.append(torch.pow(rks_t, i - 1))
            b_vals.append(h_phi_k * fact_i / b_h)
            fact_i *= float(i + 1)
            h_phi_k = h_phi_k / hh - 1.0 / fact_i

        r_mat = torch.stack(r_rows)
        b_vec = torch.tensor(b_vals, dtype=torch.float64, device=device)

        if d1s:
            d1_stack = torch.stack(d1s, dim=0)  # [K, ...]
            if order == 2:
                rhos_p = torch.tensor([0.5], dtype=torch.float32, device=device)
            else:
                rhos_p = torch.linalg.solve(r_mat[:-1, :-1], b_vec[:-1]).to(dtype=torch.float32)
            pred_res = torch.tensordot(rhos_p, d1_stack, dims=([0], [0]))
        else:
            pred_res = 0.0

        if self.predict_x0:
            x_t = (sigma_t / sigma_s0) * x - (alpha_t * h_phi_1) * m0 - (alpha_t * b_h) * pred_res
        else:
            x_t = (alpha_t / alpha_s0) * x - (sigma_t * h_phi_1) * m0 - (sigma_t * b_h) * pred_res
        return x_t.to(sample.dtype)

    def _uni_c_update(self, model_t: torch.Tensor, last_sample: torch.Tensor, order: int) -> torch.Tensor:
        m0 = self.model_outputs[-1]
        assert m0 is not None
        x = last_sample.float()
        sigma_t = float(self.sigmas[self.step_index].item())
        sigma_s0 = float(self.sigmas[self.step_index - 1].item())
        alpha_t, sigma_t = self._alpha_sigma(sigma_t)
        alpha_s0, sigma_s0 = self._alpha_sigma(sigma_s0)
        lambda_t = math.log(alpha_t) - math.log(sigma_t)
        lambda_s0 = math.log(alpha_s0) - math.log(sigma_s0)
        h = lambda_t - lambda_s0
        device = x.device

        rks: list[float] = []
        d1s: list[torch.Tensor] = []
        for i in range(1, order):
            si = self.step_index - (i + 1)
            mi = self.model_outputs[-(i + 1)]
            assert mi is not None
            alpha_si, sigma_si = self._alpha_sigma(float(self.sigmas[si].item()))
            lambda_si = math.log(alpha_si) - math.log(sigma_si)
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            d1s.append((mi - m0) / rk)
        rks.append(1.0)
        rks_t = torch.tensor(rks, dtype=torch.float64, device=device)

        hh = -h if self.predict_x0 else h
        h_phi_1 = math.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1.0
        b_h = hh if self.solver_type == "bh1" else h_phi_1

        r_rows = []
        b_vals = []
        fact_i = 1.0
        for i in range(1, order + 1):
            r_rows.append(torch.pow(rks_t, i - 1))
            b_vals.append(h_phi_k * fact_i / b_h)
            fact_i *= float(i + 1)
            h_phi_k = h_phi_k / hh - 1.0 / fact_i

        r_mat = torch.stack(r_rows)
        b_vec = torch.tensor(b_vals, dtype=torch.float64, device=device)
        if order == 1:
            rhos_c = torch.tensor([0.5], dtype=torch.float32, device=device)
        else:
            rhos_c = torch.linalg.solve(r_mat, b_vec).to(dtype=torch.float32)

        corr_res: Any = 0.0
        if d1s:
            d1_stack = torch.stack(d1s, dim=0)
            corr_res = torch.tensordot(rhos_c[:-1], d1_stack, dims=([0], [0]))
        d1_t = model_t - m0
        if self.predict_x0:
            x_t = (sigma_t / sigma_s0) * x - (alpha_t * h_phi_1) * m0 - (alpha_t * b_h) * (corr_res + rhos_c[-1] * d1_t)
        else:
            x_t = (alpha_t / alpha_s0) * x - (sigma_t * h_phi_1) * m0 - (sigma_t * b_h) * (corr_res + rhos_c[-1] * d1_t)
        return x_t.to(last_sample.dtype)

    def step(self, model_output: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        use_corrector = self.step_index > 0 and self.last_sample is not None
        model_conv = self._convert_model_output(model_output, sample)
        if use_corrector:
            assert self.last_sample is not None
            sample = self._uni_c_update(model_conv, self.last_sample, self.this_order)

        for i in range(self.solver_order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
        self.model_outputs[-1] = model_conv

        if self.lower_order_final:
            this_order = min(self.solver_order, self.num_inference_steps - self.step_index)
        else:
            this_order = self.solver_order
        self.this_order = max(1, min(this_order, self.lower_order_nums + 1))

        self.last_sample = sample
        prev_sample = self._uni_p_update(sample, self.this_order)
        if self.lower_order_nums < self.solver_order:
            self.lower_order_nums += 1
        self.step_index += 1
        return prev_sample


def zero_snr_ddpm_sigmas(
    num_timesteps: int = 1000,
    *,
    linear_start: float = 0.00085,
    linear_end: float = 0.0120,
    shift_scale: float = 1.0,
    flip: bool = True,
) -> torch.Tensor:
    """Exact SandAI `ZeroSNRDDPMDiscretization` schedule used by MAGI-2-Refiner."""
    betas = torch.linspace(linear_start ** 0.5, linear_end ** 0.5, num_timesteps, dtype=torch.float64) ** 2
    alphas = 1.0 - betas.numpy()
    alphas_cumprod = np.cumprod(alphas, axis=0)
    alphas_cumprod = alphas_cumprod / (shift_scale + (1.0 - shift_scale) * alphas_cumprod)
    ac_sqrt = torch.tensor(alphas_cumprod, dtype=torch.float32).sqrt()
    ac0 = ac_sqrt[0].clone()
    act = ac_sqrt[-1].clone()
    ac_sqrt = (ac_sqrt - act) * (ac0 / (ac0 - act))
    sigmas = torch.flip(ac_sqrt, (0,))
    return torch.flip(sigmas, (0,)) if flip else sigmas


@torch.no_grad()
def denoise_euler(
    model: Magi2Transformer,
    pos_seq: Magi2Sequence,
    *,
    video: torch.Tensor,
    audio: torch.Tensor,
    first_frame: Optional[torch.Tensor] = None,
    steps: int = 16,
    video_shift: float = 7.0,
    audio_shift: float = 3.0,
    neg_seq: Optional[Magi2Sequence] = None,
    video_cfg_scale: float = 1.0,
    audio_cfg_scale: float = 1.0,
    video_cfg_trick_frames: int = 0,
    video_cfg_trick_value: float = 2.0,
    step_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Euler Flow-Matching denoiser supporting Flagship CFG-free and Preview dual-CFG modes."""
    schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    video_ts = shift_schedule(schedule, video_shift)
    audio_ts = shift_schedule(schedule, audio_shift)
    t_len = video.shape[1]
    use_cfg = neg_seq is not None and (video_cfg_scale != 1.0 or audio_cfg_scale != 1.0)
    v_cfg_t = _build_video_cfg_tensor(
        t_len,
        video_cfg_scale,
        cfg_trick_frames=video_cfg_trick_frames,
        cfg_trick_value=video_cfg_trick_value,
        device=video.device,
    )

    def _hold(v: torch.Tensor) -> torch.Tensor:
        if first_frame is None:
            return v
        return torch.cat([first_frame.to(v), v[:, 1:]], dim=1)

    for step_idx in range(steps):
        video = _hold(video)
        vt = video_ts[step_idx].repeat(t_len)
        if first_frame is not None:
            vt[0] = 0.0
        at = float(audio_ts[step_idx].item())

        v_vid, v_aud = pos_seq.forward(model, video, vt, audio, at)
        if use_cfg and neg_seq is not None:
            u_vid, u_aud = neg_seq.forward(model, video, vt, audio, at)
            v_vid = u_vid + v_cfg_t.to(v_vid.dtype) * (v_vid - u_vid)
            v_aud = u_aud + float(audio_cfg_scale) * (v_aud - u_aud)

        dt_v = (video_ts[step_idx] - video_ts[step_idx + 1]).to(video.device)
        dt_a = (audio_ts[step_idx] - audio_ts[step_idx + 1]).to(audio.device)
        video = _hold(video - v_vid * dt_v)
        audio = audio - v_aud * dt_a
        if step_callback is not None:
            step_callback(step_idx + 1, steps)

    return video, audio


@torch.no_grad()
def denoise_unipc(
    model: Magi2Transformer,
    pos_seq: Magi2Sequence,
    *,
    video: torch.Tensor,
    audio: torch.Tensor,
    first_frame: Optional[torch.Tensor] = None,
    steps: int = 50,
    video_shift: float = 5.0,
    audio_shift: float = 5.0,
    solver_order: int = 2,
    neg_seq: Optional[Magi2Sequence] = None,
    video_cfg_scale: float = 5.0,
    audio_cfg_scale: float = 5.0,
    video_cfg_trick_frames: int = 13,
    video_cfg_trick_value: float = 2.0,
    step_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Official SandAI FlowUniPCMultistepScheduler (bh2) denoiser for MAGI-2-preview & Refiner."""
    v_sched = FlowUniPCMultistepScheduler(solver_order=solver_order, shift=video_shift)
    v_sched.set_timesteps(steps, shift=video_shift)
    a_sched = FlowUniPCMultistepScheduler(solver_order=solver_order, shift=audio_shift)
    a_sched.set_timesteps(steps, shift=audio_shift)

    t_len = video.shape[1]
    has_audio = audio.numel() > 0
    use_cfg = neg_seq is not None and (video_cfg_scale != 1.0 or (has_audio and audio_cfg_scale != 1.0))
    v_cfg_t = _build_video_cfg_tensor(
        t_len,
        video_cfg_scale,
        cfg_trick_frames=video_cfg_trick_frames,
        cfg_trick_value=video_cfg_trick_value,
        device=video.device,
    )

    def _hold(v: torch.Tensor) -> torch.Tensor:
        if first_frame is None:
            return v
        return torch.cat([first_frame.to(v), v[:, 1:]], dim=1)

    for step_idx in range(steps):
        video = _hold(video)
        # Match SandAI `Magi2PreviewSampler.prepare_model_input`: t_normalized = int64_timestep / 1000.0
        vt_norm = float(v_sched.timesteps[step_idx].item()) / float(v_sched.num_train_timesteps)
        at_norm = float(a_sched.timesteps[step_idx].item()) / float(a_sched.num_train_timesteps)
        vt = torch.full((t_len,), vt_norm, device=video.device, dtype=torch.float32)
        if first_frame is not None:
            vt[0] = 0.0

        v_vid, v_aud = pos_seq.forward(model, video, vt, audio, at_norm)
        if use_cfg and neg_seq is not None:
            u_vid, u_aud = neg_seq.forward(model, video, vt, audio, at_norm)
            v_vid = u_vid + v_cfg_t.to(v_vid.dtype) * (v_vid - u_vid)
            if has_audio:
                v_aud = u_aud + float(audio_cfg_scale) * (v_aud - u_aud)

        video = _hold(v_sched.step(v_vid, video))
        if has_audio:
            audio = a_sched.step(v_aud, audio)
        if step_callback is not None:
            step_callback(step_idx + 1, steps)

    return video, audio


@torch.no_grad()
def refine_preview_latent(
    refiner_model: Magi2Transformer,
    stage1_video: torch.Tensor,
    *,
    pos_text: torch.Tensor,
    neg_text: Optional[torch.Tensor] = None,
    refiner_height: int = 1088,
    refiner_width: int = 1920,
    steps: int = 5,
    shift: float = 5.0,
    noise_value: int = 220,
    video_cfg_scale: float = 2.0,
    video_cfg_trick_frames: int = 13,
    video_cfg_trick_value: float = 2.0,
    seed: int = 42,
    step_callback: Optional[Callable[[int, int], None]] = None,
) -> torch.Tensor:
    """Official SandAI Stage-2 MAGI-2-Refiner (2x temporal + spatial trilinear upscale + ZeroSNR noise + UniPC)."""
    cfg = refiner_model.config
    dev = stage1_video.device
    h_stride = int(cfg.sampling.vae_stride[1])
    w_stride = int(cfg.sampling.vae_stride[2])
    h_lat = max(1, int(refiner_height) // h_stride)
    w_lat = max(1, int(refiner_width) // w_stride)
    t_lat = int(stage1_video.shape[1]) * 2 - 1

    upsampled = F.interpolate(
        stage1_video.float().unsqueeze(0),
        size=(t_lat, h_lat, w_lat),
        mode="trilinear",
        align_corners=True,
    )[0]

    if int(noise_value) != 0:
        sigmas = zero_snr_ddpm_sigmas(1000, flip=True)
        sigma = float(sigmas[int(noise_value)].item())
        noise = sample_stream_noise(tuple(upsampled.shape), seed=seed, stream="refiner_video", device=dev)
        upsampled = upsampled * sigma + noise * math.sqrt(max(0.0, 1.0 - sigma * sigma))

    empty_audio = torch.zeros((0, cfg.audio_in_channels), device=dev, dtype=torch.float32)
    grid = (t_lat, h_lat, w_lat)
    pos_seq = Magi2Sequence(
        cfg,
        grid=grid,
        fps=float(cfg.sampling.default_fps),
        audio_len=0,
        text=pos_text.to(dev),
        refs=Magi2References(),
        device=dev,
    )
    neg_seq = None
    if neg_text is not None:
        neg_seq = Magi2Sequence(
            cfg,
            grid=grid,
            fps=float(cfg.sampling.default_fps),
            audio_len=0,
            text=neg_text.to(dev),
            refs=Magi2References(),
            device=dev,
        )

    refined_v, _ = denoise_unipc(
        refiner_model,
        pos_seq,
        video=upsampled,
        audio=empty_audio,
        steps=steps,
        video_shift=shift,
        audio_shift=shift,
        neg_seq=neg_seq,
        video_cfg_scale=video_cfg_scale,
        audio_cfg_scale=1.0,
        video_cfg_trick_frames=video_cfg_trick_frames,
        video_cfg_trick_value=video_cfg_trick_value,
        step_callback=step_callback,
    )
    return refined_v
