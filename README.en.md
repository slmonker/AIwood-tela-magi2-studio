# AIwood · Tela MAGI-2 Studio

[简体中文](README.md) · **English**　｜　[Setup and testing](README-English.txt) · [Model options](#model-options) · [License](LICENSE)

Generate MAGI-2 videos locally on Windows with an NVIDIA GPU. The bilingual workspace supports text-to-video, image-to-video, audio and video references, long clips, dual-drive reading and refinement.

**R7 · Tela v0.6.5**　[Release notes](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/tag/v2027.01.03-r7) · [R6 → R7 update](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.03-r7/AIwood-tela-magi2-studio-R6-to-R7-update.zip) · [中文视频](https://slmonker.github.io/AIwood-tela-magi2-studio/references/?lang=zh) · [English video](https://slmonker.github.io/AIwood-tela-magi2-studio/references/?lang=en)

**[Windows x64 standard edition · R7 · 142.9 MiB](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.03-r7/AIwood-tela-magi2-studio-Windows-x64-20270103-r7.zip)**　·　[SHA-256](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.03-r7/AIwood-tela-magi2-studio-Windows-x64-20270103-r7.zip.sha256)　·　[Watch all six clips](https://slmonker.github.io/AIwood-tela-magi2-studio/en.html)

**[RTX 20 series · SM75 R6 experimental build · 19.7 MiB](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.02-r6/AIwood-MAGI2-RTX20-SM75-Windows-x64-20270102-r6.zip)**　[SHA-256](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.02-r6/AIwood-MAGI2-RTX20-SM75-Windows-x64-20270102-r6.zip.sha256) · Use a separate folder and port 3075. W4A8 and INT8 only. Full rendering on RTX 20 hardware remains unverified. Use the standard ZIP for RTX 30, 40 and 50 series cards.

**Model downloads**　[MAGI-2 W4A8 on ModelScope](https://modelscope.cn/models/Alissonerdx/MAGI-2-ComfyUI) · [VOVR on ModelScope](https://modelscope.cn/models/slmonker/VOVR-ComfyUI) · [VOVR on Quark](https://pan.quark.cn/s/5e3cc6d18182) · [Where to put the files](#magi-2-w4a8)

**Bring your own MAGI-2 weights and runtime dependencies.** The standard ZIP includes the compiled engine and excludes the VOVR runtime and weights. Extract it and run `Start-Studio.cmd`. GitHub’s **Source code** archives contain the workspace source, tools and patches.

Thanks to the [Tela team at Sfumato AI](https://github.com/sfumato-ai/tela) for the native inference engine and MAGI-2 support. This independent community build retains Tela’s **[Business Source License 1.1](LICENSE)** and [third-party notices](licenses/THIRD_PARTY_NOTICES.txt).

## R7 · VRAM and reference media

**Upgrading from R6 Standard or VOVR**　Back up Studio, then choose **Update** while idle. For a manual upgrade, close Studio and merge the [R6 → R7 files](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.03-r7/AIwood-tela-magi2-studio-R6-to-R7-update.zip) into the folder containing `launch.mjs`. Keep your models, settings and outputs. Use the separate SM75 build for RTX 20 series cards.

- **VRAM reserve.** Under **Sampling and memory**, keep **VRAM budget** on **Auto**. Use a per-job reserve or set a fixed target with Conservative (3 GiB), Balanced (2 GiB), Aggressive (1.5 GiB) or Custom (1280–4096 MiB). Fixed targets include previews. If VRAM runs out, switch back to Auto.
- **Window guidance.** Tela v0.6.5 checks workspace requirements before sampling. When a single window does not fit, check the log for available VRAM and a suggested frame count, if one fits. Select **Auto windows** or enter the suggested size manually.
- **Reference images.** Two 3840 × 2160 images in the tutorial take an estimated 16,403 visual tokens, above the limit of 16,384. Auto-resizing to 1080p lowers that estimate to 4,163. The 2048, 1080p and 1024 presets accept up to 4, 8 and 16 images respectively. Originals are unchanged.
- **Voice references.** In **References**, add an image or video, enable **Generate audio** and add up to 10 clips. Each clip may last 2–30 seconds and take up to 50 MiB, with a total duration of up to 60 seconds. Click the tags to tell the model whose voice to use. The compatibility engine accepts one clip.

[R7 update poster (Chinese)](docs/AIwood-MAGI2-R7.png)

### Balanced reserve test

RTX 5090 D · MAGI-2 W4A8 · 8 UniPC2 LogSNR steps · no acceleration LoRA · 1280 × 720 · 25 fps

Balanced completed one 10-second render. All 250 frames and the audio track decoded successfully. Free VRAM sampled every 2.5 seconds during sampling ranged from 1,661 to 2,489 MiB. The 2 GiB reserve is a target. This test covers one machine and configuration.

### Reference images and voices

Both videos include narration and on-screen captions. Click a cover to play.

<table>
<tr>
<td width="50%"><a href="https://slmonker.github.io/AIwood-tela-magi2-studio/references/?lang=zh"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/references/cover-zh.jpg" width="100%" alt="中文参考素材教程"></a><br><a href="https://slmonker.github.io/AIwood-tela-magi2-studio/references/?lang=zh"><b>▶ 中文讲解 · 30 秒</b></a> · <a href="https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.03-r7/TELA-MAGI2-References-ZH.mp4">MP4</a></td>
<td width="50%"><a href="https://slmonker.github.io/AIwood-tela-magi2-studio/references/?lang=en"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/references/cover-en.jpg" width="100%" alt="Image and voice reference tutorial"></a><br><a href="https://slmonker.github.io/AIwood-tela-magi2-studio/references/?lang=en"><b>▶ English · 30 s</b></a> · <a href="https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.03-r7/TELA-MAGI2-References-EN.mp4">MP4</a></td>
</tr>
</table>

## AI-generated demos

Select a cover to play a clip. The people and scenes are AI-generated. All six examples are hosted on GitHub and excluded from the Windows ZIP.

### Sparring · Two windows vs. one at 720p

**[▶ Play both clips side by side](https://slmonker.github.io/AIwood-tela-magi2-studio/en.html?compare=720p)**　·　Watch the airborne kick around 7 seconds. Compare the camera angle and the position of each fighter.

RTX 5090 D · W4A8 text to video · 1280 × 720 · 25 fps · 10 s · 16 Euler steps · Spark 25%

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/en.html?film=dojo-two-windows"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/media/dojo-two-windows.jpg" alt="Sparring · Two windows · Airborne kick" width="480"></a><br>
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/en.html?film=dojo-two-windows"><strong>▶ Sparring · Two windows</strong></a><br>
      <strong>Render time 33m 47s</strong><br>
      Studio split the clip into two 145-frame windows with overlap set to 40 frames. Six timed cues were assigned across the two windows. All 16 steps sampled the overlap jointly.
    </td>
    <td width="50%" valign="top">
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/en.html?film=dojo-single-window"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/media/dojo-single-window.jpg" alt="Sparring · One window · Airborne kick" width="480"></a><br>
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/en.html?film=dojo-single-window"><strong>▶ Sparring · One window</strong></a><br>
      <strong>Render time 36m 56s</strong><br>
      With temporary VRAM reused across stages, the entire prompt ran in one window for all 16 steps. The result is 250 frames with no window joins.
    </td>
  </tr>
</table>

Both runs used the same source prompt and seed 42. Both runs used dual-drive reads, 8,192-row expert chunks, a 96 GiB RAM budget and automatic VRAM allocation. Audio and previews were enabled. Step caching, LoRA, interpolation, refinement and upscaling were off.

> The two-window result uses Studio’s elapsed time for the windowing test build. The single-window result uses process time for the memory-optimized test build. Different builds and timing methods limit direct speed comparisons.

### More clips

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/en.html?film=flight-deck"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/media/flight-deck.jpg" alt="From a reflection on the flight deck to a jet climbing through the clouds." width="480"></a><br>
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/en.html?film=flight-deck"><strong>▶ Above the Clouds</strong></a><br>
      Long video · 40 s · 640 × 352
    </td>
    <td width="50%" valign="top">
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/en.html?film=lunch-break"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/media/lunch-break.jpg" alt="Two construction workers share a lunch break. The camera moves from a two-shot to close-ups." width="480"></a><br>
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/en.html?film=lunch-break"><strong>▶ A Couple’s Lunch Break</strong></a><br>
      Reference-to-video · 10 s · 1280 × 720
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/en.html?film=deck-launch"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/media/deck-launch.jpg" alt="A side view gives way to the jet lifting off over the sea." width="480"></a><br>
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/en.html?film=deck-launch"><strong>▶ Catapult Launch</strong></a><br>
      Text-to-video · 10 s · 896 × 512
    </td>
    <td width="50%" valign="top">
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/en.html?film=close-combat"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/media/close-combat.jpg" alt="Two women trade rapid blows in a sunlit room. Upscaled with VOVR 2×." width="480"></a><br>
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/en.html?film=close-combat"><strong>▶ Face to Face</strong></a><br>
      Text-to-video · VOVR 2× · 10 s · 1792 × 1024
    </td>
  </tr>
</table>

## R6 updates

- **From R5**　Wait for jobs to finish, close Studio and back up the installation. Extract the [upgrade ZIP](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.02-r6/AIwood-tela-magi2-studio-R5-to-R6-update.zip) and merge the files beside launch.mjs into your R5 standard or VOVR folder. Keep your existing config.json. The SM75 edition needs its own ZIP.
- **From R6 onward**　Click **Update** while Studio is idle. Studio checks GitHub Releases for the right edition, verifies the SHA-256 digest, backs up changed files and restarts. Keep the server window open. Settings, models, VOVR, caches and outputs stay in place.
- **UniPC2 LogSNR**　Select the new sampler and choose 8 steps. Try a short single-window clip with acceleration LoRA and step caching off. The original UniPC and Euler are still available.

## R5 automatic prompt splitting for long videos

**Write one script. Studio assigns actions and dialogue to the windows the engine actually uses.** Select **Text to video → Euler → Auto windows → Joint sampling at every step**, then generate. You can leave **Split prompt** untouched. The original text stays in the editor.

Before sampling, the engine uses available VRAM and job settings to determine each window’s start and end. If the entire clip fits in one window, it keeps the full prompt. Otherwise it builds one prompt block per window.

- **Timed scripts** — Start at zero and cover the clip without gaps. Put each cue on a new line. The window covering the largest portion of a cue gets its full action and dialogue. Ties favor the closest window center. The adjacent window gets a continuity instruction so the same line is assigned only once.
- **Untimed scripts** — Studio groups paragraphs and complete sentences in order, keeping quoted dialogue together. If there are fewer actions than windows, the remaining windows continue the motion. A single scene description can apply across the clip.
- **Manual control** — Explicit ` || ` segments, structured JSON and manual windows retain their existing behavior. Time gaps or a script duration that differs from the clip can cause a fallback to the full prompt. Check the **Activity log**.

In this 10-second example, the opening description sets the character and location for all windows.

```text
At dawn, the camera follows a girl in a blue coat along a ferry landing.
0–3s: She walks to the end of the wooden pier.
3–6s: She stops and calls across the river, “Is the ferry coming?”
6–10s: She listens. A single horn sounds in the fog.
```

**Check the assignments** in the Activity log. These two 25-second runs used the same window spans. The windows shared frames from 10.72 to 14.28 seconds, while each cue went to just one window.

| Window | Time in clip | Nine cues | Seven cues |
| --- | --- | --- | --- |
| 1 | 0–14.28 s | 1–4 | 1–3 |
| 2 | 10.72–25 s | 5–9 | 4–7 |

Window count varies with the job and available VRAM. Assigning a cue once reduces repeated instructions. The model can still repeat actions or dialogue. Existing demos reflect the versions and settings noted for each clip.

## Disk read-ahead buffers

Under **Sampling and memory**, use **Auto** or set a ceiling of 2, 4, 6 or 8 buffers. The main engine checks free system RAM, the pinned-memory budget and weight chunk size. It can reduce the count under memory pressure. Read-ahead shares memory with resident weights, so a higher ceiling may not improve speed. Check the actual count and pinned RAM in the **Activity log**.

## VRAM and window continuity

The main engine now uses [Tela v0.6.5](https://github.com/sfumato-ai/tela/releases/tag/v0.6.5). Studio selects the appropriate engine for each model. The compatibility engine is unchanged.

- **Single-window VRAM**　Sampling stages share temporary storage when their lifetimes do not overlap. The desktop and preview reserves stay in place. If memory is tight, disable live preview or try automatic windows.
- **Window continuity**　For Euler text-to-video, enable automatic or manual windows. The default joint mode updates shared frames at every sampling step to reduce visible seams. Other options include a fixed prefix, a warm-up before joint sampling and the original engine behavior. Automatic mode can rebalance unusually short final windows.

## Expert chunk size

Open **Sampling and memory → Expert chunk**. Auto keeps the original policy. A manual setting limits the rows processed per expert batch. Start with 2048 and increase it one step at a time if you have spare VRAM. Larger batches use more workspace. The speed gain depends on the workload and hardware.

| Row limit per batch | Estimated additional workspace vs. 1024 rows |
| ---: | ---: |
| 1024 | Baseline |
| 2048 | 58–90 MiB |
| 4096 | 174–270 MiB |
| 8192 | 407–631 MiB |

Check the log for the requested and actual sizes. Memory pressure or short inputs can reduce the actual size. These estimates cover the expert workspace only. Cached weights, resolution and frame count also affect peak VRAM. The separate FITQ workflow does not expose this setting.

## First and last frames and multiple references

- In Image to Video, select a first frame on the left and an optional last frame on the right. You can drop two images together and swap them using the center arrows. The model uses these images to guide the start and end, so decoded frames may differ slightly from the inputs.
- **References** accepts up to 50 images and one video on supported models such as W4A8 and INT8. Start with a few images and check the visual token estimate. With auto-resize enabled, the selected size sets a lower image count limit. Assign clips to speakers in the prompt, for example “Use @audio1 for Lin and @audio2 for Kai.”
- Older QTIP and E8P formats accept only a first frame and up to four reference images. FITQ 1.35 supports text to video only. Check the counter when changing models.

## Render your first clip

<details>
<summary>Verify the ZIP with SHA-256 (optional)</summary>

Open PowerShell in your downloads folder and run the command below. The result should match the hash shown here, ignoring letter case.

```powershell
(Get-FileHash -Algorithm SHA256 .\AIwood-tela-magi2-studio-Windows-x64-20270103-r7.zip).Hash
```

`37758c5b05e1ba157b78a8d719ed83c2e538ab984cad16213598058d41928bac`

</details>

**Requirements**　64-bit Windows, a GeForce RTX 30, 40, or 50 series GPU, a compatible NVIDIA driver, CUDA 12 runtime libraries, Node.js 18+, 64-bit Python 3.11+, FFmpeg, and FFprobe. Supply your own compatible weights. Refiner, FITQ, and RTX interpolation have additional requirements described in [Setup and testing](README-English.txt).

1. Extract the entire Windows package to a new writable folder. Double-click **`Start-Studio.cmd`**. It opens [the local workspace](http://127.0.0.1:3098/). If a previous installation occupies port 3098, exit that installation first.
2. At the top of the page, open **语言 / Language** and select **English**. Go to **Model library** and select the MAGI-2 model, Qwen3.5 27B text encoder, tokenizer, and Turbo VAE. Click **Save locally**. Audio generation also needs the EAR VAE and audio statistics.
3. Start with text-to-video at 352p, 1 second, and 12.5 fps. Leave RAM and VRAM on Auto. Run **Preflight**, then generate the clip. Preflight checks model structure and arguments. Only a real render tests GPU memory use.
4. The browser keeps the most recent draft for this local address. Clear it before leaving a shared computer.

## Read from two drives

[**▶ Watch the 30-second walkthrough**](https://slmonker.github.io/AIwood-tela-magi2-studio/dual-drive/) · English narration and on-screen captions · [Download MP4](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.02-r6/MAGI-2-Dual-Drive-Reading-EN.mp4)

<a href="https://slmonker.github.io/AIwood-tela-magi2-studio/dual-drive/"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/dual-drive/cover.jpg" width="760" alt="Play the English tutorial on setting up dual-drive reading with two physical drives"></a>

Select your primary model, then open **Manage cache → Dual-drive cache**. Use a different physical disk for the cache. Choose **1/2** if space permits and leave at least **26 GiB** free. Click **Build cache**, wait for verification and check both drive letters under **Dual-drive reading**. The video shows a simulated transfer at increased speed.

Two **physically separate drives** can fetch different batches of weights at the same time, reducing the time the GPU spends waiting for the next batch. Two partitions on one drive share its bandwidth. Gains decrease as GPU computation takes up more of the render time.

| Clip length | One drive | Two drives | Time saved |
| --- | ---: | ---: | ---: |
| 5 seconds | 13m 19.89s | 11m 05.46s | 16.8% |
| 10 seconds | 17m 27.83s | 15m 11.04s | 13.1% |

These two runs used an RTX 5090 D, W4A8, 480p, 12.5 fps, and 16 steps. Times cover submission through final output. Hardware, caching, and clip length affect the result.

## Long clips and previews

- **Manual segments** — Use **Split prompt** to insert ` || ` at line breaks or sentence boundaries. For example, `The camera follows a mountain road at dawn || A lake comes into view around the bend`. Each segment applies to one window when the engine actually divides the clip. Separators do not specify durations.
- **Live preview** can show the current window or a combined timeline. This build corrects color mapping for the 48-channel latent preview. Early steps may look blurry. Check the decoded output for final color and detail.
- **Long clips** can be set to 120 seconds on supported models. Windowed generation does not save resumable sampling checkpoints. Test audio and the output path on a short clip first. This build fixes a failure when reading shared EAR audio weights.
- **Framing and finishing** include 16:9, 9:16, 1:1, 4:3, 3:4, and 21:9. Enable Refiner before generating the source clip. RTX 2× interpolation requires a supported RTX 40 or 50 series configuration.

## Model options

| MAGI-2 weights | Dual drive | Available features |
| --- | :---: | --- |
| W4A8, INT8, INT4C ConvRot, W3A8, standard NVFP4, FP8 E4M3 | ✓ | Windowing. In single-window mode, choose Taylor caching or resumable sampling |
| EXL3 2 / 3 / 4 bit and mixed, BF16 / FP16 / FP32, compatible single-file MAGI-2 v3 GGUF | ✓ | Windowing. EXL3 and GGUF have only passed structural checks. Test a short clip first |
| QTIP 2 bit, QTIP mixed 1.5 / 2 bit, E8P 2 bit | ✓ | Single window, image and reference inputs, refinement |
| FITQ 1.35 bpw | ✓ | Experimental text-to-video requiring CUDA-enabled PyTorch |

The interface shows the controls available for the selected model. Taylor caching and resumable sampling are mutually exclusive. Restoring a browser draft restores the editor settings only.

## MAGI-2 W4A8

Download the entire `w4a8_sharded` folder from [Alissonerdx on ModelScope](https://modelscope.cn/models/Alissonerdx/MAGI-2-ComfyUI). Keep all 41 shards and `model.safetensors.index.json` together, for example in `D:\AI\models\w4a8_sharded\`. Select that folder in the model directory settings, save it, choose **W4A8** and run the model preflight. If you already have the shards, point Studio to the existing folder.

## VOVR

**[Download VOVR weights on ModelScope](https://modelscope.cn/models/slmonker/VOVR-ComfyUI)** · [Quark mirror](https://pan.quark.cn/s/5e3cc6d18182) · [SHA-256 checksums](https://modelscope.cn/models/slmonker/VOVR-ComfyUI/resolve/master/SHA256SUMS.txt)

- **VOVR offline edition R6** includes all five weights and the upscaling runtime. Download individual files only to replace missing or damaged weights.
- **The R7 standard ZIP linked above** excludes the VOVR runtime and weights. Adding weights alone will leave the upscaling controls unavailable. You can also process exported clips in [ComfyUI-VOVR](https://github.com/slmonker/ComfyUI-VOVR) using that project's folder layout.

**Where to put the files in Studio**　Open the folder containing `Start-Studio.cmd`. Place the `.safetensors` files directly in its `VOVR\models\` subfolder on any writable local drive. The downloads follow the ComfyUI layout. Copy just the files from `diffusion_models`, `vae` and `clip_vision`, keeping the original filenames.

| Download | Role | Size |
| --- | --- | ---: |
| [`vovr_dit_g02_2k_ema.safetensors`](https://modelscope.cn/models/slmonker/VOVR-ComfyUI/resolve/master/diffusion_models/VOVR/vovr_dit_g02_2k_ema.safetensors) | VOVR-Fast backbone | 5.82 GB |
| [`tae_bi_ema.safetensors`](https://modelscope.cn/models/slmonker/VOVR-ComfyUI/resolve/master/vae/VOVR/tae_bi_ema.safetensors) | Image encoder | 83 MB |
| [`dinov2_vitb14.safetensors`](https://modelscope.cn/models/slmonker/VOVR-ComfyUI/resolve/master/clip_vision/VOVR/dinov2_vitb14.safetensors) | Visual features | 346 MB |
| [`lrdec_4k_ema.safetensors`](https://modelscope.cn/models/slmonker/VOVR-ComfyUI/resolve/master/vae/VOVR/lrdec_4k_ema.safetensors) | Decoder for 2× upscaling | 110 MB |
| [`fcvae_ema.safetensors`](https://modelscope.cn/models/slmonker/VOVR-ComfyUI/resolve/master/vae/VOVR/fcvae_ema.safetensors) | Alternative decoder, optional for 2× | 507 MB |

```text
AIwood-MAGI2-VOVR/
├── Start-Studio.cmd
└── VOVR/
    └── models/
        ├── vovr_dit_g02_2k_ema.safetensors
        ├── tae_bi_ema.safetensors
        ├── dinov2_vitb14.safetensors
        ├── lrdec_4k_ema.safetensors
        └── fcvae_ema.safetensors
```

**Upscaling a clip**　Restart Studio, select a finished video from your local history and click the upscale button in **VOVR Studio 2×** below the player. Studio checks that generation, refinement and interpolation have exited and that enough VRAM is available. The result doubles the width and height, retains the original audio and frame rate, and saves alongside the source with the suffix `_vovr2x.mp4`.

Thanks to [PolyU-VCLab for VOVR](https://github.com/PolyU-VCLab/VOVR) and [Meta for DINOv2](https://github.com/facebookresearch/dinov2).

<details>
<summary>Building the expert chunk feature from source</summary>

Follow the [build instructions](使用说明.md#r7-原生引擎构建--native-build) to apply the [combined patch](tools/tela-studio-v065-combined.patch) once to Tela v0.6.5. See the [build manifest](tools/065-build.json) for checksums. The standard ZIP contains both compiled engines.

</details>

## Credits and distribution

- Thanks to the maintainers and contributors of [sfumato-ai/tela](https://github.com/sfumato-ai/tela). This build adds dual-drive cache management, VRAM scheduling, a bilingual workspace, window progress, and preview changes. The upstream projects and their authors retain their respective rights.
- Thanks to [ComfyUI](https://github.com/Comfy-Org/ComfyUI) for the Wan2.2 preview color coefficients. See [Refiner credits](licenses/Refiner.md) for the refinement components.
- Keep the [Tela license](licenses/LICENSE), [third-party notices](licenses/THIRD_PARTY_NOTICES.txt), [MAGI license](licenses/MAGI-LICENSE.txt), and [credits](licenses/NOTICE) with the package. The Windows ZIP excludes model weights, personal settings, user prompts, uploads, and generated videos.
