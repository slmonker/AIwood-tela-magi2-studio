# AIwood · Tela MAGI-2 Studio

[简体中文](README.md) · **English**　｜　[Setup and testing](README-English.txt) · [License](licenses/LICENSE)

Generate MAGI-2 videos on a Windows PC with an NVIDIA GPU. Connect your existing models and use a local browser interface for text-to-video, image-to-video, reference inputs, long clips, and refinement. Switch between English and Chinese at any time.

This independent community build is based on [Tela by Sfumato AI](https://github.com/sfumato-ai/tela). Thank you to the original team for the native inference engine and MAGI-2 support. **Tela uses the [Business Source License 1.1](licenses/LICENSE).** Read the original terms before use or redistribution.

## Render your first clip

**Requirements**　64-bit Windows, a GeForce RTX 30, 40, or 50 series GPU, a compatible NVIDIA driver, CUDA 12 runtime libraries, Node.js 18+, 64-bit Python 3.11+, FFmpeg, and FFprobe. Supply your own compatible weights. Refiner, FITQ, and RTX interpolation have additional requirements described in [Setup and testing](README-English.txt).

1. Extract the entire Windows package to a new writable folder. Double-click **`Start-Studio.cmd`**. It opens [the local workspace](http://127.0.0.1:3098/). If a previous installation occupies port 3098, exit that installation first.
2. At the top of the page, open **语言 / Language** and select **English**. Go to **Model library** and select the MAGI-2 model, Qwen3.5 27B text encoder, tokenizer, and Turbo VAE. Click **Save locally**. Audio generation also needs the EAR VAE and audio statistics.
3. Start with text-to-video at 352p, 1 second, and 12.5 fps. Leave RAM and VRAM on Auto. Run **Preflight**, then generate the clip. Preflight checks model structure and arguments. Only a real render tests GPU memory use.
4. The browser keeps the most recent draft for this local address. Clear it before leaving a shared computer.

## Read from two drives

Open **Dual-drive cache**. Choose a target drive and cache fraction. Copy the selected weights in batches, enable **Dual-drive reading**, then check the log for bytes read from each drive. Keep the original model intact.

Two **physically separate drives** can fetch different batches of weights at the same time, reducing the time the GPU spends waiting for the next batch. Two partitions on one drive share its bandwidth. Gains decrease as GPU computation takes up more of the render time.

| Clip length | One drive | Two drives | Time saved |
| --- | ---: | ---: | ---: |
| 5 seconds | 13m 19.89s | 11m 05.46s | 16.8% |
| 10 seconds | 17m 27.83s | 15m 11.04s | 13.1% |

These two runs used an RTX 5090 D, W4A8, 480p, 12.5 fps, and 16 steps. Times cover submission through final output. Hardware, caching, and clip length affect the result.

## Long clips and previews

- **Split prompt** inserts ` || ` at line breaks or sentence boundaries. For example, `The camera follows a mountain road at dawn || A lake comes into view around the bend`. Each segment applies to one window when the engine actually divides the clip. Separators do not specify durations.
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

## Credits and distribution

- Thanks to the maintainers and contributors of [sfumato-ai/tela](https://github.com/sfumato-ai/tela). This build adds dual-drive cache management, VRAM scheduling, a bilingual workspace, window progress, and preview changes. The upstream projects and their authors retain their respective rights.
- Thanks to [ComfyUI](https://github.com/Comfy-Org/ComfyUI) for the Wan2.2 preview color coefficients. See [Refiner credits](licenses/Refiner.md) for the refinement components.
- Keep the [Tela license](licenses/LICENSE), [third-party notices](licenses/THIRD_PARTY_NOTICES.txt), [MAGI license](licenses/MAGI-LICENSE.txt), and [credits](licenses/NOTICE) with the package. Model weights, personal settings, prompts, uploads, and generated videos are excluded.

