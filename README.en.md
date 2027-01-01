# AIwood · Tela MAGI-2 Studio for RTX 20 series

[简体中文](README.md) · Windows x64 · CUDA 12.8 · SM75

**Experimental build for compute capability 7.5.** Studio offers W4A8 and INT8 generation. A full render has yet to be tested on a physical RTX 20 series card. A successful preflight confirms file structure and arguments only. Actual rendering can still run out of memory or encounter kernel errors. RTX frame interpolation, refinement, FITQ, FP8 and NVFP4 are disabled.

## Test 2 changes

Open Sampling and memory → Expert chunk. Leave Auto selected for the first short render. With spare VRAM, try 2048 rows before increasing the batch size further. A short input or limited VRAM may reduce the effective row count. Check the log for the requested and actual values.

Compared with 1024 rows, the estimated additional workspace is 58–90 MiB at 2048, 174–270 MiB at 4096 and 407–631 MiB at 8192. Peak VRAM and speed vary with the model, inputs and caching. Performance on RTX 20 hardware has yet to be measured.

## First render

1. Extract the ZIP into its own writable folder, separate from any existing Studio installation. Run **Start-Studio.cmd** and open [Studio on port 3075](http://127.0.0.1:3075/). Select English from the language menu at the top.
2. Install Node.js 18+, 64-bit Python 3.11+, FFmpeg, FFprobe, an NVIDIA driver and CUDA 12 runtime libraries. This ZIP excludes model weights, system runtimes and sample videos.
3. In **Model library**, select your main model, Qwen3.5 27B text encoder, tokenizer and Turbo VAE. Save the paths. Existing weights can be reused. For [sharded W4A8](https://modelscope.cn/models/Alissonerdx/MAGI-2-ComfyUI), keep all 41 shards and `model.safetensors.index.json` together in `w4a8_sharded`.
4. Start with **W4A8, text to video, 352p, 1 second, 12.5 fps**. Use Auto for VRAM and RAM. Leave audio and live previews off. Run Preflight. Enter a prompt such as “Sunlight falls on a houseplant by the window. Its leaves move gently in the breeze.” Generate a clip and play the resulting MP4.
5. After a successful render, try longer clips or first and last frames. Reference mode accepts up to 50 images, subject to available memory. Audio needs EAR VAE and audio statistics. Independent audio references also require NumPy, PyTorch and safetensors in the selected Python environment.

## Optional features

- For dual-drive reading, create the cache on a second physical drive. Keep the original weights. Two partitions on one device share its bandwidth.
- The VOVR runtime and weights are optional. To test upscaling, copy the complete `VOVR` folder from an existing offline edition next to `bin` and restart Studio. VOVR requires a CUDA 13 compatible driver. Test generation and upscaling separately.
- When reporting a failure, include the GPU model, VRAM, driver, model type, size, duration and stage of the failure, plus the first error and a few nearby log lines. Redact private paths and prompts.

Thanks to [Sfumato AI / Tela](https://github.com/sfumato-ai/tela) for the original engine. See the [Business Source License 1.1](LICENSE), [third-party notices](licenses/THIRD_PARTY_NOTICES.txt) and [SM75 patch](tools/tela-next-sm75.patch).


[Expert chunk patch](tools/tela-next-expert-chunk.patch) · [CPU test](tools/tela-next-expert-chunk-test.cpp)
