AIwood · Tela MAGI-2 Studio  |  Windows x64

R7 · VRAM planning and reference media

In Sampling and memory, set VRAM budget to Auto to choose a VRAM reserve. Auto adjusts for each job. Conservative (3 GiB), Balanced (2 GiB), Aggressive (1.5 GiB) and Custom (1280–4096 whole MiB) include previews in the total. This target applies to the primary and compatibility engines in stage one. Manual VRAM budgets, FITQ and standalone refinement keep their own rules. Actual free VRAM may exceed the target. If you run out of memory, return to Auto.

The main engine uses Tela v0.6.5. It checks workspace requirements for the requested video, audio and references before sampling. If a single window exceeds the budget, check the activity log for the available VRAM and a suggested frame count. Select Auto windows or use the suggested number of frames per window. The model preflight checks files and parameters. Available resources are checked at render time.

Reference generation includes image resizing, visual token estimates and limit warnings. The 2048 long-edge, 1080p and 1024 long-edge presets accept up to 4, 8 and 16 images respectively. With audio generation enabled you can add up to 10 audio references and assign speaker tags in the prompt.

To upgrade R6 Standard or VOVR, wait for all tasks to finish, exit Studio and back up the folder. Merge the R6 to R7 update files at the level containing launch.mjs. For a fresh installation, extract the full Standard ZIP. The compatibility engine and the dedicated RTX 20 version are unchanged. Keep that edition in a separate folder.

R5 adds automatic prompt splitting for long videos. Choose Text to video, Euler, Auto windows and Joint sampling at every step. Enter the full script and generate. Check window times and cue numbers in the Activity log. Disk read-ahead defaults to Auto and also offers a limit of 2, 4, 6 or 8 buffers.

Extract all files and run Start-Studio.cmd. See README.en.md for setup and licenses. Supply your own model weights and runtime dependencies.

2027.01.02 R5  ·  Windows standard edition

Open Sampling and memory and choose Expert chunk. Auto keeps the original policy. For a manual limit, choose 1024, 2048, 4096 or 8192 rows per expert batch. Try 2048 first. Larger batches can improve speed but require more workspace. Check the log for the requested and actual sizes. Memory pressure or a short input can reduce the batch size. This setting is unavailable for FITQ.

Compared with 1024 rows, the standard MAGI-2 expert workspace budget increases by about 58–90 MiB at 2048, 174–270 MiB at 4096 and 407–631 MiB at 8192. Total VRAM use also depends on cached weights and task size. For comparisons, keep the prompt, seed and all other settings fixed. Start a fresh render and compare matching dense and Spark steps separately.

First and last frames and multiple references

- In Image to Video, select a first frame on the left and an optional last frame on the right. You can drop two images together and swap them using the center arrows. The model uses these images to guide the start and end, so decoded frames may differ slightly from the inputs.
- In References, W4A8, INT8 and other supported models accept up to 50 images and one video. Add an image or video first. Click a tag such as @image1 to insert it into the prompt.
- Auto-resize images is off by default. Choose 2048 for up to 4 images, 1080p for up to 8, or 1024 for up to 16. The first and last settings cap the long edge in pixels. The 1080p setting fits within 1920 × 1080, or 1080 × 1920 for portraits. Studio shrinks temporary copies and leaves the originals untouched.
- Check Estimated visual tokens before rendering. Large images and sampled video frames count toward the 16,384 limit. If the estimate is high, choose a smaller size, remove images or shorten the video. Text and audio tags are estimated separately.
- With audio generation enabled, click Add audio or drop up to 10 clips. Each clip must be 2–30 seconds and at most 50 MiB, with a combined duration of up to 60 seconds. Compatibility mode accepts a single clip of up to 30 seconds. Click each tag to identify the speaker in your prompt. For example, “For Lin’s voice, use @audio1. For Kai’s voice, use @audio2.” The model generates a new soundtrack and may vary the voices.
- Older QTIP and E8P formats accept only a first frame and up to four reference images. FITQ 1.35 supports text to video only. Check the counter when changing models.

This build includes the fix for an audio decode failure when windowed generation uses shared tensors in the EAR audio model. Keep your existing weights. Test a short clip with audio before a long run. Automatic windowing does not save a sampling checkpoint. Failed jobs need a fresh render.

Getting started
1. Extract the whole folder to a writable location. The package does not include model weights. Use 64-bit Windows with Node.js 18 or later, Python 3.11 or later, NVIDIA drivers, the CUDA 12 runtime, FFmpeg and FFprobe.
2. Run Start-Studio.cmd. At the top of the MAGI-2 page, open the orange globe menu marked 语言 / Language and select English. The same browser remembers your choice for this local address. You can change languages during a job.
3. Open Model library to locate your primary model, text encoder, tokenizer and Turbo VAE. Audio also needs the EAR VAE and audio statistics. Choose Save locally.
4. Choose a primary model in Create video. For a first test, try W4A8 or INT8 at 352p, 1 second and 12.5 fps. Leave Spark mode and both memory budgets on Auto. Enter a short prompt, run Preflight and then Generate video. Preflight checks the settings and files. A real generation is required to test GPU memory use.

Split a prompt manually
Choose Split prompt beside the prompt field. Each nonempty line becomes one segment. On a single line without separators, the editor tries sentence boundaries and semicolons. Segments are joined with spaced double bars (` || `). Undo split restores the original before you edit again or reload. This does not change generation settings. When Auto windows or Manual windows actually uses multiple windows, the engine assigns one segment per window, repeating the last if needed and ignoring surplus segments. Splits do not specify exact durations.

Resume your last edit
The editor automatically keeps one local draft. Wait for “Draft saved locally” before closing. Open the same Studio address in the same browser profile to restore the prompt, first frame, references, generation settings, expanded panels and selected output. No render starts automatically. The browser stores copies of dropped media and the uploaded first frame. Reference files added by path or the Windows picker still need to exist at the original location. Use Clear draft on shared machines to remove saved settings and browser copies without deleting originals, model folders or generated videos. Private browsing, clearing site data or limited storage can prevent restoration.

References and advanced settings
Use @image1, @video1 or @audio1 to refer to the selected files. Their Chinese equivalents also work. The interface language does not translate your prompts. Windows controls, filenames and raw messages from third-party tools can remain in their original languages.

The options shown depend on the model. For supported models, Auto windows allows clips up to 120 seconds. Enable Live preview before starting a job in Auto windows or Manual windows. When the clip spans multiple windows, use Combined preview to watch sampled frames in order or Current window to focus on the active section. The step number may restart in each window. An all-window update shows the merged timeline. These silent, low-resolution samples update every two steps and on the last step. The final video replaces them after generation. To save checkpoints, use Single window, Euler and no step cache. Taylor caching can change the result. Test on a short clip first.

During multi-window sampling, the progress bar shows the active window, step and number of layers submitted to the GPU. Each sequential window starts at step 1. The percentage covers all windows. Submitted layers can still be computing. This works with Live preview on or off. If layer events are unavailable, the bar updates after each completed sampling step.

Dual-drive reading
Keep the complete source model in place. Select Manage cache, then Dual-drive cache. Select a second physical SSD and choose a cache fraction, for example 1/2. Check the free space estimate and click Build cache. The cache activates after verification. Separate partitions on one drive do not provide parallel drive bandwidth. Full copy creates an independent copy and is optional.

