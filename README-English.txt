AIwood · Tela MAGI-2 Studio  |  Windows x64

Extract all files and run Start-Studio.cmd. See README.en.md for setup and licenses. Supply your own model weights and runtime dependencies.


This build fixes an audio decode failure when windowed generation uses shared tensors in the EAR audio model. Keep your existing weights. Test a short clip with audio before a long run. Automatic windowing does not save a sampling checkpoint. Failed jobs need a fresh render.

Getting started
1. Extract the whole folder to a writable location. The package does not include model weights. Use 64-bit Windows with Node.js 18 or later, Python 3.11 or later, NVIDIA drivers, the CUDA 12 runtime, FFmpeg and FFprobe.
2. Run Start-Studio.cmd. At the top of the MAGI-2 page, open the orange globe menu marked 语言 / Language and select English. The same browser remembers your choice for this local address. You can change languages during a job.
3. Open Model library to locate your primary model, text encoder, tokenizer and Turbo VAE. Audio also needs the EAR VAE and audio statistics. Choose Save locally.
4. Choose a primary model in Create video. For a first test, try W4A8 or INT8 at 352p, 1 second and 12.5 fps. Leave Spark mode and both memory budgets on Auto. Enter a short prompt, run Preflight and then Generate video. Preflight checks the settings and files. A real generation is required to test GPU memory use.

Split a prompt
Choose Split prompt beside the prompt field. Each nonempty line becomes one segment. On a single line without separators, the editor tries sentence boundaries and semicolons. Segments are joined with spaced double bars (` || `). Undo split restores the original before you edit again or reload. This does not change generation settings. When Auto windows or Manual windows actually uses multiple windows, the engine assigns one segment per window, repeating the last if needed and ignoring surplus segments. Splits do not specify exact durations.

Resume your last edit
The editor automatically keeps one local draft. Wait for “Draft saved locally” before closing. Open the same Studio address in the same browser profile to restore the prompt, first frame, references, generation settings, expanded panels and selected output. No render starts automatically. The browser stores copies of dropped media and the uploaded first frame. Reference files added by path or the Windows picker still need to exist at the original location. Use Clear draft on shared machines to remove saved settings and browser copies without deleting originals, model folders or generated videos. Private browsing, clearing site data or limited storage can prevent restoration.

References and advanced settings
Use @image1, @video1 or @audio1 to refer to the selected files. Their Chinese equivalents also work. The interface language does not translate your prompts. Windows controls, filenames and raw messages from third-party tools can remain in their original languages.

The options shown depend on the model. For supported models, Auto windows allows clips up to 120 seconds. Enable Live preview before starting a job in Auto windows or Manual windows. When the clip spans multiple windows, use Combined preview to watch sampled frames in order or Current window to focus on the active section. The step number may restart in each window. An all-window update shows the merged timeline. These silent, low-resolution samples update every two steps and on the last step. The final video replaces them after generation. To save checkpoints, use Single window, Euler and no step cache. Taylor caching can change the result. Test on a short clip first.

During multi-window sampling, the progress bar shows the active window, step and number of layers submitted to the GPU. Each sequential window starts at step 1. The percentage covers all windows. Submitted layers can still be computing. This works with Live preview on or off. If layer events are unavailable, the bar updates after each completed sampling step.

Dual-drive reading
Keep the complete source model in place. Select Manage cache, then Dual-drive cache. Select a second physical SSD and choose a cache fraction, for example 1/2. Check the free space estimate and click Build cache. The cache activates after verification. Separate partitions on one drive do not provide parallel drive bandwidth. Full copy creates an independent copy and is optional.

