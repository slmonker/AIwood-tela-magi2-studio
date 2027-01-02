# VOVR-Fast · AIwood

The offline upscaling component runs in a separate Python process. Its model architecture and inference code are adapted from [PolyU-VCLab/VOVR](https://github.com/PolyU-VCLab/VOVR/tree/c4120e381cb6dd20ad48749c9ff01fef6b6e1d67). Visual conditioning uses [DINOv2 ViT-B/14](https://github.com/facebookresearch/dinov2) by Meta. AIwood integrates a local, tiled inference worker with direct model loading, progress reporting and an LRDec 2× preset.

Model files are inside VOVR/models. The bundle includes the Fast DiT checkpoint, TAEBi encoder, DINOv2, LRDec and the FC-VAE decoder. This build uses LRDec. Individual projects retain their own licenses and attribution.

The worker uses the embedded Python runtime, PyTorch, NVIDIA CUDA libraries, PyAV, FFmpeg and other dependencies. Python license text is included at [VOVR/runtime/LICENSE.txt](../VOVR/runtime/LICENSE.txt). Runtime package notices are included under VOVR/runtime/Lib/site-packages. See also [FFmpeg](https://ffmpeg.org/) and [PyAV](https://pyav.org/). Retain the included notices. This package is prepared for local use. Check each component's terms before further distribution.
