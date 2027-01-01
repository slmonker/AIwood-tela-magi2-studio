# Refiner 组件说明

本工作台是对 TELA Studio 的本地修改版。原生采样和基础视频解码由 TELA 执行。精修以独立进程运行，按需加载权重。此包不含模型、LoRA、Python 环境、私人路径设置或生成数据。

- 参考项目为 [MAGI-2-ComfyUI，提交 a07c9d0](https://github.com/alisson-anjos/MAGI-2-ComfyUI/tree/a07c9d0db7c4a08f0d245423f97fa6ea1ab889de)。MAGI 相关许可及声明见本目录的 MAGI-LICENSE.txt 和 NOTICE。Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
- tools/refine/refiner.py 来自 backend/refiner.py，删除了 ComfyUI 文件选择逻辑。refiner_quant.py 来自同一版本的 backend/refiner_quant.py。w4a8_ops.py 仅保留 backend/w4a8_ops.py 的分组旋转与 Hadamard 实现。
- tools/refine/turbo_vaed.py 基于 backend/native/turbo_vaed.py，保留模型层，移除对 diffusers 配置类的依赖。tools/refine/worker.py 负责按时间窗口、空间分块解码，并调用 FFmpeg 输出。Turbo VAE 配置来自配套 MAGI-2 Turbo VAE。对应的 Apache 2.0 文本见 Apache-2.0.txt。
- [Refiner 说明](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/magi2_refiner/README.md) 和 [一步 LoRA 作者页](https://huggingface.co/gc558/MAGI-2-preview-F1-Distill-RL-LoRAs) 列出了配套权重。一步 LoRA 没有单独声明许可。主模型和生成物的商业使用需另行取得授权。
- TELA 的许可和第三方声明见 LICENSE、THIRD_PARTY_NOTICES.txt。原生引擎新增的采样数据导出见 tools/tela-refiner.patch。多架构原生引擎差异见 tools/tela-rtx.patch。精修代码增加了自适应计算分块、分块解量化和显存不足时的重试。Studio 的 Refiner 设置、分步运行和缓存管理位于 ui 目录。

## 已核对的本机权重

| 文件 | SHA-256 |
| --- | --- |
| magi2_refiner_int8_convrot.safetensors | e215a61656fee506b52c2ab89ced424d2d208f49ffb8c102f04ae177f3c0aa8d |
| magi2_refiner_distill_1step_lora.safetensors | 4357ab97e3a4414114607572671a3df679619ba685ee05b9c33f06b32f768650 |

## 多量化版

- tools/tela-quant.patch 包含原生引擎的追加修改。对照各发布仓库的权重元数据和公开的 [QTIP 实现](https://github.com/alisson-anjos/LatentFlow/blob/main/backend/latentflow/models/common/qtip.py) 校验布局。低位解码和主机数值测试分别见补丁内的 magi_packed.h 和 tools/packed-host.cpp。各格式的模型仓库列于使用说明。
- tools/audio_ref.py 为 CPU 音频编码实现，参考 [EAR VAE](https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE) 及 MAGI-2 的音频编码结构。作者、修改说明见文件头，Apache 2.0 许可见 Apache-2.0.txt。包中不含任何权重和参考音频。
