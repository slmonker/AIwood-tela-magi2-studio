# AIwood · Tela MAGI-2 Studio

**简体中文** · [English](README.en.md)　｜　[使用说明](使用说明.md) · [首次测试](先读我-测试步骤.txt) · [模型选择](使用说明.md#主模型格式与社区版本) · [许可](LICENSE)

在 Windows 上用 NVIDIA 显卡本地生成 MAGI-2 视频。工作台提供中英文界面，支持文生视频、图生视频、音视频参考、长视频分窗、双盘读取和精修。

**R7 · Tela v0.6.5**　[更新说明](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/tag/v2027.01.03-r7) · [R6 → R7 更新包](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.03-r7/AIwood-tela-magi2-studio-R6-to-R7-update.zip) · [中文教程](https://slmonker.github.io/AIwood-tela-magi2-studio/references/?lang=zh) · [English video](https://slmonker.github.io/AIwood-tela-magi2-studio/references/?lang=en)

**[下载 Windows x64 普通版 · R7 · 142.9 MiB](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.03-r7/AIwood-tela-magi2-studio-Windows-x64-20270103-r7.zip)**　·　[SHA-256](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.03-r7/AIwood-tela-magi2-studio-Windows-x64-20270103-r7.zip.sha256)　·　[观看六条样片](https://slmonker.github.io/AIwood-tela-magi2-studio/)

**[RTX 20 系实验版 · SM75 R6 · 19.7 MiB](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.02-r6/AIwood-MAGI2-RTX20-SM75-Windows-x64-20270102-r6.zip)**　[SHA-256](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.02-r6/AIwood-MAGI2-RTX20-SM75-Windows-x64-20270102-r6.zip.sha256) · 请单独解压，使用端口 3075，仅支持 W4A8 和 INT8。尚未在 20 系真卡上验证完整出片。RTX 30 / 40 / 50 系请下载普通版。

**模型下载**　[MAGI-2 W4A8 · 魔搭](https://modelscope.cn/models/Alissonerdx/MAGI-2-ComfyUI)　·　[VOVR · 魔搭](https://modelscope.cn/models/slmonker/VOVR-ComfyUI)　·　[VOVR · 夸克备用](https://pan.quark.cn/s/5e3cc6d18182)　·　[放置位置与使用方法](#magi-2-w4a8)

请另备 **MAGI-2 权重和运行环境**。普通版包含编译好的引擎，不含 VOVR 运行库和权重。解压后运行 `启动工作台.cmd`。GitHub 的 **Source code** 仅供查看源码、工具和补丁。

感谢 [Sfumato AI 的 Tela 团队](https://github.com/sfumato-ai/tela) 提供原生推理引擎与 MAGI-2 支持。本项目是独立社区版本，保留 Tela 的 **[Business Source License 1.1](LICENSE)** 和[第三方声明](licenses/THIRD_PARTY_NOTICES.txt)。

## R7 更新了什么

**R6 普通版和 VOVR 版升级**　先备份，等工作台空闲后点击「一键更新」。也可退出工作台，解压 [R6 → R7 更新包](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.03-r7/AIwood-tela-magi2-studio-R6-to-R7-update.zip)，把与 `launch.mjs` 同层的文件合入原目录。保留模型、配置和作品。RTX 20 系请继续使用专用版。

- **显存预留**　在「采样与内存设置」里保持「显存预算」为「自动」。预留量可随任务自动调整，也能选保守 3 GiB、均衡 2 GiB、激进 1.5 GiB，或自定义 1280–4096 MiB。固定档已包含预览，显存不足时建议切回自动。
- **单窗放不下时怎么调**　Tela v0.6.5 会在采样前估算计算工作区。预算不足时，日志会显示可用显存。如果能用更小的窗口生成，还会给出建议帧数。可开启「自动分窗」，或按建议手动设置。
- **参考图缩放与视觉 Token 预测**　教程中，两张 3840 × 2160 参考图的预测值为 16,403，超过 16,384 的上限。选择 1080P 后降至 4,163。2048、1080P、1024 三档分别最多选 4、8、16 张，工作台只缩小临时副本。
- **多段参考音频**　在「参考生成」里先加图片或视频，开启「生成音频」，再选最多 10 段音频。每段 2–30 秒、最大 50 MiB，合计不超过 60 秒。点击音频编号，把角色和声音的对应关系写进提示词。兼容引擎仍限 1 段。

[查看 R7 更新长图](docs/AIwood-MAGI2-R7.png)

### 均衡档实测

RTX 5090 D · MAGI-2 W4A8 · UniPC2 LogSNR 8 步 · 无加速 LoRA · 1280 × 720 · 25 fps

在均衡档完成一条 10 秒有声视频，共 250 帧，音视频均已完整解码。采样时每 2.5 秒记录一次，显卡空闲量在 1,661 至 2,489 MiB 之间。2 GiB 是目标预留，实际数值会随计算波动。单次结果仅覆盖这台机器和本次参数。

### 参考图与声音怎么用

点击封面播放。两部教程均有配音，字幕已嵌入画面。

<table>
<tr>
<td width="50%"><a href="https://slmonker.github.io/AIwood-tela-magi2-studio/references/?lang=zh"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/references/cover-zh.jpg" width="100%" alt="中文参考素材教程"></a><br><a href="https://slmonker.github.io/AIwood-tela-magi2-studio/references/?lang=zh"><b>▶ 中文讲解 · 30 秒</b></a> · <a href="https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.03-r7/TELA-MAGI2-References-ZH.mp4">MP4</a></td>
<td width="50%"><a href="https://slmonker.github.io/AIwood-tela-magi2-studio/references/?lang=en"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/references/cover-en.jpg" width="100%" alt="Image and voice reference tutorial"></a><br><a href="https://slmonker.github.io/AIwood-tela-magi2-studio/references/?lang=en"><b>▶ English · 30 s</b></a> · <a href="https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.03-r7/TELA-MAGI2-References-EN.mp4">MP4</a></td>
</tr>
</table>

## AI 生成演示

点击封面即可在线播放。人物与场景均为 AI 合成，六条样片只在 GitHub 展示，未打入 Windows 整合包。

### 武馆对练 · 720p 双窗与单窗

**[▶ 并排同步播放两条原片](https://slmonker.github.io/AIwood-tela-magi2-studio/?compare=720p)**　·　对照 7 秒附近的腾空侧踢，留意两个人在画面里的位置和镜头角度。

RTX 5090 D · W4A8 文生视频 · 1280 × 720 · 25 fps · 10 秒 · Euler 16 步 · Spark 25%

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/?film=dojo-two-windows"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/media/dojo-two-windows.jpg" alt="武馆对练 · 双窗 · 腾空侧踢" width="480"></a><br>
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/?film=dojo-two-windows"><strong>▶ 武馆对练 · 双窗</strong></a><br>
      <strong>生成用时 33 分 47 秒</strong><br>
      自动分成两窗，每窗 145 帧，重叠设置 40 帧。6 段动作描述按时间分配到两窗，16 步都在重叠区域联合采样。
    </td>
    <td width="50%" valign="top">
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/?film=dojo-single-window"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/media/dojo-single-window.jpg" alt="武馆对练 · 单窗 · 腾空侧踢" width="480"></a><br>
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/?film=dojo-single-window"><strong>▶ 武馆对练 · 单窗</strong></a><br>
      <strong>生成用时 36 分 56 秒</strong><br>
      开启临时显存复用，整段使用同一条提示词，在一个窗口内完成全部 16 步。无需拼接，输出 250 帧。
    </td>
  </tr>
</table>

两条都用同一份原始提示词，种子为 42。 双盘读取，专家分块 8192 行，内存预算 96 GiB，显存自动分配。开启音频和动态预览，关闭采样步缓存，未使用 LoRA、补帧、精修或超清放大。

> 双窗用分窗优化测试版，耗时取自工作台。单窗用显存优化测试版，耗时按引擎进程计。两次使用的引擎版本和计时范围不同，耗时仅供参考。

### 更多样片

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/?film=flight-deck"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/media/flight-deck.jpg" alt="从甲板上的倒影，到战机穿过云层。" width="480"></a><br>
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/?film=flight-deck"><strong>▶ 云海起飞</strong></a><br>
      长视频 · 40 秒 · 640 × 352
    </td>
    <td width="50%" valign="top">
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/?film=lunch-break"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/media/lunch-break.jpg" alt="工地边的两份盒饭，镜头从双人同框转到面部特写。" width="480"></a><br>
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/?film=lunch-break"><strong>▶ 农民工夫妻 · 午饭时间</strong></a><br>
      参考生视频 · 10 秒 · 1280 × 720
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/?film=deck-launch"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/media/deck-launch.jpg" alt="从战机侧面切到甲板尽头，捕捉离舰瞬间。" width="480"></a><br>
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/?film=deck-launch"><strong>▶ 离舰瞬间</strong></a><br>
      文生视频 · 10 秒 · 896 × 512
    </td>
    <td width="50%" valign="top">
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/?film=close-combat"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/media/close-combat.jpg" alt="阳光透过木窗，两名女子近身交手。画面经 VOVR 2× 放大。" width="480"></a><br>
      <a href="https://slmonker.github.io/AIwood-tela-magi2-studio/?film=close-combat"><strong>▶ 近身交锋</strong></a><br>
      文生视频 · VOVR 2× · 10 秒 · 1792 × 1024
    </td>
  </tr>
</table>

## R6 一键更新和采样器

- **从 R5 升级**　等任务结束后退出工作台，备份原目录。解压 [R5 → R6 更新包](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.02-r6/AIwood-tela-magi2-studio-R5-to-R6-update.zip)，把与 launch.mjs 同层的内容合并到 R5 普通版或 VOVR 版目录，保留原 config.json。RTX 20 系请单独使用 SM75 专用包。
- **从 R6 开始**　工作台空闲时，点击右上角「一键更新」。程序会从 GitHub 下载匹配的新版，校验 SHA-256，备份并替换有变化的程序文件，然后重启。更新期间请保持服务窗口打开。个人配置、模型、VOVR、缓存和作品会保留。
- **UniPC2 LogSNR**　在采样器中选择新选项，可点「设为 8 步」。建议先用单窗短片，关闭加速 LoRA 和采样步缓存。原有 Euler 和 UniPC 仍可选。

## R5 长视频提示词自动分块

**写一份完整脚本，工作台按实际窗数分配动作和对白。** 选择「文生视频」→「Euler」→「自动分窗」→「逐步联合采样」，直接生成即可。无需点击「一键分段」，输入框里的原文不会改变。

引擎在采样前根据显存和任务参数确定各窗的起止时间。整段能在一窗内完成时，沿用完整提示词。分成多窗时，每窗收到一块提示词。

- **写了时间轴**　从 0 秒连续写到片尾，每段另起一行。跨窗的动作和台词只交给覆盖时间最长的一窗。覆盖时长相同时，优先选中心更接近该段的窗口。相邻窗收到衔接提示，避免再次下发同一句对白。
- **没写时间轴**　工作台按顺序将段落和完整句子分给各窗，保留引号内的对白。动作少于窗数时，其余窗口延续已有动作。单句场景描述可以全窗共用。
- **想自己分段**　手写 ` || `、结构化 JSON 或手动分窗仍沿用原规则。时间轴有空缺或与片长不符时，工作台可能改为全窗共用原文，请查看「运行日志」。

下面是一份 10 秒脚本。人物和场景写在时间轴之前，各窗共享这些设定。

```text
清晨的渡口，同一位穿蓝色外套的女孩，镜头沿岸边跟拍。
0—3秒：女孩走到木栈桥尽头。
3—6秒：她停下，朝河对岸喊：“船来了吗？”
6—10秒：她侧耳倾听。雾里传来一声汽笛。
```

**如何核对分配结果**　展开「运行日志」查看每窗的时间范围和段号。下表来自两次 25 秒任务的分配记录。两窗共享 10.72–14.28 秒的画面，同一段动作只分配一次。

| 实际采样窗口 | 画面时间 | 9 段脚本 | 7 段脚本 |
| --- | --- | --- | --- |
| 第 1 窗 | 0–14.28 秒 | 第 1–4 段 | 第 1–3 段 |
| 第 2 窗 | 10.72–25 秒 | 第 5–9 段 | 第 4–7 段 |

窗数随任务和显存变化。自动分块能减少重复指令，模型仍可能重复动作或对白。已有样片用于展示各自标注的版本和参数。

## 磁盘预读缓冲区

在「采样与内存设置」中使用「自动」，或选择 2、4、6、8 个作为上限。主引擎根据可用系统内存、锁页额度和权重分块大小分配缓冲区，内存紧张时可下调。预读与常驻权重共享内存预算。实际数量和锁页内存用量可在「运行日志」核对，提高上限不一定更快。

## 单窗显存与分窗衔接

主推理引擎升级到 [Tela v0.6.5](https://github.com/sfumato-ai/tela/releases/tag/v0.6.5)。兼容引擎沿用上一版，工作台按模型自动选择。

- **单窗显存**　不同计算阶段可以共用一部分临时显存。桌面和预览的预留策略保持不变。显存仍不足时，可先关动态预览，再尝试自动分窗。
- **分窗衔接**　文生视频使用 Euler，选择自动或手动分窗。默认「逐步联合采样」会在每个采样步共同更新重叠区域，减少接缝处的跳变。也可选「先固定再联合」「固定前窗」或「沿用原版逻辑」。自动分窗遇到很短的尾窗时会尝试均衡窗长。

## 专家分块

在 **采样与内存设置 → 专家分块** 中，默认的「自动」沿用原有策略。手动值限制每批专家计算处理的最大行数。先试 2048 行，显存有余量再逐档提高。分块越大，工作区通常需要越多显存，实际速度取决于任务和硬件。

| 每批行数上限 | 相对 1024 行预计多用的工作区显存 |
| ---: | ---: |
| 1024 | 基准 |
| 2048 | 58–90 MiB |
| 4096 | 174–270 MiB |
| 8192 | 407–631 MiB |

运行日志会显示请求值和实际值。显存余量不足或任务行数较少时，实际值可能更低。表中只估算专家工作区，整机显存峰值还受权重缓存、分辨率和帧数影响。FITQ 独立流程不提供这项设置。

## 首尾帧与多图参考

- **图生视频** 左侧选择首帧，右侧可选尾帧。也可以同时拖入两张图片，点击中间的交换按钮调整顺序。首尾图会送入模型引导起止画面，解码结果可能与输入图片略有差异。
- **参考生成**　W4A8、INT8 等支持新版引擎的模型最多可选 50 张图片和 1 段视频。自动缩放开启后，图片张数按所选档位计算。建议先看视觉 Token 预测，再点音频标签写入提示词，例如「小林的声音参考 @音频1，小凯的声音参考 @音频2」。
- QTIP、E8P 旧格式仅支持单首帧，最多 4 张参考图片。FITQ 1.35 仅支持文生视频。切换模型后以界面计数为准。

## 第一次出片

<details>
<summary>验证 ZIP 的 SHA-256（可选）</summary>

在下载目录打开 PowerShell，运行以下命令。结果应与下方数值一致，大小写不限。

```powershell
(Get-FileHash -Algorithm SHA256 .\AIwood-tela-magi2-studio-Windows-x64-20270103-r7.zip).Hash
```

`37758c5b05e1ba157b78a8d719ed83c2e538ab984cad16213598058d41928bac`

</details>

**运行环境**　Windows x64、GeForce RTX 30 / 40 / 50 系列、匹配的 NVIDIA 驱动、CUDA 12 运行库、Node.js 18+、64 位 Python 3.11+、FFmpeg 和 FFprobe。请自备兼容模型权重。Refiner、FITQ 和 RTX 补帧另有依赖，详见[使用说明](使用说明.md)。

1. 将 Windows 整合包完整解压到可写的新目录。双击 **`启动工作台.cmd`**。浏览器会打开 [本机工作台](http://127.0.0.1:3098/)。如果 3098 端口被旧版占用，请先正常退出旧版。
2. 打开 **模型目录**，选择 MAGI-2 主模型、Qwen3.5 27B 文本编码器、分词器和 Turbo VAE，再点 **保存到本机**。开启声音时还需要 EAR VAE 和音频统计文件。
3. 首次建议选择文生视频、352p、1 秒、12.5 fps，内存与显存保持自动。点击 **模型预检**，通过后再实际生成一条短片。预检只检查文件结构和运行参数。
4. 用页面顶部的 **语言 / Language** 切换界面。浏览器会在同一地址保留最近一次草稿。共享电脑上请在离开前清空草稿。

## 两块硬盘如何一起读

[**▶ 观看双盘并行读取教程**](https://slmonker.github.io/AIwood-tela-magi2-studio/dual-drive/) · 30 秒英文解说，英文字幕已嵌入画面 · [下载 MP4](https://github.com/slmonker/AIwood-tela-magi2-studio/releases/download/v2027.01.02-r6/MAGI-2-Dual-Drive-Reading-EN.mp4)

<a href="https://slmonker.github.io/AIwood-tela-magi2-studio/dual-drive/"><img src="https://raw.githubusercontent.com/slmonker/AIwood-tela-magi2-studio/gh-pages/dual-drive/cover.jpg" width="760" alt="点击播放英文教程，演示如何选择两块不同的物理硬盘"></a>

选好主模型后，点击 **管理缓存 → 双盘加速**。目标盘请选择另一块物理硬盘。空间足够时可选 **1/2**，写入后至少保留 **26 GiB**。点击 **开始建立缓存**，等待校验完成，再核对 **双盘并行读取** 的勾选状态和两个盘符。片中的传输进度为加速示意。

两块**独立物理硬盘**可以同时提供不同批次的数据，减少 GPU 等待下一批权重的时间。同一硬盘划出的两个盘符共用读写带宽。如果主要耗时已经在 GPU 计算上，双盘带来的提升会变小。

| 输出时长 | 单盘耗时 | 双盘耗时 | 节省时间 |
| --- | ---: | ---: | ---: |
| 5 秒 | 13 分 19.89 秒 | 11 分 05.46 秒 | 16.8% |
| 10 秒 | 17 分 27.83 秒 | 15 分 11.04 秒 | 13.1% |

同一台 RTX 5090 D，W4A8，480p，12.5 fps，16 步。从提交到生成完成计时。以上是两组本机实测，其他硬件、缓存状态和视频长度的结果会不同。

## 长视频与预览

- **手动指定分段**　仅在希望自行指定每窗内容时，点击「一键分段」可按换行或句子边界插入 ` || `。例如 `清晨，镜头沿山路前行 || 转过山口，湖面进入画面`。只有实际分成多窗时才会按窗口使用，分隔符不指定秒数。
- **动态预览**　生成前开启。多窗采样时可切换「当前窗口」与「拼接预览」。本版校正了 48 通道粗略预览的颜色，早期画面仍会模糊，以最终解码为准。
- **长片保存**　分窗模式最长可设置 120 秒。当前分窗任务没有采样断点，建议先用短片确认声音与保存路径。本版修复了 EAR 共享权重触发的音频读取错误。
- **画幅与后期**　提供 16:9、9:16、1:1、4:3、3:4、21:9。原片精修需要在生成前开启 Refiner。RTX 2× 补帧适用于受支持的 RTX 40 / 50 系列配置。

## 模型选择

| MAGI-2 权重格式 | 双盘 | 功能范围 |
| --- | :---: | --- |
| W4A8、INT8、INT4C ConvRot、W3A8、标准 NVFP4、FP8 E4M3 | ✓ | 可分窗。单窗可选 Taylor 缓存或断点续跑 |
| EXL3 2 / 3 / 4 位及混合、BF16 / FP16 / FP32、兼容的单文件 MAGI-2 v3 GGUF | ✓ | 可分窗。EXL3 和 GGUF 只做过结构测试，请先试短片 |
| QTIP 2 位、QTIP 1.5 / 2 位混合、E8P 2 位 | ✓ | 单窗，支持图生、参考与精修 |
| FITQ 1.35 bpw | ✓ | 实验性文生视频，需 CUDA 版 PyTorch |

工作台按模型展示可用功能。Taylor 和断点续跑不能同时启用。请勿把浏览器草稿当作推理断点。

## MAGI-2 W4A8

在 [Alissonerdx 的魔搭模型库](https://modelscope.cn/models/Alissonerdx/MAGI-2-ComfyUI) 下载整个 `w4a8_sharded` 文件夹。将 41 个权重分片与 `model.safetensors.index.json` 放在同一目录，例如 `D:\AI\models\w4a8_sharded\`。在工作台的 **模型目录** 中选择该目录，保存后选 **W4A8**，点击 **模型预检**。已有同一套分片时直接选择原目录即可。

## VOVR

**[魔搭下载 VOVR 权重](https://modelscope.cn/models/slmonker/VOVR-ComfyUI)**　·　[夸克网盘备用](https://pan.quark.cn/s/5e3cc6d18182)　·　[SHA-256 校验清单](https://modelscope.cn/models/slmonker/VOVR-ComfyUI/resolve/master/SHA256SUMS.txt)

- **VOVR 离线版 R6** 已带齐 5 个权重和超清运行环境。只有文件缺失或损坏时才需要补下载。
- **本页的 R7 普通版** 没有内置超清模型和运行库。只复制权重无法启用「一键超清」。使用普通版时，也可以把成片交给 [ComfyUI-VOVR](https://github.com/slmonker/ComfyUI-VOVR) 处理，按该项目的目录说明安装。

**工作台放置位置**　找到 `启动工作台.cmd` 所在的文件夹，将下载的 `.safetensors` 文件直接放入它下面的 `VOVR\models\`。魔搭和网盘按 ComfyUI 分类存放文件，复制到工作台时只取文件本身，跳过 `diffusion_models`、`vae`、`clip_vision` 等子目录。盘符可以自选，文件名保持不变。

| 逐个下载 | 用途 | 大小 |
| --- | --- | ---: |
| [`vovr_dit_g02_2k_ema.safetensors`](https://modelscope.cn/models/slmonker/VOVR-ComfyUI/resolve/master/diffusion_models/VOVR/vovr_dit_g02_2k_ema.safetensors) | VOVR-Fast 主模型 | 5.82 GB |
| [`tae_bi_ema.safetensors`](https://modelscope.cn/models/slmonker/VOVR-ComfyUI/resolve/master/vae/VOVR/tae_bi_ema.safetensors) | 图像编码器 | 83 MB |
| [`dinov2_vitb14.safetensors`](https://modelscope.cn/models/slmonker/VOVR-ComfyUI/resolve/master/clip_vision/VOVR/dinov2_vitb14.safetensors) | 视觉特征提取 | 346 MB |
| [`lrdec_4k_ema.safetensors`](https://modelscope.cn/models/slmonker/VOVR-ComfyUI/resolve/master/vae/VOVR/lrdec_4k_ema.safetensors) | 2× 超清解码器 | 110 MB |
| [`fcvae_ema.safetensors`](https://modelscope.cn/models/slmonker/VOVR-ComfyUI/resolve/master/vae/VOVR/fcvae_ema.safetensors) | 备用解码器，2× 模式可省略 | 507 MB |

```text
AIwood-MAGI2-VOVR/
├── 启动工作台.cmd
└── VOVR/
    └── models/
        ├── vovr_dit_g02_2k_ema.safetensors
        ├── tae_bi_ema.safetensors
        ├── dinov2_vitb14.safetensors
        ├── lrdec_4k_ema.safetensors
        └── fcvae_ema.safetensors
```

**使用 2× 超清**　重启工作台，从「本地作品」选择一条成片，在播放器下方点击 **VOVR Studio 2× → 一键超清**。工作台会先确认生成、精修和补帧进程已退出，再检查可用显存。超清版宽高各翻倍，保留原声和帧率，以 `_vovr2x.mp4` 结尾，和原片保存在同一目录。

感谢 [PolyU-VCLab 的 VOVR 团队](https://github.com/PolyU-VCLab/VOVR) 和 [Meta DINOv2 团队](https://github.com/facebookresearch/dinov2)。

<details>
<summary>从源码重建专家分块功能</summary>

重建主引擎请按[构建说明](使用说明.md#r7-原生引擎构建--native-build)对 Tela v0.6.5 仅应用[合并补丁](tools/tela-studio-v065-combined.patch)。[构建清单](tools/065-build.json)列出引擎和源码校验值。普通版已带两个编译好的引擎。

</details>

## 致谢与分发

- 感谢 [sfumato-ai/tela](https://github.com/sfumato-ai/tela) 的维护者和贡献者。AIwood 版增加了双盘缓存管理、显存调度、双语创作页、分窗进度和预览等功能，原项目及各自作者保留相应权利。
- 感谢 [ComfyUI](https://github.com/Comfy-Org/ComfyUI) 提供的 Wan2.2 预览色彩参数。精修组件的来源见 [Refiner 说明](licenses/Refiner.md)。
- 请保留 [Tela 许可](licenses/LICENSE)、[第三方声明](licenses/THIRD_PARTY_NOTICES.txt)、[MAGI 模型许可](licenses/MAGI-LICENSE.txt) 和 [署名文件](licenses/NOTICE)。Windows 整合包不含模型权重、个人设置、用户提示词、上传素材或生成视频。
