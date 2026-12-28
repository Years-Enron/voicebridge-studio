<p align="center">
  <img src="assets/brand/voicebridge-banner.svg" alt="VoiceBridge Studio Banner" width="100%" />
</p>

<p align="center">
  <b>简体中文</b> · <a href="README.en.md">English</a> · <a href="README.ru.md">Русский</a> · <a href="https://years-enron.github.io/voicebridge-studio/zh/">官方主页 Website</a>
</p>

<p align="center">
  <b>100% 本地离线运行的跨平台实时 AI 变声与专属自然音色工作台（软件内置中 / 英 / 俄三语实时切换）</b><br/>
  Tauri v2 原生桌面壳 · 独立 C++20 <code>avb_host</code> 实时音频侧车 · 全厂商 GPU 加速 · SOTA RVC v2 + Voice DNA 自适应引擎
</p>

---

## 实测界面预览（真实应用渲染与实测数据）

> 以下均为 VoiceBridge Studio 真实桌面端渲染截屏（HiDPI 2×，软件内置左侧 `中文 | EN | RU` 按钮一键切换三语界面）。

### 声色工作台 · 12 款多风格角色与 48 kHz 一键实听（支持中 / 英 / 俄三语）

![VoiceBridge Studio — 中文声色工作台实测](docs/screenshots/studio_zh.png)

| English UI (`EN`) | Русский интерфейс (`RU`) |
| :---: | :---: |
| ![English UI](docs/screenshots/studio_en.png) | ![Russian UI](docs/screenshots/studio_ru.png) |

### 专属自然音色（Voice DNA）· 硬件体检与 ONNX 实时压测（RTF 0.74 PASS）· AI 自适应训练工坊

| Voice DNA 声纹建模与 7 款自然音色 | 声卡路由、硬件体检与 SOTA ONNX 实时压测 |
| :---: | :---: |
| ![Voice DNA 实测](docs/screenshots/voice_dna.png) | ![路由与 ONNX 实时压测实测](docs/screenshots/routing_benchmark.png) |

![AI 目标音色自适应工坊实测](docs/screenshots/train_lab.png)

---

## 核心特性

1. **进程隔离的硬实时架构（借鉴 NVIDIA Broadcast / Maxine Audio SDK）**
   - WebView UI ↔ Rust 编排层 ↔ 独立 C++20 `avb_host --ipc` 侧车，**零本地 HTTP 端口、零运行期 Python 依赖**。
   - 锁定 48 kHz / 10 ms 帧与无锁 SPSC 环形缓冲、80 Hz Butterworth 高通防喷麦、**内置 48 kHz 实时频谱降噪（无需 NVIDIA Broadcast）**、滞回 VAD 门控与 SOLA 相位拼接。
   - **内置中 / 英 / 俄三语界面**：左侧边栏 `中文 | EN | RU` 实时切换并持久化保存，通过 Chrome CDP 三语排版零溢出门禁（`I18N-01`）。
2. **全厂商常见 GPU 硬件加速（NVIDIA + AMD + Intel + Qualcomm + Apple Silicon 开箱即用）**
   - **Windows 通用 GPU（免装 CUDA/ROCm）**：安装包内置官方 `ONNX Runtime DirectML 1.20.1` + `DirectML.dll 1.15.2`，通过 DXGI 自动跳过软件渲染器并在双显卡笔记本上自动优选独显，开箱加速全部 **NVIDIA（GTX 16xx / RTX 20/30/40/50）**、**AMD Radeon（RX 5000/6000/7000/9000 与 Ryzen 核显）**、**Intel（Arc A/B 独显、Core Ultra Arc 核显、Iris Xe / UHD）** 与 **Qualcomm Adreno（Windows ARM64）**；
   - **NVIDIA 极速模式**：支持自动识别 RTX 20/30/40/50（`sm_75` / `sm_86` / `sm_89` / `sm_120`）编译原生 TensorRT FP16 引擎；
   - **Linux 显卡加速**：通过官方 `OrtApi` 自动探测 `CUDA`（NVIDIA）、`ROCm` / `MIGraphX`（AMD Radeon）与 `OpenVINO GPU_FP32`（Intel Arc / Core Ultra / Iris Xe）；
   - **Apple Silicon (M1/M2/M3/M4)**：SOTA FP32 精确并行调度（实测 M2 Max `RTF 0.74 PASS`）+ CoreML + `AnimeDSP`（~0.9 ms 零权重兜底）。

| 硬件平台 | 实时推理引擎（`avb_host`） | 离线微调训练（Python） | 依赖要求 |
| :--- | :--- | :--- | :--- |
| **Windows · NVIDIA (GTX 16xx / RTX 20/30/40/50)** | **ONNX DirectML**（默认自动选独显） / **CUDA** / **TensorRT FP16** | PyTorch `cu124` (RTX 20–40) / `cu128` (RTX 50) | DirectML 免配置；TRT 可选 |
| **Windows · AMD Radeon (RX 5000/6000/7000/9000 & Ryzen iGPU)** | **ONNX DirectML**（默认内置） / `AnimeDSP` | `torch-directml`（`--device dml`） | **免装 ROCm/CUDA**，安装即用 |
| **Windows · Intel (Arc A/B / Core Ultra / Iris Xe / UHD)** | **ONNX DirectML**（默认） / **OpenVINO GPU** / `AnimeDSP` | PyTorch **Intel XPU**（`--device xpu`） / `torch-directml` | DirectML 免配置，安装即用 |
| **Windows · Qualcomm Adreno (Snapdragon X)** | **ONNX DirectML**（D3D12） / `AnimeDSP` | DirectML / CPU | 免装 SDK，安装即用 |
| **Linux · NVIDIA RTX** | **ONNX CUDA** / **TensorRT FP16** | PyTorch CUDA（`--device cuda`） | NVIDIA Driver + CUDA |
| **Linux · AMD Radeon (RX 6000/7000/9000)** | **ONNX ROCm / MIGraphX** / `AnimeDSP` | PyTorch ROCm（`--device rocm`） | AMD ROCm 6.x |
| **Linux · Intel Arc / Core Ultra / Iris Xe** | **ONNX OpenVINO (`GPU_FP32`)** / `AnimeDSP` | PyTorch **Intel XPU**（`--device xpu`） | Intel GPU 驱动 + OpenVINO / XPU |
| **macOS · Apple Silicon (M1/M2/M3/M4)** | **ONNX FP32 并行** / CoreML / `AnimeDSP` | PyTorch **MPS**（`--device mps`） | 开箱即用 |

3. **Voice DNA 专属自然音色 + 0s / 10s / 1min / 10min 四档自适应路由**
   - 15 秒 / 45 秒语音学提词器 + RMVPE / 16 阶 LPC 声道长度体检 + 保范数 256 维 VCTK 声纹融合；
   - 自动体检任意目标音频并路由零样本 / 冻结 `enc_p` Few-Shot / 全量对抗微调，支持双端平行 DTW 768×768 特征去泄漏矩阵（0 ms 运行期开销代数融合）。
4. **首启硬件自检向导 + 28 项量化发布门禁**
   - 自动检测麦克风权限、虚拟麦克风（BlackHole 2ch / VB-Cable / PipeWire，支持一键安装）、GPU 厂商与底座模型；即使无麦克风权限也不阻塞内置男女声 48 kHz 离线实听。

---

## 项目目录导览

```text
├── assets/
│   ├── brand/                 # 品牌 Logo (微笑+声波 SVG / 1024px 主图标 / Banner)
│   └── presets/               # 内置 48 kHz 男女声基准试听样本
├── configs/                   # schema_version: 2 双端配置 (macOS / Windows DirectML+TRT)
├── cpp/
│   ├── include/avb/           # C++20 实时引擎头文件与跨平台音频桥接接口
│   ├── src/                   # CoreAudio / WASAPI / Linux 预留 / DSP / ONNX(DXGI+EP) / TensorRT
│   └── tests/test_avb_core.cpp# 跨平台 CTest 单元测试（6 项核心不变量）
├── src-tauri/src/             # 模块化 Rust 编排层（state / paths / wav_utils / commands/*）
├── ui/                        # 零打包器原生 ES Modules（index.html + styles/* + js/* 含三语 i18n）
├── python/sota/               # 离线 Voice DNA、目标质检路由、DTW 对齐与 RVC v2 微调导出
├── docs/                      # 三视角设计标准、v2.0 架构设计套件、实测截图与免费签名指南
├── tests/                     # 28 项全量自动化发布门禁 (run_release_gate.sh + Chrome CDP)
└── .github/workflows/         # 三端 CI (ci.yml) 与免费签名/溯源发版流水线 (release.yml)
```

---

## 快速构建与运行

### macOS（Apple Silicon `.app` + `.dmg`）
```bash
./scripts/build_app_mac.sh
```
产出已签名产物：
- `src-tauri/target/release/bundle/macos/VoiceBridgeStudio.app`
- `src-tauri/target/release/bundle/dmg/VoiceBridgeStudio_<version>_aarch64.dmg`

### Windows 11 · 全系 GPU（`.exe` NSIS + `.msi`）
```powershell
# 自动拉取官方 ONNX Runtime DirectML (win-x64) + DirectML.dll、探测可选 TensorRT、编译 avb_host.exe 并打出安装包
powershell -ExecutionPolicy Bypass -File scripts\build_app_windows.ps1
# 如需同步配置 Python 训练环境，附加 -WithPython（自动识别 NVIDIA / AMD / Intel GPU，也可用 -GpuVendor 手动指定）
```
默认已内置 48 kHz 实时降噪（AMD / Intel / NVIDIA 全系免装 NVIDIA Broadcast）；在软件内点「一键安装虚拟麦」安装免费微软签名 VB-Cable 后，在游戏 / 微信 / Discord / OBS 中选 VB-Cable 为麦克风即可。

### Linux（`.AppImage` / `.deb`，PipeWire 实时捕获预留）
```bash
./scripts/build_app_linux.sh
```

---

## 免费代码签名与安装包验真

GitHub Releases 通过 [.github/workflows/release.yml](.github/workflows/release.yml) 提供免费校验和、签名与构建溯源支持（详见 [docs/FREE_SIGNING_AND_RELEASE.md](docs/FREE_SIGNING_AND_RELEASE.md)）：
- **SHA-256 完整性校验**：`shasum -a 256 -c SHA256SUMS.txt`
- **GitHub SLSA Build Provenance** + **Sigstore Cosign 无密钥签名**（全自动云端 Release 工作流生成）
- **macOS 免费 Ad-hoc 深度签名**：首次从浏览器下载安装后执行 `xattr -cr /Applications/VoiceBridgeStudio.app`
- **Windows 免费开源 Authenticode**：已内置 SignPath Foundation 免费开源签名对接钩子（配置 Secret 后自动生效）

---

## 离线 SOTA 训练与导出命令行

应用内「专属自然音色」与「AI 角色训练工坊」均已可视化接入以下全流程，也可直接运行 CLI：

```bash
# 0. 拉取官方 SOTA 基础底座（ContentVec-768 / RMVPE / 48 kHz 预训练底模 f0G48k.pth）
.venv/bin/python python/sota/download_sota_bases.py --out-dir models/sota_bases

# 1. 目标音频自动质检、净化切片与四档路由（10s / 1min / 10min）
.venv/bin/python python/sota/target_curator.py --input raw_target_audio --out-dir data/curated_target

# 2. 双端声学与特征对齐（平行朗读 15 秒核心稿可加 --parallel 启用 DTW 768x768 岭回归）
.venv/bin/python python/sota/source_target_aligner.py \
  --source-wav user_15s_core.wav --target-wav data/curated_target/golden_ref_48k.wav \
  --out-dir data/alignment --parallel

# 3. 自适应微调并 0 ms 代数融合导出 ONNX（--device 支持 auto/cuda/rocm/xpu/dml/mps/cpu）
.venv/bin/python python/sota/train_rvc_v2_adaptive.py \
  --curated-dir data/curated_target --regime auto --device auto \
  --out-pth runs/adaptive_rvc_v2.pth --export-onnx-dir models/sota_rvc_onnx \
  --alignment-pt data/alignment/alignment_adapter.pt --profile-json configs/voicebridge_mac.json

# 4. (NVIDIA RTX 20/30/40/50) 将 ONNX 编译为原生 SM TensorRT FP16 .engine
python python/03_export_trt_sm120.py \
  --content-onnx models/sota_rvc_onnx/content_encoder.onnx \
  --f0-onnx models/sota_rvc_onnx/rmvpe.onnx \
  --vocoder-onnx models/sota_rvc_onnx/vocoder_48k.onnx \
  --out-dir models/sota_rvc_sm120 --profile-json configs/voicebridge_windows.json
```

---

## 设计与质量标准文档
- 三视角项目设计标准：[docs/PROJECT_DESIGN_STANDARD.md](docs/PROJECT_DESIGN_STANDARD.md)
- VoiceBridge Studio v2.0 设计套件：[docs/design/01_PRD_PM.md](docs/design/01_PRD_PM.md) · [02_PRODUCT_ARCH_PA.md](docs/design/02_PRODUCT_ARCH_PA.md) · [03_TECH_ARCH_TA.md](docs/design/03_TECH_ARCH_TA.md) · [04_EXECUTION_PLAN_AND_GATE.md](docs/design/04_EXECUTION_PLAN_AND_GATE.md)
- 28 项量化发布门禁标准：[tests/RELEASE_QUALITY_STANDARD.md](tests/RELEASE_QUALITY_STANDARD.md)
- 开源协议：[MIT LICENSE](LICENSE)
