<p align="center">
  <img src="assets/brand/voicebridge-banner.svg" alt="VoiceBridge Studio Banner" width="100%" />
</p>

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b> · <a href="README.ru.md">Русский</a> · <a href="https://years-enron.github.io/voicebridge-studio/">Official Website</a>
</p>

<p align="center">
  <b>100% Local Offline Cross-Platform Real-Time AI Voice Changer & Adaptive Voice DNA Studio</b><br/>
  Built-in Trilingual UI (ZH / EN / RU) · Tauri v2 Native App · Isolated C++20 <code>avb_host</code> Engine · Universal GPU Acceleration (NVIDIA / AMD / Intel / Qualcomm / Apple Silicon)
</p>

---

## Live Screenshots (Real Application Renders & Measured Telemetry)

> All screenshots below are captured directly from VoiceBridge Studio at 2× HiDPI. Use the sidebar `中文 | EN | RU` switcher at any time to toggle languages live.

### Voice Studio — 12 Multi-Style Voices & 48 kHz One-Click Audition (EN / ZH / RU)

![VoiceBridge Studio — English Voice Studio](docs/screenshots/studio_en.png)

| 简体中文 (`ZH`) | Русский (`RU`) |
| :---: | :---: |
| ![Chinese UI](docs/screenshots/studio_zh.png) | ![Russian UI](docs/screenshots/studio_ru.png) |

### Voice DNA Designer · Hardware Preflight & Real-Time ONNX Benchmark (`RTF 0.74 PASS`) · Adaptive AI Training Lab

| Adaptive Voice DNA & 7 Personalized Timbres | Audio Routing, Preflight & Real-Time ONNX Benchmark |
| :---: | :---: |
| ![Voice DNA](docs/screenshots/voice_dna.png) | ![Routing and Benchmark](docs/screenshots/routing_benchmark.png) |

![Adaptive AI Training Lab](docs/screenshots/train_lab.png)

---

## Key Features

1. **Process-Isolated Hard Real-Time Architecture (Inspired by NVIDIA Broadcast / Maxine Audio SDK)**
   - WebView UI ↔ Rust Orchestrator ↔ Standalone C++20 `avb_host --ipc` audio sidecar — **zero local HTTP ports, zero runtime Python dependency**.
   - Locked 48 kHz / 10 ms framing, lock-free SPSC ring buffer, 80 Hz Butterworth high-pass plosive filter, **built-in 48 kHz real-time spectral noise suppression (no NVIDIA Broadcast required)**, hysteresis VAD gate, and SOLA overlap-add phase stitching.
   - **Built-in Trilingual UI (`中文 | EN | RU`)**: instant live switching in the sidebar with `localStorage` persistence and automated Chrome CDP zero-overflow verification (`I18N-01`).
2. **Universal Multi-Vendor GPU Acceleration (NVIDIA + AMD + Intel + Qualcomm + Apple Silicon)**
   - **Windows Universal GPU (Zero CUDA/ROCm SDK Install)**: Installers bundle official `ONNX Runtime DirectML 1.20.1` + `DirectML.dll 1.15.2` with **DXGI hybrid-GPU selection** (skips software WARP renderers and automatically picks the highest-VRAM discrete GPU on dual-GPU laptops). Accelerates **NVIDIA (GTX 16xx / RTX 20/30/40/50)**, **AMD Radeon (RX 5000/6000/7000/9000 & Ryzen iGPUs)**, **Intel (Arc A/B, Core Ultra Arc iGPU, Iris Xe / UHD)**, and **Qualcomm Adreno (Windows ARM64)** out of the box.
   - **NVIDIA Ultra-Low-Latency TensorRT FP16**: Automatically detects RTX 20/30/40/50 (`sm_75` / `sm_86` / `sm_89` / `sm_120`) and compiles native `.engine` packages.
   - **Linux Multi-Vendor GPU**: Official `OrtApi` dynamic probing across `CUDA` (NVIDIA), `ROCm` / `MIGraphX` (AMD Radeon), and `OpenVINO GPU_FP32` (Intel Arc / Core Ultra / Iris Xe).
   - **Apple Silicon (M1/M2/M3/M4)**: Exact FP32 parallel scheduling for >45 MB SOTA RVC v2 graphs (verified `RTF 0.74 PASS` on M2 Max) + CoreML + `AnimeDSP` (~0.9 ms zero-weight fallback).

| Hardware Platform | Real-Time Inference (`avb_host`) | Offline Fine-Tuning (Python) | Requirements |
| :--- | :--- | :--- | :--- |
| **Windows · NVIDIA (GTX 16xx / RTX 20/30/40/50)** | **ONNX DirectML** (auto discrete GPU) / **CUDA** / **TensorRT FP16** | PyTorch `cu124` (RTX 20–40) / `cu128` (RTX 50) | DirectML zero-setup; TRT optional |
| **Windows · AMD Radeon (RX 5000–9000 & Ryzen iGPU)** | **ONNX DirectML** (built-in) / `AnimeDSP` | `torch-directml` (`--device dml`) | **Zero ROCm/CUDA required** |
| **Windows · Intel (Arc A/B / Core Ultra / Iris Xe / UHD)** | **ONNX DirectML** (built-in) / **OpenVINO GPU** / `AnimeDSP` | PyTorch **Intel XPU** (`--device xpu`) / `torch-directml` | DirectML zero-setup |
| **Windows · Qualcomm Adreno (Snapdragon X)** | **ONNX DirectML** (D3D12) / `AnimeDSP` | DirectML / CPU | Zero SDK required |
| **Linux · NVIDIA RTX** | **ONNX CUDA** / **TensorRT FP16** | PyTorch CUDA (`--device cuda`) | NVIDIA Driver + CUDA |
| **Linux · AMD Radeon (RX 6000/7000/9000)** | **ONNX ROCm / MIGraphX** / `AnimeDSP` | PyTorch ROCm (`--device rocm`) | AMD ROCm 6.x |
| **Linux · Intel Arc / Core Ultra / Iris Xe** | **ONNX OpenVINO (`GPU_FP32`)** / `AnimeDSP` | PyTorch **Intel XPU** (`--device xpu`) | Intel GPU driver + OpenVINO / XPU |
| **macOS · Apple Silicon (M1/M2/M3/M4)** | **ONNX FP32 Parallel** / CoreML / `AnimeDSP` | PyTorch **MPS** (`--device mps`) | Out of the box |

3. **Adaptive Voice DNA + 0s / 10s / 1min / 10min Four-Regime ML Router**
   - 15s / 45s phonetic calibration prompts + RMVPE / 16th-order LPC vocal tract length (VTL) profiling + norm-preserving 256-D VCTK timbre blending.
   - Automatically inspects target recordings and routes Zero-Shot / Frozen-`enc_p` Few-Shot / Full-Tune GAN training, plus parallel DTW 768×768 Ridge feature de-leakage algebraically fused at **0 ms runtime overhead**.
4. **First-Run Hardware Preflight & 28-Gate Automated Release Audit**
   - Detects mic permissions, virtual microphones (BlackHole 2ch / VB-Cable / PipeWire with one-click setup), GPU vendor, and SOTA weights; offline 48 kHz preset audition remains unblocked even if mic access is denied.

---

## Quick Build & Run

### macOS (Apple Silicon `.app` + `.dmg`)
```bash
./scripts/build_app_mac.sh
```
Artifacts:
- `src-tauri/target/release/bundle/macos/VoiceBridgeStudio.app`
- `src-tauri/target/release/bundle/dmg/VoiceBridgeStudio_<version>_aarch64.dmg`

### Windows 11 · Universal GPU (`.exe` NSIS + `.msi`)
```powershell
# Downloads official ONNX Runtime DirectML (win-x64) + DirectML.dll, probes optional TensorRT, builds avb_host.exe & installers
powershell -ExecutionPolicy Bypass -File scripts\build_app_windows.ps1
# Append -WithPython to auto-setup Python training stack (auto-detects NVIDIA / AMD / Intel, or pass -GpuVendor)
```
Includes built-in 48 kHz real-time noise suppression across all GPUs (no NVIDIA Broadcast required). Click **Install Virtual Mic** inside the app to set up signed VB-Cable and pick it as your mic in Discord, OBS, or games.

### Linux (`.AppImage` / `.deb`, PipeWire capture seam reserved)
```bash
./scripts/build_app_linux.sh
```

---

## Free Signing & Artifact Verification

See [docs/FREE_SIGNING_AND_RELEASE.md](docs/FREE_SIGNING_AND_RELEASE.md) and [.github/workflows/release.yml](.github/workflows/release.yml):
- **SHA-256 Checksums**: `shasum -a 256 -c SHA256SUMS.txt`
- **GitHub SLSA Build Provenance** & **Sigstore Cosign Keyless Bundles** (automated in full cloud release runs)
- **macOS Ad-Hoc Deep Signing**: after dragging to `/Applications`, clear the browser quarantine attribute once:
  ```bash
  xattr -cr /Applications/VoiceBridgeStudio.app
  ```
- **Windows OSS Authenticode**: built-in SignPath Foundation hook (activates automatically when repository secrets are configured).

---

## Offline SOTA Training & Export CLI

```bash
# 0. Download SOTA base models (ContentVec-768 / RMVPE / f0G48k.pth)
.venv/bin/python python/sota/download_sota_bases.py --out-dir models/sota_bases

# 1. Curate target audio & auto-select training regime (10s / 1min / 10min)
.venv/bin/python python/sota/target_curator.py --input raw_target_audio --out-dir data/curated_target

# 2. Dual source-target alignment (add --parallel when both read the 15s core prompt)
.venv/bin/python python/sota/source_target_aligner.py \
  --source-wav user_15s_core.wav --target-wav data/curated_target/golden_ref_48k.wav \
  --out-dir data/alignment --parallel

# 3. Adaptive fine-tune & 0 ms algebraically fused ONNX export (--device: auto/cuda/rocm/xpu/dml/mps/cpu)
.venv/bin/python python/sota/train_rvc_v2_adaptive.py \
  --curated-dir data/curated_target --regime auto --device auto \
  --out-pth runs/adaptive_rvc_v2.pth --export-onnx-dir models/sota_rvc_onnx \
  --alignment-pt data/alignment/alignment_adapter.pt --profile-json configs/voicebridge_mac.json

# 4. (NVIDIA RTX 20/30/40/50) Compile native SM TensorRT FP16 .engine
python python/03_export_trt_sm120.py \
  --content-onnx models/sota_rvc_onnx/content_encoder.onnx \
  --f0-onnx models/sota_rvc_onnx/rmvpe.onnx \
  --vocoder-onnx models/sota_rvc_onnx/vocoder_48k.onnx \
  --out-dir models/sota_rvc_sm120 --profile-json configs/voicebridge_windows.json
```

---

## Architecture Docs & License
- Project Design Standard: [docs/PROJECT_DESIGN_STANDARD.md](docs/PROJECT_DESIGN_STANDARD.md)
- v2.0 Design Suite: [01_PRD_PM.md](docs/design/01_PRD_PM.md) · [02_PRODUCT_ARCH_PA.md](docs/design/02_PRODUCT_ARCH_PA.md) · [03_TECH_ARCH_TA.md](docs/design/03_TECH_ARCH_TA.md) · [04_EXECUTION_PLAN_AND_GATE.md](docs/design/04_EXECUTION_PLAN_AND_GATE.md)
- 28-Gate Release Standard: [tests/RELEASE_QUALITY_STANDARD.md](tests/RELEASE_QUALITY_STANDARD.md)
- License: [MIT LICENSE](LICENSE)
