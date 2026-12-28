<p align="center">
  <img src="assets/brand/voicebridge-banner.svg" alt="VoiceBridge Studio Banner" width="100%" />
</p>

<p align="center">
  <a href="README.md">简体中文</a> · <a href="README.en.md">English</a> · <b>Русский</b> · <a href="https://years-enron.github.io/voicebridge-studio/ru/">Официальный сайт</a>
</p>

<p align="center">
  <b>100% локальная офлайн-студия ИИ-преобразования голоса в реальном времени и адаптивного Voice DNA</b><br/>
  Трёхъязычный интерфейс (RU / EN / ZH) · Нативный Tauri v2 · Изолированный C++20 движок <code>avb_host</code> · Ускорение на GPU NVIDIA / AMD / Intel / Qualcomm / Apple Silicon
</p>

---

## Реальные скриншоты приложения и замеры

> Все скриншоты сняты напрямую с работающего интерфейса VoiceBridge Studio в 2× HiDPI. Переключатель `中文 | EN | RU` в левой панели мгновенно меняет язык всего приложения.

### Студия голоса — 12 стилей и мгновенная офлайн-прослушка 48 кГц (RU / EN / ZH)

![VoiceBridge Studio — Русский интерфейс](docs/screenshots/studio_ru.png)

| English UI (`EN`) | 简体中文 (`ZH`) |
| :---: | :---: |
| ![English UI](docs/screenshots/studio_en.png) | ![Chinese UI](docs/screenshots/studio_zh.png) |

### Голосовой DNA · Проверка железа и бенчмарк ONNX (`RTF 0.74 PASS`) · Мастерская обучения ИИ

| Голосовой DNA и 7 персональных тембров | Маршрутизация звука, самодиагностика и тест ONNX |
| :---: | :---: |
| ![Voice DNA](docs/screenshots/voice_dna.png) | ![Маршрутизация и бенчмарк](docs/screenshots/routing_benchmark.png) |

![Мастерская адаптивного обучения ИИ](docs/screenshots/train_lab.png)

---

## Ключевые возможности

1. **Изолированная архитектура жёсткого реального времени (по принципам NVIDIA Broadcast / Maxine Audio SDK)**
   - WebView UI ↔ Rust-оркестратор ↔ отдельный C++20 sidecar-процесс `avb_host --ipc` — **без локальных HTTP-портов и без зависимости от Python во время работы**.
   - Фиксированные кадры 48 кГц / 10 мс, lock-free SPSC-буфер, ФВЧ Баттерворта 80 Гц от задувания, **встроенное спектральное шумоподавление 48 кГц (NVIDIA Broadcast не нужен)**, гистерезисный VAD-гейт и фазовая сшивка SOLA.
   - **Встроенная локализация RU / EN / ZH**: мгновенное переключение в боковой панели с сохранением в `localStorage` и автотестом вёрстки на отсутствие переполнения кириллицы (`I18N-01` через Chrome CDP).
2. **Универсальное ускорение на всех популярных GPU (NVIDIA + AMD + Intel + Qualcomm + Apple Silicon)**
   - **Windows (без установки CUDA / ROCm SDK)**: в установщики `.exe` и `.msi` уже встроены официальные `ONNX Runtime DirectML 1.20.1` + `DirectML.dll 1.15.2` с **автоматическим выбором дискретной видеокарты через DXGI** (пропускает программный WARP и на ноутбуках с двумя GPU выбирает мощную дискретную карту). Из коробки ускоряет **NVIDIA (GTX 16xx / RTX 20/30/40/50)**, **AMD Radeon (RX 5000/6000/7000/9000 и встройки Ryzen)**, **Intel (Arc A/B, Core Ultra Arc iGPU, Iris Xe / UHD)** и **Qualcomm Adreno (Windows ARM64)**.
   - **Режим NVIDIA TensorRT FP16**: автоматическое определение архитектуры RTX 20/30/40/50 (`sm_75` / `sm_86` / `sm_89` / `sm_120`) и компиляция нативных `.engine`-файлов.
   - **Linux GPU**: динамическое подключение через официальный `OrtApi` — `CUDA` (NVIDIA), `ROCm` / `MIGraphX` (AMD Radeon) и `OpenVINO GPU_FP32` (Intel Arc / Core Ultra / Iris Xe).
   - **Apple Silicon (M1/M2/M3/M4)**: точное многопоточное FP32-расписание для SOTA-моделей >45 МБ (замер на M2 Max: `RTF 0.74 PASS`) + CoreML + `AnimeDSP` (~0.9 мс без весов).

| Аппаратная платформа | Инференс в реальном времени (`avb_host`) | Офлайн-обучение (Python) | Требования |
| :--- | :--- | :--- | :--- |
| **Windows · NVIDIA (GTX 16xx / RTX 20/30/40/50)** | **ONNX DirectML** (автовыбор dGPU) / **CUDA** / **TensorRT FP16** | PyTorch `cu124` (RTX 20–40) / `cu128` (RTX 50) | DirectML из коробки; TRT опционально |
| **Windows · AMD Radeon (RX 5000–9000 и Ryzen iGPU)** | **ONNX DirectML** (встроен) / `AnimeDSP` | `torch-directml` (`--device dml`) | **Без установки ROCm/CUDA** |
| **Windows · Intel (Arc A/B / Core Ultra / Iris Xe / UHD)** | **ONNX DirectML** (встроен) / **OpenVINO GPU** / `AnimeDSP` | PyTorch **Intel XPU** (`--device xpu`) / `torch-directml` | DirectML из коробки |
| **Windows · Qualcomm Adreno (Snapdragon X)** | **ONNX DirectML** (D3D12) / `AnimeDSP` | DirectML / CPU | Без дополнительных SDK |
| **Linux · NVIDIA RTX** | **ONNX CUDA** / **TensorRT FP16** | PyTorch CUDA (`--device cuda`) | Драйвер NVIDIA + CUDA |
| **Linux · AMD Radeon (RX 6000/7000/9000)** | **ONNX ROCm / MIGraphX** / `AnimeDSP` | PyTorch ROCm (`--device rocm`) | AMD ROCm 6.x |
| **Linux · Intel Arc / Core Ultra / Iris Xe** | **ONNX OpenVINO (`GPU_FP32`)** / `AnimeDSP` | PyTorch **Intel XPU** (`--device xpu`) | Драйвер Intel + OpenVINO / XPU |
| **macOS · Apple Silicon (M1/M2/M3/M4)** | **ONNX FP32 Parallel** / CoreML / `AnimeDSP` | PyTorch **MPS** (`--device mps`) | Работает из коробки |

3. **Адаптивный Voice DNA + 4-режимный ИИ-маршрутизатор (0 с / 10 с / 1 мин / 10 мин)**
   - Фонетические суфлёры на 15 / 45 секунд + оценка длины голосового тракта (VTL, RMVPE + 16-порядковый LPC) + смешивание 256-мерных эмбеддингов VCTK без искажения нормы.
   - Автоматический выбор режима (Zero-Shot / Few-Shot с заморозкой `enc_p` / полное GAN-дообучение) и параллельное выравнивание DTW 768×768 с алгебраической сшивкой (**0 мс дополнительной задержки**).
4. **Самодиагностика железа при первом запуске и 28 автоматических критериев качества**
   - Проверяет микрофон, виртуальный микрофон (BlackHole 2ch / VB-Cable / PipeWire с установкой в один клик), производителя GPU и наличие весов SOTA; даже без прав на микрофон встроенная офлайн-прослушка 48 кГц остаётся доступной.

---

## Быстрая сборка и запуск

### macOS (Apple Silicon `.app` + `.dmg`)
```bash
./scripts/build_app_mac.sh
```
Артефакты:
- `src-tauri/target/release/bundle/macos/VoiceBridgeStudio.app`
- `src-tauri/target/release/bundle/dmg/VoiceBridgeStudio_<version>_aarch64.dmg`

### Windows 11 · Все GPU (`.exe` NSIS + `.msi`)
```powershell
# Скачивает официальный ONNX Runtime DirectML (win-x64) + DirectML.dll, ищет TensorRT, собирает avb_host.exe и установщики
powershell -ExecutionPolicy Bypass -File scripts\build_app_windows.ps1
# Добавьте -WithPython для автоустановки Python-окружения (автоопределение NVIDIA / AMD / Intel или флаг -GpuVendor)
```
Встроенное шумоподавление 48 кГц работает на любых GPU (NVIDIA Broadcast не требуется). Нажмите в приложении **«Установить вирт. микрофон»** для настройки VB-Cable и выберите его в Discord, OBS или играх.

### Linux (`.AppImage` / `.deb`, захват PipeWire зарезервирован)
```bash
./scripts/build_app_linux.sh
```

---

## Бесплатная подпись и проверка контрольных сумм

Подробнее см. [docs/FREE_SIGNING_AND_RELEASE.md](docs/FREE_SIGNING_AND_RELEASE.md) и [.github/workflows/release.yml](.github/workflows/release.yml):
- **Проверка SHA-256**: `shasum -a 256 -c SHA256SUMS.txt`
- **GitHub SLSA Build Provenance** и **Sigstore Cosign** (при полной облачной сборке релиза)
- **macOS Ad-Hoc подпись**: после копирования в `/Applications` снимите флаг карантина браузера:
  ```bash
  xattr -cr /Applications/VoiceBridgeStudio.app
  ```
- **Windows Authenticode для OSS**: встроен хук SignPath Foundation (активируется при добавлении секретов в репозиторий).

---

## Консольное обучение и экспорт SOTA-моделей

```bash
# 0. Скачивание базовых весов SOTA (ContentVec-768 / RMVPE / f0G48k.pth)
.venv/bin/python python/sota/download_sota_bases.py --out-dir models/sota_bases

# 1. Очистка целевого аудио и автовыбор стратегии (10с / 1 мин / 10 мин)
.venv/bin/python python/sota/target_curator.py --input raw_target_audio --out-dir data/curated_target

# 2. Двустороннее выравнивание (добавьте --parallel при чтении общего 15-сек текста)
.venv/bin/python python/sota/source_target_aligner.py \
  --source-wav user_15s_core.wav --target-wav data/curated_target/golden_ref_48k.wav \
  --out-dir data/alignment --parallel

# 3. Адаптивное дообучение и экспорт ONNX с нулевыми накладными расходами (--device: auto/cuda/rocm/xpu/dml/mps/cpu)
.venv/bin/python python/sota/train_rvc_v2_adaptive.py \
  --curated-dir data/curated_target --regime auto --device auto \
  --out-pth runs/adaptive_rvc_v2.pth --export-onnx-dir models/sota_rvc_onnx \
  --alignment-pt data/alignment/alignment_adapter.pt --profile-json configs/voicebridge_mac.json

# 4. (NVIDIA RTX 20/30/40/50) Компиляция нативного TensorRT FP16 .engine
python python/03_export_trt_sm120.py \
  --content-onnx models/sota_rvc_onnx/content_encoder.onnx \
  --f0-onnx models/sota_rvc_onnx/rmvpe.onnx \
  --vocoder-onnx models/sota_rvc_onnx/vocoder_48k.onnx \
  --out-dir models/sota_rvc_sm120 --profile-json configs/voicebridge_windows.json
```

---

## Документация и лицензия
- Стандарт проектирования: [docs/PROJECT_DESIGN_STANDARD.md](docs/PROJECT_DESIGN_STANDARD.md)
- Архитектура v2.0: [01_PRD_PM.md](docs/design/01_PRD_PM.md) · [02_PRODUCT_ARCH_PA.md](docs/design/02_PRODUCT_ARCH_PA.md) · [03_TECH_ARCH_TA.md](docs/design/03_TECH_ARCH_TA.md) · [04_EXECUTION_PLAN_AND_GATE.md](docs/design/04_EXECUTION_PLAN_AND_GATE.md)
- 28 критериев выпуска: [tests/RELEASE_QUALITY_STANDARD.md](tests/RELEASE_QUALITY_STANDARD.md)
- Лицензия: [MIT LICENSE](LICENSE)
