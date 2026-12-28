# VoiceBridge Studio v2.0 — 技术架构与工程设计文档（技术架构师视角 · TA）

> **依据标准**：[PROJECT_DESIGN_STANDARD.md](../PROJECT_DESIGN_STANDARD.md)（`TA-01` ~ `TA-07`）  
> **上游输入**：[01_PRD_PM.md](./01_PRD_PM.md) · [02_PRODUCT_ARCH_PA.md](./02_PRODUCT_ARCH_PA.md)  
> **核心目标**：冻结 v2.0 模块化拆分蓝图（清偿 `DEBT-02`）、`schema_version: 2` 跨语言强契约（清偿 `DEBT-04`）、`run_preflight_check` 硬件体检架构（清偿 `DEBT-05`）、以及 Windows RTX 5070 Ti `sm_120` 与 Linux PipeWire 工程落地接口（清偿 `DEBT-03`）。

---

## 1. C4 架构拓扑与进程/信任边界（TA-01）

```mermaid
flowchart TB
  subgraph P1["进程 1 · 原生 WebView (CSP 沙箱 · 零本地 HTTP 端口)"]
    UI_SHELL["ui/index.html (~480 行语义壳)"]
    UI_MOD["ui/js/{ipc,state,studio,voice_dna,routing,train,main}.js<br/>原生 ES Modules · 零构建依赖"]
    UI_CSS["ui/styles/{tokens,layout,components}.css"]
  end

  subgraph P2["进程 2 · Tauri v2 Rust 编排宿主 (src-tauri)"]
    R_MAIN["lib.rs (~120 行入口/托盘/注册表)"]
    R_STATE["state.rs + paths.rs (状态锁/可写 Workdir/OS 路径)"]
    R_CMD["commands/{audio,voice_dna,training,preflight,system}.rs<br/>21 个 #[tauri::command]"]
  end

  subgraph P3["进程 3 · C++20 avb_host 实时音频侧车 (独立 OS 进程)"]
    C_IO["AudioBridge<br/>CoreAudio AUHAL | WASAPI | PipeWire(预留)"]
    C_RB["LockFreeRingBuffer (SPSC 无锁零分配)"]
    C_PROC["StreamingVoiceProcessor<br/>48kHz 10ms → 80Hz HPF → 滞回 VAD → 引擎 → SOLA"]
    C_ENG["AnimeDSP | ONNXRuntime (FP32 精确) | TensorRT FP16 (sm_120)"]
  end

  subgraph P4["进程 4 · 离线 Python SOTA 训练子进程 (按需拉起)"]
    PY_ML["adaptive_voice_designer · target_curator · source_target_aligner · train_rvc_v2_adaptive · export_rvc_v2_onnx · 03_export_trt_sm120"]
  end

  UI_MOD <-->|"Tauri 原生 IPC (safeInvoke)"| R_CMD
  R_CMD --> R_STATE
  R_STATE <-->|"stdin/stdout JSON 行协议 (--ipc)"| C_PROC
  R_STATE -.->|"独立可写 Workdir 子进程"| PY_ML
  C_IO <--> C_RB <--> C_PROC --> C_ENG
```

### 信任与故障隔离边界
- **边界 1（WebView ↔ Rust）**：Tauri CSP 锁定 `default-src 'self'`；所有命令仅通过显式注册的 `#[tauri::command]` 暴露；文件路径选择由 Rust 原生对话框返回，不信任前端任意拼接 shell 命令。
- **边界 2（Rust ↔ C++ 实时侧车）**：音频引擎在独立 OS 进程运行；即使显卡驱动或音频设备异常崩溃，Rust 捕获退出码并推送状态回落到 `ERROR`，绝不拖垮主窗口。
- **边界 3（实时侧车 ↔ Python ML）**：运行期实时变声 100% 脱离 Python 解释器与 GC；Python 仅在用户主动触发声纹分析、目标体检、对齐或微调训练时按需启动并在结束后退出释放显存。

---

## 2. 实时音频 SLA 与跨平台静态张量不变量（TA-02）

### 关键架构不变量：双端统一 240 ms（`11520` 样本）静态窗契约
经实测验证，导出的 SOTA RVC v2 ONNX 图（`content_encoder.onnx` / `rmvpe.onnx` / `vocoder_48k.onnx`）固定接收 `audio_16k` 长度 **`3840`**（对应 48 kHz 下 **`11520` 样本 = `240 ms`**）。双端通过调整 `context` 与 `hop` 的配比，在**不改动任何模型图结构**的前提下实现各自硬件的最优延迟：

| 平台配置 | `sample_rate` | `context_samples` | `hop_samples` | `lookahead_samples` | 总窗口（必须 `== 11520`） | 实时 SLA 门槛 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **macOS Apple Silicon** (`voicebridge_mac.json`) | `48000` | `5280` (110 ms) | `5280` (110 ms) | `960` (20 ms) | **`11520`** (`3840` @16k) | `P95 < 93.5 ms`、`max < 110 ms`、`RTF < 0.80`（实测 `0.73–0.76`） |
| **Windows RTX 5070 Ti** (`voicebridge_windows.json`) | `48000` | `9600` (200 ms) | `960` (20 ms) | `960` (20 ms) | **`11520`** (`3840` @16k) | `P95 < 17.0 ms`、`max < 20.0 ms`、`RTF < 0.85`（待实机验真） |

### 实时音频回调安全铁律
- `CoreAudio` / `WASAPI` / 未来 `PipeWire` 音频回调线程：**0 堆分配、0 互斥锁阻塞、0 文件/终端 IO**，仅做固定 480 样本（10 ms）与 `LockFreeRingBuffer` 拷贝及原子溢出计数。
- `avb_host --benchmark` 强制校验：`p95_ms < hop_ms * 0.85 && max_ms < hop_ms`，任何单帧越界直接判 `OVER_BUDGET`（退出码 `1`）。

---

## 3. 代码模块化拆分设计（TA-05 · 清偿 DEBT-02）

实测当前 `ui/index.html` 为 **`2,397` 行**、`src-tauri/src/lib.rs` 为 **`1,616` 行**，均已超过 `1,500` 行单文件红线。v2.0 按严格高内聚低耦合原则拆分，**且坚持零前端打包器（无 Vite/Webpack，直接由 Tauri WebView 加载原生 ES Modules）**：

### 3.1 Rust 后端模块树（`src-tauri/src/`，每文件 `<= 380` 行）

| 目标文件 | 归属原 `lib.rs` 行段与职责 | 预估行数 |
| :--- | :--- | :---: |
| `src-tauri/src/state.rs` | `TelemetryState`、`RunningEngine`、`JobRuntime`、`InnerState`、`AppState`、`stop_engine_internal`、`stop_job_internal` | ~180 行 |
| `src-tauri/src/paths.rs` | `apply_no_window`、`target_triple`、`find_sidecar_binary`、`find_resource_root`、`resolve_writable_config`、`resolve_writable_workdir`、`find_sota_base_file`、`find_python_bin`、`backend_flag` | ~200 行 |
| `src-tauri/src/wav_utils.rs` | `compute_wav_peaks`、`write_synthetic_voice_wav`、会话级唯一临时 WAV 路径生成 | ~140 行 |
| `src-tauri/src/commands/audio.rs` | `get_status`、`list_devices`、`start_engine`、`stop_engine`、`tune_engine`、`reset_engine`、`save_config`、`run_benchmark`、`run_wav_audition`、`get_preset_sample_audio` | ~380 行 |
| `src-tauri/src/commands/voice_dna.rs` | `get_phonetic_prompts`、`record_user_voice`、`analyze_and_generate_voices`、`get_saved_voice_dna` | ~220 行 |
| `src-tauri/src/commands/training.rs` | `curate_target_audio`、`align_source_and_target`、`start_job`、`stop_job`、`get_job_status` | ~320 行 |
| `src-tauri/src/commands/preflight.rs` | **新增** `run_preflight_check` + `open_os_audio_settings`（清偿 `DEBT-05`） | ~180 行 |
| `src-tauri/src/commands/system.rs` | `pick_path`（macOS `osascript` / Windows PowerShell WinForms / Linux `zenity`） | ~100 行 |
| `src-tauri/src/lib.rs` | 模块声明、系统托盘、`tauri::generate_handler![]`（22 命令）与 `run()` 入口 | ~120 行 |

### 3.2 前端模块树（`ui/`，零打包器原生 ES Modules，每文件 `<= 480` 行）

| 目标文件 | 职责边界 | 预估行数 |
| :--- | :--- | :---: |
| `ui/index.html` | 纯语义 HTML 骨架（侧栏、常驻控制坞、首启自检条、4 页面骨架）+ `<link>` + `<script type="module" src="js/main.js">` | ~480 行 |
| `ui/styles/tokens.css` | 颜色变量（WCAG 2.1 AA 锁定）、字体栈、圆角与间距 Token | ~100 行 |
| `ui/styles/layout.css` | 应用双栏布局、三视口响应断点、12 音色网格与 5 卡声纹网格 | ~280 行 |
| `ui/styles/components.css` | 按钮、滑块、`.path-row`、波形容器、自检胶囊与 Toast | ~320 行 |
| `ui/js/ipc.js` | `safeInvoke()`、`pickPathFor()`、全局常驻错误横幅写入与 Toast 调度 | ~90 行 |
| `ui/js/state.js` | 前端 SSOT 状态对象、12 款内置 `VOICE_ROLES` 词典、按钮锁状态 | ~140 行 |
| `ui/js/preflight.js` | 首启自检条渲染、状态机迁移（`SCANNING/ALL_GREEN/PARTIAL_WARN/LIVE_BLOCKED`）与一键修复跳转 | ~130 行 |
| `ui/js/studio.js` | 声色工作台：卡片渲染、分类筛选、Retina Canvas 波形、A/B 试听与 25 ms 防抖推子 | ~340 行 |
| `ui/js/voice_dna.js` | 专属自然音色：15s/45s 提词器、录制进度、5 KPI 与 7 定制音色生成应用 | ~280 行 |
| `ui/js/routing.js` | 声卡路由与压测：设备刷新、引擎选择、压测防重入与自定义 WAV 试听 | ~210 行 |
| `ui/js/train.js` | AI 训练工坊：目标四档路由、双端 DTW 对齐、异步任务与 500 ms 日志轮询 | ~290 行 |
| `ui/js/main.js` | 启动初始化：并行拉取 `get_status` + `run_preflight_check` + `get_saved_voice_dna` + 遥测事件绑定 | ~120 行 |

> **关键兼容验证约束**：拆分 ES Modules 后，`tests/run_ui_ux_tests.mjs` 的本地静态 HTTP 服务需继续正确提供 `/ui/js/*.js`（`Content-Type: application/javascript`）与 `/ui/styles/*.css`（`Content-Type: text/css`），且 `FUNC-01` / `G09` 静态 IPC 契约扫描同步改为扫描 `ui/js/*.js` 全量文件！

---

## 4. 跨语言契约与 `schema_version: 2` 强校验（TA-03 · 清偿 DEBT-04）

### 4.1 配置文件强契约（`configs/voicebridge_*.json`）
在 `VoiceProfileConfig` 根对象强制增加 `"schema_version": 2`：
```json
{
  "schema_version": 2,
  "profile_name": "voicebridge_mac_sota_48k",
  "streaming": {
    "sample_rate": 48000,
    "io_frame_samples": 480,
    "hop_samples": 5280,
    "context_samples": 5280,
    "lookahead_samples": 960,
    "sola_overlap_samples": 480,
    "sola_search_samples": 480
  }
}
```
- **C++ `config_loader.cpp` 强校验规则**：
  1. `schema_version` 必须显式存在且 `== 2`（缺失或不等直接返回可读错误：`Unsupported config schema_version; expected 2`）；
  2. 新增不变量检查：当配置绑定 SOTA ONNX/TRT 模型且未声明动态窗时，校验 `(context + hop + lookahead) % 3 == 0` 且在加载 `onnx_meta.json` 时核对 `schema_version == 2` 与 `window_samples_48k` 一致性。

### 4.2 新增 IPC 契约：`run_preflight_check` & `open_os_audio_settings`（清偿 DEBT-05）

```ts
// invoke('run_preflight_check') -> PreflightReport
interface PreflightCheckItem {
  id: 'audio_capture' | 'audio_render' | 'virtual_cable' | 'sota_models' | 'gpu_accel';
  status: 'ok' | 'warn' | 'blocked';
  title: string;
  detail: string;
  action_label?: string;     // 例如 "打开系统麦克风权限" / "一键拉取底座"
  action_kind?: 'open_os_settings' | 'download_sota_bases' | 'refresh';
}

interface PreflightReport {
  schema_version: 2;
  os: 'macos' | 'windows' | 'linux';
  overall: 'all_green' | 'partial_warn' | 'live_blocked';
  can_go_live: boolean;
  can_audition_offline: boolean;
  checks: PreflightCheckItem[];
}
```
- **各平台探测逻辑（严格无副作用只读探测）**：
  - **macOS**：调用 `avb_host --list-devices --json` 校验捕获/渲染设备非空；检查 `BlackHole` 是否存在（存在 `ok`，缺失 `warn` 提示可选）；检查 `models/sota_bases/{hubert_base.pt,rmvpe.pt,f0G48k.pth}` 与 `models/sota_rvc_onnx/*.onnx`。
  - **Windows**：枚举 WASAPI 设备分别检查 `NVIDIA Broadcast`（输入）与 `CABLE Input`（输出），检测 `nvinfer_10.dll` / CUDA 可用性以判定 `TRT-FP16` vs `ONNX` 建议。
  - **Linux**：调用 `avb_host --list-devices --json` 探测 PipeWire-Pulse 设备并如实回报 `audio_capture: warn (Linux PipeWire 实时捕获预留，离线 WAV/训练可用)`。

---

## 5. 跨平台抽象与 Linux PipeWire / Windows RTX 5070 Ti 接口规划（TA-04 · 清偿 DEBT-03）

| 平台 | 实时音频桥接 | 推理加速路径 | 打包产物与自包含要求 | 当前状态 |
| :--- | :--- | :--- | :--- | :--- |
| **macOS (arm64)** | `cpp/src/coreaudio_bridge.cpp`（AUHAL 48 kHz） | `AnimeDSP` / `ONNXRuntime FP32 并行` | `VoiceBridgeStudio.app` + `.dmg`；`codesign --deep --strict`；仅 `@executable_path` RPATH | **已实机通过 24 项门禁** |
| **Windows 11 (x64)** | `cpp/src/wasapi_bridge.cpp`（MMCSS Pro Audio 线程） | `AnimeDSP` / `ONNXRuntime` / `TensorRT 10.8+ FP16 (sm_120)` | NSIS `.exe` / `.msi`（`currentUser` 免提权）；旁带 `onnxruntime.dll` / `nvinfer_10.dll` | 代码与脚本就位，**待 Windows RTX 5070 Ti 实机编译与 `hop=20 ms` 验真** |
| **Linux (x64)** | `cpp/src/linux_audio_bridge.cpp`（`AVB_ENABLE_PIPEWIRE=1` 接入 `libpipewire-0.3` `pw_stream` 48 kHz 回调） | `AnimeDSP` / `ONNXRuntime` / `TensorRT CUDA` | `.AppImage` / `.deb`；`$ORIGIN` RPATH | `pactl` 枚举 + 离线 WAV/压测已就位；实时 PipeWire 回调预留待按需接入 |

---

## 6. 测试金字塔与门禁演进（TA-06）

在现有 24 项门禁（`G01`–`G24`）基础上，v2.0 实施完成后同步扩充 **4 项新门禁（`G25`–`G28`）**：
- **`G25` 品牌与标识一致性门禁**：扫描全仓库源码/配置/构建脚本，确认 `AnimeVoiceBridge` / `com.animevoicebridge.studio` 清零（`== 0`）。
- **`G26` 单文件复杂度守卫门禁**：自动检测 `ui/` 与 `src-tauri/src/` 中所有非生成源码文件行数 `<= 1,500` 行，防架构退化。
- **`G27` Schema 版本强校验门禁**：验证 `configs/voicebridge_*.json` 含 `"schema_version": 2`，且 C++ `test_avb_core` 单元测试验证「缺少或错误 `schema_version` 必须被 `config_loader` 明确拒绝」。
- **`G28` 首启自检流与多文件 IPC 契约门禁**：Chrome CDP 验证 `run_preflight_check` 在 `all_green` / `partial_warn` / `live_blocked` 三态下的渲染、折叠与「阻塞实时不阻塞离线试听」守卫；静态 IPC 扫描覆盖 `ui/js/*.js` 全目录。

---

## 7. v2.0 新增架构决策记录（TA-07 · ADR-006 ~ ADR-008）

延续 [PROJECT_DESIGN_STANDARD.md](../PROJECT_DESIGN_STANDARD.md) 中的 `ADR-001`–`ADR-005`，v2.0 新增 3 条正式 ADR：

| ADR 编号 | 决策主题 | 最终决策 | 依据与权衡 |
| :--- | :--- | :--- | :--- |
| **ADR-006** | 前端模块化方案 | 采用 **原生 ES Modules + 纯 CSS 分层**，不引入 Node 构建链（Vite/React） | 保持零前端编译步骤与秒级迭代；Tauri v2 WebView（WKWebView / WebView2 / WebKitGTK）原生完整支持 ESM；避免引入数百 MB `node_modules` 供应链风险。 |
| **ADR-007** | 品牌与配置零兼容迁移 | 一次性全仓切换为 `VoiceBridge Studio`（`com.voicebridge.studio`）与 `schema_version: 2` | 严格贯彻零兼容层原则，避免新老配置目录和品牌名长期双轨并存制造隐蔽 Bug；用户旧配置目录通过明确版本报错提示一键重置。 |
| **ADR-008** | 首启自检非阻塞设计 | `run_preflight_check` 仅只读探测并给出可操作修复入口，绝不以强弹窗阻断离线试听与训练 | 保证 `TTFV <= 15 秒` 的 PM 北极星指标：用户即便未插麦或未授权也能先听见真实 AI 变声效果再决定授权配置。 |
