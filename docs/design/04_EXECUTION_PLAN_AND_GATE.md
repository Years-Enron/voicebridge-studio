# VoiceBridge Studio v2.0 — 三方联合准入签核与实施路线图

> **依据标准**：[PROJECT_DESIGN_STANDARD.md](../PROJECT_DESIGN_STANDARD.md) 第五章（9 项立项准入检查表）  
> **配套设计文档**：[01_PRD_PM.md](./01_PRD_PM.md) · [02_PRODUCT_ARCH_PA.md](./02_PRODUCT_ARCH_PA.md) · [03_TECH_ARCH_TA.md](./03_TECH_ARCH_TA.md)

---

## 一、三方联合立项准入签核表（编码前强制检查）

| # | 角色 | 准入检查项 | 签核状态 | 设计文档锚点 |
| :-: | :---: | :--- | :---: | :--- |
| 1 | **PM** | 明确目标用户 4 档、TTFV/声学/延迟量化红线与 Non-Goals | **PASS** | [01_PRD_PM.md §1–§3](./01_PRD_PM.md) |
| 2 | **PM** | 定义无显卡/无权限/短素材/无虚拟声卡降级路径与双预置 WAV 验收标准 | **PASS** | [01_PRD_PM.md §4 & §6](./01_PRD_PM.md) |
| 3 | **PA** | 统一语言词典与 6 大领域实体冻结，明确全仓品牌收口清单 | **PASS** | [02_PRODUCT_ARCH_PA.md §1](./02_PRODUCT_ARCH_PA.md) |
| 4 | **PA** | 完成 4 套有限状态机（实时会话 / 首启体检 / Voice DNA / 训练路由）与防呆守卫 | **PASS** | [02_PRODUCT_ARCH_PA.md §3](./02_PRODUCT_ARCH_PA.md) |
| 5 | **PA** | 冻结状态唯一真源（SSOT）、三视口零孤儿网格、WCAG 2.1 AA 与无障碍约束 | **PASS** | [02_PRODUCT_ARCH_PA.md §4–§5](./02_PRODUCT_ARCH_PA.md) |
| 6 | **TA** | 确认不破坏音频回调无锁安全、保持 `11520` 静态窗不变量、满足 `P95 < 0.85×hop` & `max < hop` | **PASS** | [03_TECH_ARCH_TA.md §1–§2](./03_TECH_ARCH_TA.md) |
| 7 | **TA** | 定义 `schema_version: 2` 强契约、`run_preflight_check` IPC 与跨语言边界校验 | **PASS** | [03_TECH_ARCH_TA.md §4](./03_TECH_ARCH_TA.md) |
| 8 | **TA** | 沉淀 `ADR-006`–`ADR-008`，冻结 Rust 9 文件 + 前端 12 文件模块化拆分蓝图（每文件 `<= 480` 行） | **PASS** | [03_TECH_ARCH_TA.md §3 & §7](./03_TECH_ARCH_TA.md) |
| 9 | **QA** | 规划 `G25`–`G28` 自动化门禁接入 [run_release_gate.sh](../../tests/run_release_gate.sh) 与 [run_ui_ux_tests.mjs](../../tests/run_ui_ux_tests.mjs) | **PASS** | [03_TECH_ARCH_TA.md §6](./03_TECH_ARCH_TA.md) |

**签核结论**：9/9 项全部满足准入条件，**VoiceBridge Studio v2.0 工程改造已具备按阶段安全实施的全部前提**。

---

## 二、分阶段实施路线图（按风险从低到高、每阶段独立过门禁）

```mermaid
flowchart LR
  M1["Milestone 1 · Schema & 品牌收口<br/>清偿 DEBT-04 & DEBT-01<br/>新增门禁 G25 / G27"]
  M2["Milestone 2 · Rust & UI 模块化拆分<br/>清偿 DEBT-02<br/>新增门禁 G26"]
  M3["Milestone 3 · 首启硬件体检向导<br/>清偿 DEBT-05<br/>新增门禁 G28"]
  M4["Milestone 4 · 跨端实机闭环<br/>清偿 DEBT-03<br/>Windows RTX 5070 Ti + Linux PipeWire"]

  M1 --> M2 --> M3 --> M4
```

| 阶段 | 清偿债项 | 涉及文件与核心改动 | 阶段验收硬标准 |
| :--- | :---: | :--- | :--- |
| **M1 · Schema 版本化与品牌统一** | `DEBT-04`、`DEBT-01` | 1. `configs/voicebridge_{mac,windows}.json`、`config_loader.cpp`、`export_rvc_v2_onnx.py`、`adaptive_voice_designer.py` 写入并强校验 `"schema_version": 2`；<br/>2. 全仓统一 `VoiceBridge Studio` / `com.voicebridge.studio` / `VoiceBridgeStudio.app`（含 `tauri.conf.json`、`CMakeLists.txt`、`scripts/build_app_*`）。 | `G01`–`G24` + 新增 `G25`/`G27` 全部 `PASS`，重新打包签名 `VoiceBridgeStudio.app` 脱离仓库独立运行通过。 |
| **M2 · 前后端零构建模块化拆分** | `DEBT-02` | 1. `src-tauri/src/lib.rs`（1,616 行）拆分为 9 个模块（每文件 `<= 380` 行）；<br/>2. `ui/index.html`（2,397 行）拆分为 `index.html` + `styles/*.css` + `js/*.js`（原生 ESM，每文件 `<= 480` 行）；<br/>3. 同步更新 `run_ui_ux_tests.mjs` 静态服务 MIME 与多文件 IPC 扫描。 | `cargo clippy -D warnings` 退出码 `0`；`G26` 单文件行数 `<= 1,500` 达标；Chrome CDP 25/25 `PASS, WARN=0, FAIL=0` 且截图零视觉回归。 |
| **M3 · 首启硬件环境体检向导** | `DEBT-05` | 1. 新增 Rust 命令 `run_preflight_check` + `open_os_audio_settings`；<br/>2. 新增 `ui/js/preflight.js` 与顶部紧凑状态胶囊（全绿自动折叠、异常置顶并支持一键跳转/重检）；<br/>3. 验证「无麦权限不阻塞离线男女声试听」。 | 新增 `G28` 通过；三视口零溢出；macOS 打包实测通过。 |
| **M4 · 跨端实机闭环（Win / Linux）** | `DEBT-03` | 1. Windows 11 + RTX 5070 Ti 实机执行 `build_app_windows.ps1` + `03_export_trt_sm120.py` + `avb_host.exe --trt --benchmark 120`（验证 `P95 < 17 ms`）+ Path A 实听；<br/>2. 如需 Linux 实时麦克风，在 `cpp/src/linux_audio_bridge.cpp` 接入 `libpipewire-0.3`。 | Windows 实机 `hop=20 ms` 基准与 Path A 实听通过（需 Windows 物理机执行）。 |
