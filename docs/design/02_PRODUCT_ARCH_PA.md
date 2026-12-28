# VoiceBridge Studio v2.0 — 产品架构与交互契约文档（产品架构师视角 · PA）

> **依据标准**：[PROJECT_DESIGN_STANDARD.md](../PROJECT_DESIGN_STANDARD.md)（`PA-01` ~ `PA-06`）  
> **上游输入**：[01_PRD_PM.md](./01_PRD_PM.md)  
> **核心目标**：冻结 v2.0 统一语言词典、领域模型、信息架构（IA）、4 套完整有限状态机（FSM）、唯一真源（SSOT）与首启环境体检交互契约，系统清偿 `DEBT-01`（品牌统一）、`DEBT-04`（Schema 版本）与 `DEBT-05`（首启硬件自检）。

---

## 1. 统一语言词典与品牌收口（PA-01 · 清偿 DEBT-01）

### 全栈唯一品牌与标识符契约
v1.0 中存在 `AnimeVoiceBridge` 与 `VoiceBridge Studio` 混用问题，v2.0 强制按零兼容原则统一如下：

| 层次 | v1.0 遗留命名（v2.0 废止） | v2.0 全栈唯一标准命名 | 影响位置 |
| :--- | :--- | :--- | :--- |
| 面向用户产品名 | `AnimeVoiceBridge` / `VoiceBridge` 混用 | **`VoiceBridge Studio`** | UI 侧栏标题、窗口标题、托盘菜单、README |
| macOS / Win 包名 | `AnimeVoiceBridge.app` / `AnimeVoiceBridge_1.0.0_*.dmg` | **`VoiceBridgeStudio.app`** / `VoiceBridgeStudio_2.0.0_*.dmg` | `tauri.conf.json`、`scripts/build_app_*.sh/.ps1`、`run_release_gate.sh` |
| 应用 Bundle ID | `com.animevoicebridge.studio` | **`com.voicebridge.studio`** | `src-tauri/tauri.conf.json` |
| CMake 工程名 | `project(AnimeVoiceBridge)` | **`project(VoiceBridgeStudio)`** | `CMakeLists.txt`（保持核心侧车名 `avb_host` 与 C++ 命名空间 `avb::` 作为内部引擎缩写） |
| 引擎后端显示标签 | 仅代码侧统一 | **`DSP` / `ONNX` / `TRT-FP16` / `BYPASS`** | 控制坞角标、路由页引擎卡、基准输出四处完全一致 |

### 6 大核心领域实体关系（Domain Model）

```mermaid
classDiagram
  class VoiceProfile {
    +int schema_version = 2
    +string profile_name
    +StreamingWindow streaming
    +VoiceTuning tuning
    +VadGateConfig vad
    +ModelBundle models
    +AudioRouting routing
  }
  class VoiceRole {
    +string id
    +string name
    +RoleCategory category
    +float pitch_st
    +float formant_st
    +string source_origin "builtin | voice_dna | trained"
  }
  class VoiceDNA {
    +int schema_version = 2
    +string voice_class
    +float f0_median_hz
    +float vtl_cm
    +float hnr_db
    +float recommended_vad_open_dbfs
    +VoiceRole[7] custom_roles
  }
  class TargetCorpus {
    +float effective_clean_sec
    +float mean_snr_db
    +float phonetic_diversity_score
    +Regime regime "A_insufficient | B_zeroshot | C_fewshot | D_fulltune"
    +string golden_ref_wav
  }
  class SpeakerAlignment {
    +string mode "non_parallel_whitening | parallel_dtw_ridge_768"
    +float val_cosine_gain
    +string adapter_pt
    +VoiceTuning calibrated_tuning
  }
  class PreflightReport {
    +string os "macos | windows | linux"
    +CheckItem audio_capture
    +CheckItem audio_render
    +CheckItem virtual_cable
    +CheckItem sota_models
    +CheckItem gpu_accel
    +bool can_go_live
    +bool can_audition_offline
  }

  VoiceProfile --> VoiceRole : 激活当前调音
  VoiceDNA --> VoiceRole : 生成 7 款防失真音色
  VoiceDNA --> SpeakerAlignment : 源说话人锚点
  TargetCorpus --> SpeakerAlignment : 目标说话人锚点
  PreflightReport ..> VoiceProfile : 诊断并建议修复
```

---

## 2. 信息架构（IA）与渐进式披露（PA-02）

### 页面拓扑（4 个主工作区 + 1 个全局常驻控制坞 + 1 个可折叠首启自检抽屉）

```
VoiceBridge Studio (Window min 940×680 | default 1180×820 | wide 1440×900)
├── [全局左侧栏 · 236px 固定]
│   ├── 品牌头部：VoiceBridge Studio + v2.0 标识
│   ├── 一级导航（4 项，每页严格单一主任务）
│   │   ├── 1. 声色工作台        (即时选角 · 内置男女声 A/B 试听 · 核心推子)
│   │   ├── 2. 专属自然音色      (15s/45s 提词器 · Voice DNA 体检 · 7 款定制音色)
│   │   ├── 3. 声卡路由与压测    (设备路由 · 引擎选择 · 环境自检 · 实时基准压测)
│   │   └── 4. AI 角色训练工坊   (目标导入四档路由 · 双端 DTW 对齐 · 自适应微调导出)
│   └── 全局常驻控制坞 (Always-On Live Dock)
│       ├── 运行状态灯 + 当前真实生效引擎标签 (DSP / ONNX / TRT-FP16)
│       ├── 实时延迟 (ms) + 实时率 (RTF) 遥测卡
│       ├── 主操作按钮：启动实时麦克风 / 停止实时麦克风
│       ├── 辅助按钮：原声对比 (Bypass) | 重置状态 (Reset)
│       └── 常驻错误横幅 (跨任意页面始终可见，不被切页吞没)
└── [主工作区 · 自适应流式容器]
    ├── [条件浮层] 首启 / 异常环境体检条 (DEBT-05：全绿自动收起，存在阻塞项则置顶提示并支持一键重检)
    └── 当前激活页面内容区 (严格零水平溢出)
```

### 渐进式披露分层规则
- **L1 默认首屏层（小白零门槛）**：一键试听男/女样本、12 张音色卡、音高/共振峰核心推子、15 秒提词器录制、四档自动路由结果摘要。
- **L2 进阶调优层（折叠或次级区）**：`protect_voiceless`、`f0_variance_scale`、VAD 滞回门限、45 秒全特征扩展稿、平行 DTW 768 维开关、TensorRT `sm_120` 导出参数。
- **L3 工程诊断层（路由页 & 折叠日志）**：原始 `avb_host` 基准日志、Python 训练实时终端输出、设备枚举原始 JSON 与声学体检明细。

---

## 3. 全系统 4 套有限状态机与防呆守卫（PA-03）

### FSM-1：实时音频引擎会话状态机
- 状态集合：`STANDBY` | `STARTING` | `LIVE` | `BYPASS` | `STOPPING` | `ERROR`
- **硬性守卫**：
  1. `STANDBY` / `ERROR` 下禁用 `原声对比` 与 `重置状态`（防止无效 IPC）；
  2. `LIVE` / `BYPASS` 下点击路由页切换引擎只更新「待生效选择」并弹出明确 Toast：`已选择 <X>，请点击左侧「停止并重启」生效`，绝不谎报已切换；
  3. 任一 `STARTING` 失败必须把具体原因写入左侧常驻错误横幅并回落至 `ERROR`（允许重新配置后再次 `start_engine`）。

### FSM-2：首启与硬件环境自检状态机（DEBT-05 新增）

```mermaid
stateDiagram-v2
  [*] --> SCANNING : 应用启动 / 点击「重新体检」
  SCANNING --> ALL_GREEN : 捕获+渲染+至少1套引擎就绪
  SCANNING --> PARTIAL_WARN : 离线可试听，但虚拟声卡/SOTA底座缺失
  SCANNING --> LIVE_BLOCKED : 麦克风无权限或无可用音频输入
  PARTIAL_WARN --> SCANNING : 用户点一键拉取底座 / 重新扫描
  LIVE_BLOCKED --> SCANNING : 用户授权系统权限后点击重试
  ALL_GREEN --> COLLAPSED : 自动收起为顶部绿色小徽章（不占首屏）
```

- **核心体验约束**：即使处于 `LIVE_BLOCKED`（例如 macOS 尚未授麦克风权限），也**绝不阻塞**「声色工作台」的内置男女声试听与「AI 训练工坊」的离线处理，只把阻塞状态精确收敛到实时麦克风按钮与自检卡上。

### FSM-3：Voice DNA 采样与建模状态机
- `IDLE → RECORDING(15s/45s 进度条 + 锁定按钮) → ANALYZING(RMVPE+LPC) → READY(展示 5 KPI + 7 定制音色) | ERROR(恢复按钮并提示重录)`
- 若用户点击「用内置男/女声样本生成」，直接跳过 `RECORDING` 进入 `ANALYZING`，保证无麦环境也可体验完整链路。

### FSM-4：目标音色四档路由与训练任务状态机
- Step 1 目标质检：`EMPTY → CURATING → REGIME_A(锁定训练，引导补录) | REGIME_B(推荐零样本) | REGIME_C(推荐 Few-Shot 冻结 enc_p) | REGIME_D(推荐全量微调)`
- Step 3 异步任务：`IDLE → RUNNING(每 500 ms 拉取日志，仅运行期轮询，空闲态 0 轮询) → SUCCEEDED(自动回填配置并提示试听) | FAILED(保留完整错误栈并解锁按钮) | CANCELLED`

---

## 4. 状态唯一真源（SSOT）与同步规则（PA-04）

| 状态类别 | 唯一真源（SSOT） | 持久化文件 | 同步方向与一致性规则 |
| :--- | :--- | :--- | :--- |
| 运行时配置（调音/VAD/模型/设备） | Rust 后端管理的配置文件 | `<workdir>/voicebridge_user_config.json` | 启动时 `get_status` 单向灌入前端；前端滑块经 25 ms 防抖发 `tune_engine`（运行期热调），点击保存写入磁盘 `save_config` |
| 个人声纹档案 | Rust/Python 写入的 JSON | `<workdir>/voice_dna/user_voice_dna.json` | 启动时 `get_saved_voice_dna` 自动恢复 5 KPI 与 7 定制角色，跨重启不丢失 |
| 实时引擎状态与遥测 | `avb_host --ipc` stdout 事件流 | 内存态（不落盘） | Rust 监听子进程推送 Tauri 事件 `avb://telemetry`，前端严禁本地伪造延迟或运行态 |
| 当前音色实测 F0 徽章 | 最近一次针对**当前选中角色**的试听结果 | 内存态 | 切换任意音色卡片瞬间清零重置为「点击试听查看真实 F0 偏移」，杜绝跨角色数据错配 |

---

## 5. 视觉网格、多视口与无障碍硬规约（PA-05）

1. **三视口零溢硬红线**：在 `940×680`、`1180×820`、`1440×900` 三个基准视口下，4 个页面全部满足 `scrollWidth <= clientWidth`，左侧栏不出现垂直溢剪。
2. **网格零孤儿规约**：
   - 声色工作台 12 张音色卡：`940px` 为 `3×4`，`1180px`/`1440px` 为 `4×3`；
   - Voice DNA 5 张生理指标卡：`> 1020px` 为单行 `5` 列等宽，`<= 1020px` 自适应折行；
   - 首启自检卡片：横排紧凑状态胶囊（默认全绿折叠），绝不把工作台首屏核心内容挤出视口。
3. **无障碍与桌面原生体验**：
   - 全部可见文本符合 **WCAG 2.1 AA**（正文 `>= 4.5:1`，大字/按钮 `>= 3.0:1`）；
   - 100% 表单控件具备 `<label for>` 或 `aria-label` 关联；
   - 全部本地路径输入框必须配齐 `.path-row` 原生 OS 文件/目录选择器（`pick_path`）。
4. **Retina 高分屏画质**：波形 Canvas 必须按 `devicePixelRatio` 同步物理宽高。

---

## 6. 零兼容层与显式 Schema 版本演进规约（PA-06 · 清偿 DEBT-04）

- 所有持久化 JSON（`voicebridge_mac.json`、`voicebridge_windows.json`、`onnx_meta.json`、`user_voice_dna.json`）在 v2.0 统一写入 `"schema_version": 2`；
- 加载时若缺失 `schema_version` 或版本不等于 `2`，后端明确返回结构化错误并提示一键重置默认配置（严禁静默按旧字段猜测）；
- 代码仓库禁止保留已废止的品牌名、旧脚本路径或死代码，由门禁 `G01` 持续守护。
