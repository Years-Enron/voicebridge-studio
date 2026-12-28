# VoiceBridge Studio — 三视角项目设计标准（产品经理 · 产品架构师 · 技术架构师）

> **版本**：`v1.0`  
> **适用范围**：VoiceBridge Studio 及同类跨平台实时音视频 / 端侧 AI 桌面工程的新需求立项、版本迭代与架构重构评审。  
> **配套自动化门禁**：[tests/RELEASE_QUALITY_STANDARD.md](../tests/RELEASE_QUALITY_STANDARD.md) 与 [tests/run_release_gate.sh](../tests/run_release_gate.sh)（代码合入与发版前的 24 项硬性自动化验收）。

---

## 0. 标准总纲：三角色职责边界与阶段门禁（Stage-Gate）

任何专业级复杂项目在失控前通常源于三类错位：**需求没定义清楚就画界面、领域状态没收敛就写代码、性能与故障边界没量化就谈上线**。本标准将项目设计拆解为三个严密衔接、互不越权的视角，并强制执行单向契约交接：

```mermaid
flowchart LR
  PM["1. 产品经理 (PM)<br/>Why / What / Success<br/>产出: PRD · JTBD · 非目标 · 指标红线"]
  PA["2. 产品架构师 (PA)<br/>Domain / IA / FSM<br/>产出: 领域模型 · 状态机 · 交互与边界态"]
  TA["3. 技术架构师 (TA)<br/>How / SLA / Contract / ADR<br/>产出: C4 拓扑 · 延迟预算 · 接口契约 · ADR"]
  DEV["4. 工程实现与 24 项发布门禁<br/>run_release_gate.sh (G01–G24)<br/>要求: FAIL=0 · WARN=0 · 实机验真"]

  PM -->|"准出签核: 场景/指标/非目标冻结"| PA
  PA -->|"准出签核: 领域对象/FSM/SSOT 冻结"| TA
  TA -->|"准出签核: 契约/SLA/ADR 冻结"| DEV
  DEV -.->|"实测数据反哺: 性能/声学/可用性偏差"| PM
```

### 三角色 RACI 权责边界矩阵

| 关键设计决策 | 产品经理 (PM) | 产品架构师 (PA) | 技术架构师 (TA) |
| :--- | :---: | :---: | :---: |
| 用户分层、核心场景、商业/体验北极星指标与 Non-Goals | **A / R** | C | I |
| 统一语言词典、领域实体关系、信息架构（IA）与页面拓扑 | C | **A / R** | C |
| 全量交互状态机（FSM）、降级流、跨页异常反馈、无障碍规约 | C | **A / R** | C |
| 进程/信任边界、实时音频与推理延迟 SLA、内存/线程安全模型 | I | C | **A / R** |
| 跨语言接口契约（JS↔Rust↔C++↔Python）、Schema 校验、打包隔离 | I | C | **A / R** |
| 架构决策记录（ADR）、零兼容演进与模块拆分阈值治理 | I | C | **A / R** |
| 发布前实听/实机验收与 24 项量化门禁签核 | **C (体验验收)** | **C (G16–G24)** | **A / R (G01–G15)** |

> **铁律**：下游有权驳回缺少量化验收标准或未定义边界态的上游文档；禁止跳过 PA/TA 契约评审直接堆砌代码。

---

## 一、产品经理（Product Manager）设计标准

**方法论依据**：Amazon Working Backwards（PR/FAQ）、JTBD（Jobs-to-be-Done）、ISO 9241-11 可用性三维度（有效性 / 效率 / 满意度）、HEART 指标框架。

### 强制交付标准件（PM-01 ~ PM-06）

| 编号 | 标准件 | 强制内容与量化红线 | VoiceBridge Studio 落地基准 |
| :--- | :--- | :--- | :--- |
| **PM-01** | **问题定义与反范围清单（Non-Goals）** | 必须先写清「为什么做」和「明确不做什么」，防止功能蔓延与历史包袱。 | 明确**不做**云端上传变声、不做依赖本地 HTTP 代理的脆弱架构、不保留任何旧兼容层脚本与配置。 |
| **PM-02** | **用户分层与 JTBD 任务矩阵** | 每类核心用户必须绑定「触发情境 → 期望结果 → 最大容忍摩擦」，按真实数据供给分层而非按技术栈分层。 | 锁定 4 类真实语料档位用户：① 零素材即时开黑（内置 12 音色 + 5 秒 Voice DNA 自适应）；② 10 秒短片段零样本克隆；③ 1 分钟短录音 Few-Shot 定制；④ 3–10 分钟高质量虚拟主播/配音全量微调。 |
| **PM-03** | **体验北极星与护栏指标（Metrics & Guardrails）** | 任何功能需求必须声明可测量的成功阈值与底线护栏，禁止使用「更自然、更快、更好用」等无法证伪的形容词。 | ① **TTFV（冷启动到首次听到变声）** `< 15 秒`（内置男女 48 kHz 预置语料 + ~0.9 ms `AnimeDSP` 开箱即响）；② **声学护栏**：基频误差 `<= 15 Hz`、削波 `== 0.00000`、跨性别自然度评分 `>= 80/100`；③ **实时护栏**：Windows RTX 5070 Ti `hop=20 ms` / macOS Apple Silicon SOTA `RTF < 0.80`。 |
| **PM-04** | **优先级分级与优雅降级矩阵** | 每个 P0 路径必须定义硬件/权限/素材缺失时的降级行为，杜绝空白页或晦涩报错。 | 无独立 GPU → 自动回退 `ONNX CPU FP32` 或 `AnimeDSP`；目标素材 `< 5 秒` → 明确提示不足并给出 15 秒提词器录制入口，不强行启动必然崩溃的训练任务。 |
| **PM-05** | **隐私、权限与合规边界** | 明确数据驻留位置、系统权限最小申请原则与风险告知。 | 100% 本地离线推理与训练，零语音外传；macOS 打包强制写入 `NSMicrophoneUsageDescription`；向外分发前需规划合成语音用途提示与知情边界。 |
| **PM-06** | **实听 / 实测验收方案** | 需求验收不能只看截图或日志，必须定义标准测试语料与 A/B 对照组。 | 固定使用 `assets/presets/preset_male_zh_48k.wav` 与 `preset_female_zh_48k.wav` 双基准，配合独立 RMVPE/RMS/削波指标与真人实听双验收。 |

### PM 评审驳回红线（命中任一条即退回）
- 需求文档没有明确列出 **Non-Goals（不做清单）**；
- 指标没有给出 **客观可复测数值** 与 **标准输入样本**；
- 未覆盖「首次安装、无权限、无显卡、素材过短」四类零态/负向场景。

---

## 二、产品架构师（Product Architect）设计标准

**方法论依据**：DDD（限界上下文与统一语言）、Harel 有限状态机（FSM）、OOUX（面向对象体验设计）、渐进式披露（Progressive Disclosure）、WCAG 2.1 AA。

### 强制交付标准件（PA-01 ~ PA-06）

#### PA-01：统一语言词典与核心领域模型（Ubiquitous Language）
全栈（UI 文案、配置文件、Rust 命令、C++ 结构体、Python 脚本、打包元数据）必须对同一领域概念使用**唯一命名**，严禁同物多词：

```mermaid
erDiagram
  VoiceProfile ||--|| InferenceEngine : "binds"
  VoiceProfile ||--o{ VoiceRole : "activates"
  VoiceDNA ||--o{ VoiceRole : "generates_7_custom_roles"
  VoiceDNA ||--o| SpeakerAlignment : "source_anchor"
  TargetCorpus ||--o| SpeakerAlignment : "target_anchor"
  TargetCorpus ||--|| AdaptiveTrainingPlan : "auto_routes_regime_A_to_D"
  SpeakerAlignment ||--o| InferenceEngine : "zero_ms_algebraic_fusion"
  AdaptiveTrainingPlan ||--o| InferenceEngine : "exports_onnx_or_trt"
```

- **核心领域对象定义**：
  1. `VoiceProfile`：平台级运行时配置档案（`voicebridge_mac.json` / `voicebridge_windows.json`），定义流式帧窗、调音、VAD、模型路径与声卡路由。
  2. `VoiceRole`：面向用户的声音角色单元（12 款内置全风格角色 + Voice DNA 动态生成的 7 款专属自然音色）。
  3. `VoiceDNA`：通过 15 秒 / 45 秒语音学提词器实测出的用户生理声纹画像（中心 F0、音域、16 阶 LPC 声道长度 VTL、HNR、底噪、VAD 建议门限）。
  4. `TargetCorpus`：导入的目标说话人语料体检结果与四档路由策略（`A: <5s 不足` / `B: 5–35s 零样本` / `C: 35s–3min 冻结 enc_p Few-Shot` / `D: >=3min 全量对抗微调`）。
  5. `SpeakerAlignment`：源→目标分位数 F0 映射与 768×768 平行 DTW 岭回归特征去泄漏适配器。
  6. `InferenceEngine`：统一契约下的三类运行时推理后端（`DSP-ANIME` / `ONNX` / `TRT-FP16`）。

#### PA-02：信息架构（IA）与渐进式披露规约
- **单页单一主任务（Single Primary Job）**：一级导航不超过 5 项，当前 4 个限界工作区职责严禁交叉：
  1. `声色工作台`（即时变声、12 音色网格、一键内置男女试听、核心调音推子）；
  2. `专属自然音色`（语音学提词器采集 → Voice DNA 生理体检 → 自动生成防失真音色）；
  3. `声卡路由与压测`（设备枚举、Path A 链路、推理引擎切换、真实硬件压测与自定义 WAV 试听）；
  4. `AI 角色训练工坊`（目标导入与四档自动路由 → 双端 DTW 对齐 → 自适应训练/融合导出）。
- **全局状态与局部状态分离**：左侧底部的控制坞（引擎状态灯、实测延迟/RTF、启停开关、常驻错误横幅）必须跨全部 4 个页面持久可见，禁止把跨页致命错误埋藏在单个隐藏页签内。
- **渐进式披露**：默认只暴露用户可直觉理解的语义推子（音高、共振峰、自然度、温暖度），底层算法参数（768 维岭回归、冻结层策略、VAD 滞回门限）默认由引擎按体检结果自动计算并允许专业用户覆写。

#### PA-03：核心有限状态机（FSM）与防呆守卫
所有涉及硬件或长耗时任务的功能，设计阶段必须先画出完整状态迁移表与**非法迁移守卫**：

```mermaid
stateDiagram-v2
  [*] --> STANDBY
  STANDBY --> STARTING : start_engine (锁定按钮防重入)
  STARTING --> LIVE : sidecar READY
  STARTING --> ERROR : 设备/模型失败 (常驻错误横幅)
  ERROR --> STANDBY : reset_error / 修改配置
  LIVE --> BYPASS : 原声对比开关 (音频不断流)
  BYPASS --> LIVE : 恢复变声
  LIVE --> STOPPING : stop_engine
  BYPASS --> STOPPING : stop_engine
  STOPPING --> STANDBY : 释放声卡句柄 + 重置遥测
```

- **强制守卫规则**：
  - `STANDBY` 状态下强制禁用 `原声对比 (Bypass)` 与 `重置状态 (Reset)`，杜绝静默无反馈点击；
  - `LIVE` 状态下切换底层引擎（如 `DSP → ONNX`）不得伪造已生效状态，必须诚实保留当前运行标签并明确引导「停止并重启」；
  - 压测、录音、训练、试听按钮执行期间强制加锁防重入，且异常退出时 `finally` 保证 100% 恢复可点击态。

#### PA-04：状态唯一真源（SSOT）与回填一致性
- 后端磁盘配置（`voicebridge_*.json`）为运行时唯一权威源，前端启动时必须单向读取并回填全部滑块、选中卡片与引擎标签；
- 试听/切换音色后，实时 F0 测算徽章必须随角色切换立即重置，杜绝展示上一角色的陈旧声学数据。

#### PA-05：多视口排版、视觉网格与无障碍硬规约
- **三视口零溢红线**：`940×680`（最小窗口）、`1180×820`（默认窗口）、`1440×900`（宽屏）全部零水平滚动溢出、零侧栏底部裁切；
- **网格均衡度**：卡片网格在全部标准视口下不得出现末行孤儿缺口（当前 12 张音色卡 `3×4 / 4×4×4`、5 张声纹 KPI 卡单行等宽）；
- **Retina 画质**：Canvas 波形按 `window.devicePixelRatio` 精确缩放物理像素；
- **WCAG 2.1 AA**：全部可见正文对比度 `>= 4.5:1`（大字/图标 `>= 3.0:1`）；
- **无障碍与桌面原生体验**：100% 表单控件绑定 `<label for>` 或 `aria-label`；桌面端全部路径输入框必须配备原生 OS 文件/目录选择器（`pick_path`）。

#### PA-06：零兼容层与显式 Schema 演进规则
- 内部重构采用「全量替换 + 门禁扫清旧引用」模式，禁止在产品界面与配置中叠加兼容补丁；
- 面向用户持久化保存的配置档案与模型元数据，设计上应包含显式 `schema_version`，不支持版本直接报错并引导重新生成，不做静默字段猜猜看。

---

## 三、技术架构师（Technical Architect）设计标准

**方法论依据**：ISO/IEC 25010、C4 Model、Real-Time Audio Safety（Ross Bencina 准则）、Google SRE 延迟/错误预算、ADR（Architecture Decision Records）。

### 强制交付标准件（TA-01 ~ TA-07）

#### TA-01：C4 容器拓扑与进程/信任边界
系统必须按「稳定性与实时性等级」实施硬进程隔离，杜绝把不可控运行时（WebView JS、Python GC）放入实时音频路径：

```mermaid
flowchart TB
  subgraph UI["WebView 沙箱进程 (CSP 严格收口)"]
    FE["ui/index.html<br/>纯静态资产 · 零本地 HTTP 端口"]
  end

  subgraph HOST["Tauri v2 Rust 编排进程 (src-tauri)"]
    IPC["20 个 #[tauri::command] 契约层"]
    SUP["Sidecar 守护 · 会话级临时文件隔离 · 可写 Workdir 路由"]
  end

  subgraph RT["C++20 avb_host 实时音频侧车 (独立 OS 进程)"]
    IO["OS Audio Bridge<br/>CoreAudio AUHAL / WASAPI / Linux 预留"]
    RB["无锁 SPSC RingBuffer (零堆分配)"]
    ENG["StreamingVoiceProcessor<br/>80Hz HPF → 滞回 VAD → DSP / ONNX / TRT → SOLA"]
  end

  subgraph ML["离线 Python SOTA 子进程 (按需启动 · 运行期零依赖)"]
    PY["Voice DNA · Target Curator · DTW Aligner · RVC v2 Trainer/Exporter"]
  end

  FE <-->|"Tauri 原生 IPC (safeInvoke)"| IPC
  IPC --> SUP
  SUP <-->|"stdin/stdout JSON 行协议 (--ipc)"| RT
  SUP -.->|"独立工作目录子进程"| ML
  IO <--> RB <--> ENG
```

#### TA-02：硬实时音频与推理延迟 SLA 预算
1. **音频回调线程绝对安全（Real-Time Audio Safety）**：CoreAudio/WASAPI 回调线程内严禁 `malloc/new`、互斥锁、文件/日志 IO 或任何阻塞调用，仅做固定 48 kHz / 10 ms 帧与无锁 `LockFreeRingBuffer` 交换。
2. **帧级延迟硬指标**：
   - `P95 < 0.85 × hop_ms` **且** `max_hop_ms < hop_ms`（严禁单帧越界导致音频缓冲欠载爆音）；
   - Windows 11 + RTX 5070 Ti（`sm_120` TensorRT FP16）：目标 `hop = 20 ms`，`avg < 12 ms`；
   - macOS Apple Silicon（全精度 SOTA RVC v2 ONNX）：锁定静态 240 ms 输入窗（`5280 + 5280 + 960 = 11520` 样本 = `audio_16k 3840`），`hop = 110 ms`，`RTF < 0.80`。
3. **数值精度红线**：任何 FP16/INT8 量化加速必须在真实男女声基准上通过 RMVPE 基频精度复测（偏差 `<= 15 Hz`），未经实测禁止默认开启隐式半精度（参见 ADR-003）。

#### TA-03：跨语言边界契约与防御性校验
| 边界 | 传输机制 | 强制校验标准 |
| :--- | :--- | :--- |
| `JS ↔ Rust` | `safeInvoke()` ↔ `#[tauri::command]` | 自动化脚本校验 100% 命令名匹配（`miss == 0` 且匹配数 `> 0`）；所有前端异步调用必须有统一 `try/catch` 兜底。 |
| `Rust ↔ C++ Sidecar` | CLI 参数 + `--ipc` JSON 行 | 跨语言数值上限同源对齐（如 `--record-sec` 上限 Rust/C++ 同为 `65s`）；逐参数 `Command::arg` 传参防 shell 注入。 |
| `Python ML ↔ C++ ONNX/TRT` | `onnx_meta.json` + 静态输入形状 | 导出后立刻校验输入维度、零 NaN/Inf、以及 768×768 适配器代数融合数值误差 `< 1e-4`（当前实测 `7.87e-06`）。 |
| `外部配置 / 文件 / 音频输入` | `config_loader.cpp` | 验证采样率（锁定 48 kHz）、`context >= hop`、非有限浮点拦截、缓冲区边界防越界。 |

#### TA-04：三端抽象与打包产物自包含红线
- **平台抽象边界**：操作系统差异严格收敛于最底层适配器（`coreaudio_bridge.cpp` / `wasapi_bridge.cpp` / `linux_audio_bridge.cpp` 与 `pick_path` OS 分支），上层 DSP 与流式调度 100% 平台无关。
- **只读安装目录安全**：打包后 `.app` / `Program Files` 视为只读；Rust 启动任何会写盘的侧车或 Python 子进程前，必须显式 `.current_dir(writable_workdir)` 指向用户可写工作区。
- **动态库与签名洁净度**：macOS `.app` 必须通过 `codesign --verify --deep --strict`，`otool -l` 严禁包含任何本机绝对路径 RPATH，仅允许 `@executable_path` 相对路径。
- **并发资源隔离**：试听/分析临时文件必须携带进程或会话唯一 ID，严禁固定文件名并发覆写。

#### TA-05：代码卫生、模块化复杂度阈值与安全红线
- **编译零警告红线**：C++20（`-std=c++20 -Wall -Wextra`）0 警告；Rust（`cargo clippy --all-targets -- -D warnings`）0 告警；Python 全量 `py_compile` 退出码 `0`。
- **单文件复杂度治理阈值**：
  - 任意单一源码文件超过 **`1,500` 行** 或承担超过 **`4` 个独立子域** 时，必须在架构评审中登记为模块化拆分债，严禁继续无限制堆叠；
  - 纯数学与信号处理逻辑（音高映射、SOLA、滤波、配置解析）必须保持无外部依赖纯函数形态，以便脱离硬件做毫秒级单元测试。
- **安全红线**：严格维护 Tauri CSP，禁止暴露本地未鉴权 HTTP 服务，禁止拼接外部路径字符串执行 shell。

#### TA-06：可观测性、故障恢复与测试金字塔
- **遥测基线**：运行期持续输出 `avg_hop_ms`、`p95_hop_ms`、`max_hop_ms`、`rtf`、`vad_skipped` 与输入/输出 dBFS；离线试听与评估输出真实 RMVPE 基频偏移与削波计数。
- **统一清理与 RAII**：所有音频设备句柄、文件句柄、子进程、ONNX/TRT Session 均采用 RAII 托管；初始化失败与正常关闭共用同一释放路径。
- **四层测试金字塔**（合并为单命令 [run_release_gate.sh](file:///Users/rudy/broadcast/tests/run_release_gate.sh)）：
  1. L1 单元测试：C++20 6 项核心单测 + Python 声学/路由/融合数值单测；
  2. L2 静态契约与编译门禁：C++ `-Wall -Wextra` + Rust `clippy -D warnings` + IPC 静态契约 + 零兼容扫描；
  3. L3 打包产物隔离集成测试：脱离源码目录在 `/tmp` 下实跑 `.app` 内 `avb_host` 与真实 48 kHz 音频闭环；
  4. L4 真实浏览器 E2E 与视觉审图：Chrome CDP 三视口 25 项功能/无障碍/WCAG 测试 + 人工目视 `G24`。

#### TA-07：架构决策记录（ADR）制度与本项目既定 ADR
重大架构取舍必须留存不可篡改的决策记录（含实测依据与回退成本）。VoiceBridge Studio 当前既定核心 ADR：

| ADR 编号 | 决策主题 | 最终决策 | 核心实测/工程依据 |
| :--- | :--- | :--- | :--- |
| **ADR-001** | 桌面端壳体与前后端通信 | 采用 **Tauri v2 + 独立 C++20 Sidecar**，放弃 Electron 与本地 HTTP 服务 | 原生 WebView 打包体积极小（37 MB `.app` / 12 MB `.dmg`），消除本地端口暴露与 Python 运行期依赖。 |
| **ADR-002** | 音频路径与 NVIDIA Broadcast 集成 | Windows 采用 **Path A 串联**（`Mic → Broadcast → VoiceBridge → VB-Cable`），锁定 48 kHz / 10 ms 帧 | 复刻 Broadcast 降噪优势且避免破坏性 Hook 私有驱动，确保跨游戏/OBS 通用兼容。 |
| **ADR-003** | macOS SOTA RVC v2 推理精度 | 体积 `> 45 MB` 的 SOTA 模型在 macOS 路由至 **FP32 精确 CPU 并行调度**（`4t\|\|4t` + `8t`） | 实测 Apple CoreML 隐式 FP16 会导致 `rmvpe.onnx` 男声基频坍缩至 `36.0 Hz`；FP32 并行实测精度正常且 `RTF ≈ 0.73–0.76`。 |
| **ADR-004** | 双端说话人特征去泄漏部署方式 | 将 768×768 岭回归矩阵 `(W, b)` **代数融合进 `enc_p.emb_phone`** | 运行期额外推理延迟严格为 `0.000 ms`，实测融合前后最大绝对数值误差仅 `7.87e-06`（`< 1e-4`）。 |
| **ADR-005** | 实时基准判定公式 | `p95_ms < hop_ms * 0.85 && max_ms < hop_ms` | 既硬性杜绝最坏单帧越界掉帧，又在 110 ms 步长下避免系统后台索引引起的 1–2 ms 调度抖动误报。 |

---

## 四、三视角联合评审对标：VoiceBridge Studio 现状健康度与已知架构债

按上述三视角标准对当前仓库（`/Users/rudy/broadcast`）进行诚实摸底，区分**已实测达标项**与**已识别待清偿设计债**：

### 已达标基线（已通过 `G01`–`G24` 实测验证）
- **PM 维度**：内置男女 48 kHz 预置语料 + ~0.9 ms DSP 开箱试听、15s/45s 语音学提词器、0s/10s/1min/10min 四档全覆盖、本地零上传架构均已落地并实听/实测达标。
- **PA 维度**：4 大核心工作区职责清晰、全局控制坞常驻错误可见、12 音色卡与 5 声纹指标卡全视口零孤儿、WCAG 2.1 AA 零缺陷、25/25 表单无障碍绑定、11 处原生 OS 路径选择器全覆盖。
- **TA 维度**：Tauri v2 + C++20 Sidecar 进程隔离、C++ `-Wall -Wextra` 0 警告、Rust `clippy -D warnings` 0 告警、26/26 IPC 契约命中、8 处可写工作目录全覆盖、macOS `.app` 严格签名与相对 RPATH 全部达标。

### 已识别的 5 项设计债（下一阶段按标准优先治理）

| 债项编号 | 所属视角 | 真实观测事实（来自当前仓库实测） | 建议治理方案与验收标准 |
| :--- | :---: | :--- | :--- |
| **DEBT-01** | **PA-01**（统一语言） | `src-tauri/tauri.conf.json` 中 `productName` 为 `AnimeVoiceBridge`、`identifier` 为 `com.animevoicebridge.studio`，而 UI 与 README 已升级为全风格 `VoiceBridge Studio`。 | 统一桌面应用显示名、Bundle ID、图标与菜单栏文案为 `VoiceBridge Studio`（按零兼容策略一次性迁移并同步构建脚本）。 |
| **DEBT-02** | **TA-05**（模块化阈值） | `ui/index.html` 已达 **`2,397` 行**，`src-tauri/src/lib.rs` 已达 **`1,616` 行**，双双超过 `1,500` 行单文件复杂度红线。 | 前端拆分为 `ui/styles/` + `ui/js/{state,studio,dna,routing,train}.js`（保持零构建步骤原生 ES Modules）；Rust 拆分为 `src-tauri/src/{commands,sidecar,jobs,voice_dna,paths}.rs`。 |
| **DEBT-03** | **PM-06 / TA-04**（跨端实机闭环） | Windows 11 + RTX 5070 Ti（`sm_120` TensorRT FP16）脚本与代码已编写但**未在 Windows 实机编译运行**；Linux `cpp/src/linux_audio_bridge.cpp` 仍为预留桩。 | 在 Windows 11 + RTX 5070 Ti 实机跑通 `build_app_windows.ps1` + `hop=20 ms` 实时基准与 Path A 串联；Linux 按需补齐 PipeWire/ALSA 真实回调实现。 |
| **DEBT-04** | **PA-06 / TA-03**（Schema 版本化） | `configs/voicebridge_*.json` 与 `onnx_meta.json` 尚未写入显式 `schema_version` 字段。 | 新增 `"schema_version": 1` 并在 `config_loader.cpp` / `export_rvc_v2_onnx.py` 中强校验版本兼容性。 |
| **DEBT-05** | **PM-04 / PA-03**（首启硬件自检向导） | macOS 首次拒授麦克风权限或 Windows 未安装 VB-Cable / NVIDIA Broadcast 时，目前仅依赖错误横幅提示，缺少引导修复入口。 | 增加首次启动「环境体检卡片」（一键检测权限/虚拟声卡/底座权重并给出直达修复按钮）。 |

---

## 五、新需求 / 新版本三方联合准入检查表（每次立项必填）

在写第一行代码之前，必须完成以下 **9 项硬核勾选**（缺任一项禁止进入编码）：

1. **[PM]** 写明了目标用户档位、TTFV/声学/延迟量化目标及明确 **Non-Goals**？
2. **[PM]** 定义了无 GPU / 无权限 / 素材不足时的降级体验与可复测标准语料？
3. **[PA]** 所有新名词已并入统一语言词典，未引入与现有实体冲突的同义词？
4. **[PA]** 已画出完整有限状态机（含加载、取消、并发防重入、错误回落与跨页提示）？
5. **[PA]** 已明确新状态在配置/前端/后端的唯一真源（SSOT）与三视口/WCAG/无障碍约束？
6. **[TA]** 已确认不破坏音频回调无锁安全、不引入隐式精度降级、且延迟预算满足 `P95 < 0.85×hop` & `max < hop`？
7. **[TA]** 已定义跨语言接口 Schema、参数边界校验、只读安装目录可写工作区与临时文件并发隔离？
8. **[TA]** 重大架构变更已补充 ADR，且不会导致单文件失控膨胀（超过 1,500 行需先拆分）？
9. **[QA/Gate]** 新功能对应的自动化检查已纳入 [tests/run_release_gate.sh](file:///Users/rudy/broadcast/tests/run_release_gate.sh) 或 [tests/run_ui_ux_tests.mjs](file:///Users/rudy/broadcast/tests/run_ui_ux_tests.mjs)？
