# VoiceBridge Studio v2.0 — 发布质量门禁标准（28 项量化硬标准）

本标准作为每次迭代与发版前的自动化复核基准。**验收条件：28/28 项全部 `PASS`、`FAIL = 0`、`WARN = 0`**，由 [tests/run_release_gate.sh](file:///Users/rudy/broadcast/tests/run_release_gate.sh) 自动逐项判定并输出真实退出码。

---

## 一、零兼容层与打包纯净度（G01–G03）

| 门禁 | 指标 | 量化合格线 |
| :--- | :--- | :--- |
| **G01** | 全仓库旧兼容引用清零 | 源码与文档中 `anime_girl_ / 01_prepare / 02_train_ / 03_export_onnx / import_rvc_pth / sota_rvc_mac / streaming_vc` 匹配数 `== 0` |
| **G02** | macOS `.app` 签名与纯净度 | `codesign --verify --deep --strict` 退出码 `0`；`otool -l` 仅含 `@executable_path` 相对 RPATH；`.app/Contents/Resources/` 含全部新模块且无任何旧残留 |
| **G03** | 三端构建脚本完整性 | 全部 `scripts/*.sh` 通过 `bash -n`；全部 `.sh` 与 `.ps1` 无过时路径引用 |

## 二、C++20 实时引擎与编译洁净度（G04–G07）

| 门禁 | 指标 | 量化合格线 |
| :--- | :--- | :--- |
| **G04** | C++20 严格警告清零 | `clang++ -std=c++20 -Wall -Wextra -fsyntax-only` 对全部 macOS 核心 `.cpp` 零警告、零错误 |
| **G05** | C++20 核心单元测试 | 6 大测试组（ConfigLoader / 100k 无锁队列 / VAD / PitchMapper / SOLA / Streaming）全部 `PASS`（退出码 `0`） |
| **G06** | 打包侧车独立运行 | 脱离仓库根目录（`/tmp`）运行打包 `.app` 内 `avb_host`：`--list-devices --json`、`--dsp-anime`（`RTF < 0.10`）、`--onnx`（`P95 < 0.85 × hop_ms`、`max_hop_ms < hop_ms`、`RTF < 0.80`）全部成功 |
| **G07** | 跨语言参数边界与工作目录 | C++ `--record-sec` 上限 `>= 60s` 与 Rust 对齐；`lib.rs` 中全部 `Command::new(&bin)` / `Command::new(&py)`（除只读 `--list-devices`）均显式设置 `.current_dir(...)` |

## 三、Rust / Tauri v2 后端与契约安全（G08–G10）

| 门禁 | 指标 | 量化合格线 |
| :--- | :--- | :--- |
| **G08** | Rust 编译与 Clippy 洁净 | `cargo check` 与 `cargo clippy -- -D warnings` 退出码 `0` |
| **G09** | Rust ↔ JS IPC 契约 100% 闭环 | 前端全部 `safeInvoke()` 命中已注册 `#[tauri::command]`，且无拼写错漏或未处理拒绝 |
| **G10** | 桌面端原生文件/目录选择器 | 提供跨平台原生 `pick_path` 命令并在 Tab 2 / Tab 3 所有路径输入项配置「浏览...」按钮 |

## 四、SOTA Python ML 与声学真值验证（G11–G15）

| 门禁 | 指标 | 量化合格线 |
| :--- | :--- | :--- |
| **G11** | Python 全量语法编译 | 仓库全部 `.py` 文件 `py_compile` 退出码 `0` |
| **G12** | Voice DNA 男女双样本物理自适应 | 男声与女声分别测出差异化 VTL，生成「自然真女声」均收敛至 `210–225 Hz` 且移调方向相反（男升女降） |
| **G13** | 目标四档路由与平行 DTW 代数融合 | `<5s → insufficient`、`10s → regime_B_zeroshot`、`46s → regime_C_fewshot`；768×768 融合误差 `< 1e-4` |
| **G14** | SOTA RVC v2 真实音频闭环 | C++20 `avb_host --onnx` 转换 48 kHz 预置人声经独立 RMVPE 测得基频误差 `<= 15 Hz`、削波 `== 0.00000`、`RTF < 0.75` |
| **G15** | Few-Shot / Full-Tune 参数组完整性 | `fulltune` 优化器参数组交集 `== 0`、未覆盖参数 `== 0` |

## 五、UI / UX / 无障碍 / 视觉对比度（G16–G21）

| 门禁 | 指标 | 量化合格线 |
| :--- | :--- | :--- |
| **G16** | Chrome CDP 自动化全绿 | `tests/run_ui_ux_tests.mjs` 输出 **`FAIL = 0` 且 `WARN = 0`** |
| **G17** | WCAG 2.1 AA 对比度全达标 | 全部 4 个页面所有可见正文/小字 `>= 4.5:1`，大字/加粗 `>= 3.0:1` |
| **G18** | 多视口响应式与网格均衡 | `940×680` / `1180×820` / `1440×900` 均无水平溢出、无侧栏裁切、12 张声色卡在 3/4/6 列均零末行孤儿缺口 |
| **G19** | 波形与浮层零遮挡 | 波形状态栏与 Canvas 零重叠、单行截断、Retina DPR=2 像素严格匹配 |
| **G20** | 无障碍 100% 达标 | 全部 `.voice-card` 支持键盘 Tab+Enter/Space；CSS 含 `:focus-visible`；100% 表单控件绑定 `<label for>` 或 `aria-label` |
| **G21** | 竞态锁与状态诚实性 | 试听/压测/启停引擎全防重入加锁；运行中切换引擎给提示不撒谎；跨页启动报错在常驻侧栏可见 |

## 六、运行稳定性与零空转（G22–G24）

| 门禁 | 指标 | 量化合格线 |
| :--- | :--- | :--- |
| **G22** | 零运行时异常 | 完整交互 + 故障注入测试后 `console.error == 0`、`unhandledExceptions == 0` |
| **G23** | 空闲态零多余轮询 | 无后台任务时 3.3 秒内 `get_job_status` 调用次数 `== 0` |
| **G24** | 一键门禁可复现性 | `./tests/run_release_gate.sh` 单命令串联上述全部门禁，24/24 全过方返回 `exit code 0` |

## 七、v2.0 架构治理与首启体验扩展门禁（G25–G28）

| 门禁 | 指标 | 量化合格线 |
| :--- | :--- | :--- |
| **G25** | 品牌标识全栈统一 | 源码、配置与构建脚本中旧品牌名匹配数 `== 0`，统一产出 `VoiceBridgeStudio.app` / `com.voicebridge.studio` |
| **G26** | 模块化单文件复杂度红线 | `ui/` 与 `src-tauri/src/` 全部源码文件行数 `<= 1,500` 行，零前端打包器原生 ES Modules 运行 |
| **G27** | `schema_version: 2` 强契约 | 全量配置与 ONNX 元数据携带 `"schema_version": 2`，且 C++ 单元测试实证缺失或旧版本号被明确拒绝 |
| **G28** | 首启硬件体检三态与非阻塞守卫 | Chrome CDP 实测 `all_green` 自动折叠、`live_blocked` 自动展开并提供权限修复入口且不阻塞离线试听 |
