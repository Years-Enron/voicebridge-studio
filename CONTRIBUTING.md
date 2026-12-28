# Contributing to VoiceBridge Studio

欢迎参与 VoiceBridge Studio 开发。所有 PR 与重构请遵守以下工程规范与自动化门禁：

## 1. 仓库代码地图（快速定位）
- `cpp/`：C++20 实时音频侧车引擎 `avb_host`（CoreAudio / WASAPI / Linux PipeWire 预留、无锁 SPSC 队列、AnimeDSP、ONNX Runtime、TensorRT FP16）与跨平台单元测试 `cpp/tests/test_avb_core.cpp`。
- `src-tauri/src/`：Tauri v2 Rust 编排层（`state.rs`、`paths.rs`、`wav_utils.rs` 及 `commands/{audio,audition,voice_dna,training,preflight,system}.rs`）。
- `ui/`：零前端打包器原生 ES Modules（`index.html`、`styles/{tokens,layout,components}.css`、`js/{ipc,state,preflight,studio,voice_dna,routing,train,main}.js`）。
- `python/sota/`：离线 SOTA RVC v2 声学分析、Voice DNA 体检、目标四档路由、双端平行 DTW 768×768 特征对齐与自适应微调导出。
- `docs/`：三视角项目设计标准（`PROJECT_DESIGN_STANDARD.md`）、v2.0 设计文档套件（`docs/design/`）与免费签名说明（`FREE_SIGNING_AND_RELEASE.md`）。

## 2. 提交前本地必跑验证
```bash
# C++20 编译与 CTest 单元测试
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAVB_BUILD_TESTS=ON
cmake --build build --parallel && ctest --test-dir build --output-on-failure

# Rust 严格告警清零
(cd src-tauri && cargo clippy --all-targets -- -D warnings)

# macOS 全量 28 项量化发布门禁
bash tests/run_release_gate.sh
```

## 3. 代码可读性硬约束
- 单一前端或 Rust 源码文件不得超过 **1,500 行**（由门禁 `G26` 自动检查）；
- 新增 IPC 命令必须同步注册至 `src-tauri/src/lib.rs` 并在前端经 `safeInvoke()` 调用（由门禁 `G09` 检查）；
- 配置文件变更必须保持 `"schema_version": 2` 契约并通过 `test_avb_core` 校验（由门禁 `G27` 检查）。
