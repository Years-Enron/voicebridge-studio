#!/usr/bin/env bash
# VoiceBridge Studio v2.0 — Master 28-Gate Automated Release Verification Runner
# Exits 0 ONLY when ALL automated gates pass with 0 FAIL and 0 WARN.
set -u

ROOT="/Users/rudy/broadcast"
PY="$ROOT/.venv/bin/python"
APP="$ROOT/src-tauri/target/release/bundle/macos/VoiceBridgeStudio.app"
HOST_APP="$APP/Contents/MacOS/avb_host"
PASS_N=0
FAIL_N=0

gate() {
  local id="$1" desc="$2" ok="$3" detail="$4"
  if [ "$ok" = "1" ]; then
    echo "[PASS] $id | $desc — $detail"
    PASS_N=$((PASS_N + 1))
  else
    echo "[FAIL] $id | $desc — $detail"
    FAIL_N=$((FAIL_N + 1))
  fi
}

echo "================================================================="
echo "  VoiceBridge Studio v2.0 — 28-Gate Automated Release Audit"
echo "================================================================="

# G01: Zero legacy compatibility references
STALE=$(grep -rnE --exclude-dir=target --exclude-dir=binaries --exclude-dir=.venv --exclude-dir=node_modules --exclude-dir=build --exclude-dir=third_party --exclude-dir=models --exclude-dir=tests \
  "anime_girl_|01_prepare|02_train_|03_export_onnx|import_rvc_pth|sota_rvc_mac|streaming_vc|anime_onnx|anime_sm120" \
  "$ROOT" 2>/dev/null || true)
STALE_CNT=$(printf '%s' "$STALE" | grep -c . || true)
gate "G01" "零旧兼容引用扫描" "$([ "$STALE_CNT" -eq 0 ] && echo 1 || echo 0)" "matches=$STALE_CNT"

# G02: Signed .app bundle purity & clean RPATH
CS_OK=0; codesign --verify --deep --strict "$APP" >/dev/null 2>&1 && CS_OK=1
RPATH_BAD=$(otool -l "$HOST_APP" 2>/dev/null | grep -A2 LC_RPATH | grep -c "/Users/" || true)
RES_OK=0
[ -f "$APP/Contents/Resources/configs/voicebridge_mac.json" ] && \
[ -f "$APP/Contents/Resources/python/sota/phonetic_prompts.json" ] && \
[ -f "$APP/Contents/Resources/python/sota/target_curator.py" ] && \
[ -f "$APP/Contents/Resources/python/sota/source_target_aligner.py" ] && \
[ -f "$APP/Contents/Resources/python/sota/train_rvc_v2_adaptive.py" ] && \
[ ! -f "$APP/Contents/Resources/configs/anime_girl_mac.json" ] && RES_OK=1
gate "G02" "macOS .app 签名、RPATH 与资源纯净度" "$([ "$CS_OK" -eq 1 ] && [ "$RPATH_BAD" -eq 0 ] && [ "$RES_OK" -eq 1 ] && echo 1 || echo 0)" "codesign=$CS_OK dev_rpath=$RPATH_BAD res_ok=$RES_OK"

# G03: Cross-platform scripts syntax & zero stale paths
SH_OK=1
for f in "$ROOT"/scripts/*.sh; do bash -n "$f" >/dev/null 2>&1 || SH_OK=0; done
PS_STALE=$(grep -rnE "anime_girl_|01_prepare|02_train_|03_export_onnx|sota_rvc_mac" "$ROOT/scripts" 2>/dev/null | grep -c . || true)
gate "G03" "三端构建脚本语法与路径洁净" "$([ "$SH_OK" -eq 1 ] && [ "$PS_STALE" -eq 0 ] && echo 1 || echo 0)" "bash_n=$SH_OK script_stale=$PS_STALE"

# G04: C++20 -Wall -Wextra zero warnings
CPP_WARN=$(clang++ -std=c++20 -Wall -Wextra -fsyntax-only -I"$ROOT/cpp/include" \
  -DAVB_ENABLE_ONNXRUNTIME=1 -I"$ROOT/third_party/onnxruntime/include" \
  "$ROOT/cpp/src/config_loader.cpp" \
  "$ROOT/cpp/src/dsp_pipeline.cpp" \
  "$ROOT/cpp/src/anime_dsp_engine.cpp" \
  "$ROOT/cpp/src/streaming_processor.cpp" \
  "$ROOT/cpp/src/onnx_voice_engine.cpp" \
  "$ROOT/cpp/src/coreaudio_bridge.cpp" \
  "$ROOT/cpp/src/main.cpp" 2>&1)
CPP_EC=$?
CPP_WARN_LINES=$(printf '%s' "$CPP_WARN" | grep -c "warning:" || true)
gate "G04" "C++20 -Wall -Wextra 零警告编译检查" "$([ "$CPP_EC" -eq 0 ] && [ "$CPP_WARN_LINES" -eq 0 ] && echo 1 || echo 0)" "exit=$CPP_EC warnings=$CPP_WARN_LINES"

# G05: C++20 unit test suite (CTest target built inside repo build/test_avb_core)
CPP_TEST_BIN="$ROOT/build/test_avb_core"
CPP_TEST_OK=0
if [ -x "$CPP_TEST_BIN" ]; then
  "$CPP_TEST_BIN" >/dev/null 2>&1 && CPP_TEST_OK=1
fi
gate "G05" "C++20 六项核心单元测试 (CTest)" "$CPP_TEST_OK" "binary=$CPP_TEST_BIN"

# G06: Packaged .app standalone sidecar test (DSP + ONNX + Windows config validation)
PACK_DSP=0; (cd /tmp && "$HOST_APP" --config "$APP/Contents/Resources/configs/voicebridge_mac.json" --dsp-anime --benchmark 15 >/dev/null 2>&1) && PACK_DSP=1
PACK_WIN=0; (cd /tmp && "$HOST_APP" --config "$APP/Contents/Resources/configs/voicebridge_windows.json" --dsp-anime --benchmark 15 >/dev/null 2>&1) && PACK_WIN=1
cp "$ROOT/configs/voicebridge_mac.json" /tmp/avb_tests/gate_user_cfg.json
PACK_ONNX_OUT=$(cd "$ROOT" && "$HOST_APP" --config /tmp/avb_tests/gate_user_cfg.json --onnx --benchmark 15 2>&1)
PACK_ONNX=$?
PACK_RTF=$(echo "$PACK_ONNX_OUT" | grep -oE 'rtf=[0-9.]+' | head -n1)
gate "G06" "打包侧车独立运行 (mac/win 配置 + SOTA ONNX)" "$([ "$PACK_DSP" -eq 1 ] && [ "$PACK_WIN" -eq 1 ] && [ "$PACK_ONNX" -eq 0 ] && echo 1 || echo 0)" "dsp=$PACK_DSP win_cfg=$PACK_WIN onnx_exit=$PACK_ONNX $PACK_RTF"

# G07: C++ record-sec bounds & modular Rust current_dir coverage
CWD_CNT=$(grep -rn "current_dir(" "$ROOT/src-tauri/src" 2>/dev/null | grep -c . || true)
REC_CAP=$(grep -c "65.0f" "$ROOT/cpp/src/main.cpp" || true)
gate "G07" "跨语言时长上限与工作目录全覆盖" "$([ "$CWD_CNT" -ge 8 ] && [ "$REC_CAP" -ge 1 ] && echo 1 || echo 0)" "current_dir_sites=$CWD_CNT cpp_rec_65s=$REC_CAP"

# G08: Rust cargo clippy -D warnings
CLIPPY_OUT=$(cd "$ROOT/src-tauri" && PATH="/opt/homebrew/opt/rustup/bin:$PATH" cargo clippy --all-targets -- -D warnings 2>&1)
CLIPPY_EC=$?
gate "G08" "Rust cargo clippy -D warnings 零告警" "$([ "$CLIPPY_EC" -eq 0 ] && echo 1 || echo 0)" "exit=$CLIPPY_EC"

# G09 + G10: Rust<->JS multi-file IPC parity + native pick_path picker
IPC_OUT=$("$PY" - << 'PYEOF'
import re
from pathlib import Path
root = Path("/Users/rudy/broadcast")
rust_lib = (root / "src-tauri/src/lib.rs").read_text()
ui_texts = [ (root / "ui/index.html").read_text() ] + [ p.read_text() for p in sorted((root / "ui/js").glob("*.js")) ]
ui_all = "\n".join(ui_texts)
m = re.search(r"tauri::generate_handler!\[([\s\S]*?)\]", rust_lib)
cmds = set(s.strip().split("::")[-1] for s in m.group(1).split(",") if s.strip())
calls = re.findall(r"(?:safeInvoke|invoke)\(\s*[\"']([a-zA-Z0-9_]+)[\"']", ui_all)
miss = [c for c in calls if c not in cmds]
has_picker = ("pick_path" in cmds) and ("pickPathFor(" in ui_all)
print(f"cmds={len(cmds)} calls={len(calls)} miss={len(miss)} picker={int(has_picker)}")
PYEOF
)
IPC_MISS=$(echo "$IPC_OUT" | sed -n 's/.*miss=\([0-9]*\).*/\1/p')
IPC_CALLS=$(echo "$IPC_OUT" | sed -n 's/.*calls=\([0-9]*\).*/\1/p')
HAS_PICKER=$(echo "$IPC_OUT" | sed -n 's/.*picker=\([0-9]*\).*/\1/p')
gate "G09" "Rust↔JS 多文件 IPC 命令契约 100% 匹配" "$([ "$IPC_MISS" = "0" ] && [ "${IPC_CALLS:-0}" -gt 0 ] && echo 1 || echo 0)" "$IPC_OUT"
gate "G10" "桌面端原生文件/目录选择器 pick_path" "$([ "$HAS_PICKER" = "1" ] && echo 1 || echo 0)" "has_picker=$HAS_PICKER"

# G11: Python py_compile across all repo .py files
PY_OK=1
for pf in "$ROOT"/python/*.py "$ROOT"/python/sota/*.py; do
  "$PY" -m py_compile "$pf" >/dev/null 2>&1 || PY_OK=0
done
gate "G11" "Python 全量语法编译检查" "$PY_OK" "all .py compiled"

# G12-G15: Python ML physics, 4-regime router, algebraic fusion, fulltune params
ML_OUT=$($PY - << 'EOF'
import json, math, sys, torch, soundfile as sf
from pathlib import Path
sys.path.insert(0, "/Users/rudy/broadcast/python/sota")
from adaptive_voice_designer import analyze_voiceprint, generate_personalized_voices
from target_curator import curate_target
from source_target_aligner import align_source_and_target
from rvc_v2_synth import RvcV2Synthesizer48k
from train_rvc_v2_adaptive import _load_rvc_trainable

rmvpe = Path("/Users/rudy/broadcast/models/sota_bases/rmvpe.pt")
hubert = Path("/Users/rudy/broadcast/models/sota_bases/hubert_base.pt")
base_pth = Path("/Users/rudy/broadcast/models/sota_bases/pretrained_v2/f0G48k.pth")
male_w = Path("/Users/rudy/broadcast/assets/presets/preset_male_zh_48k.wav")
fem_w = Path("/Users/rudy/broadcast/assets/presets/preset_female_zh_48k.wav")

pm = analyze_voiceprint(male_w, rmvpe)
pf = analyze_voiceprint(fem_w, rmvpe)
vm = {v["id"]: v for v in generate_personalized_voices(pm)}
vf = {v["id"]: v for v in generate_personalized_voices(pf)}
g12 = (
    pm["vtl_cm"] > pf["vtl_cm"]
    and vm["auto_natural_female"]["pitch"] > 6.0
    and vf["auto_natural_female"]["pitch"] < 0.0
    and 208.0 <= vm["auto_natural_female"]["target_f0_hz"] <= 226.0
    and 208.0 <= vf["auto_natural_female"]["target_f0_hz"] <= 226.0
)

r10 = curate_target(fem_w, Path("/tmp/avb_tests/gate_10s"), rmvpe, augment_fewshot=False)
al = align_source_and_target(male_w, fem_w, Path("/tmp/avb_tests/gate_align"), is_parallel=True, hubert_pt=hubert, rmvpe_pt=rmvpe)
ad = torch.load(al["adapter_pt"], map_location="cpu", weights_only=False)
m1 = RvcV2Synthesizer48k.from_rvc_checkpoint(base_pth, speaker_id=12)
m2 = RvcV2Synthesizer48k.from_rvc_checkpoint(base_pth, speaker_id=12)
m2.fuse_feature_adapter(ad["W"], ad["b"])
x = torch.randn(1, 24, 768)
with torch.no_grad():
    diff = float((m1.enc_p.emb_phone(torch.matmul(x, ad["W"]) + ad["b"]) - m2.enc_p.emb_phone(x)).abs().max().item())
g13 = (r10["regime"] == "regime_B_zeroshot") and (diff < 1e-4)

mt = _load_rvc_trainable(base_pth, init_sid=12)
p1 = set(id(p) for p in mt.enc_p.parameters())
p2 = set(id(p) for p in list(mt.emb_g.parameters()) + list(mt.flow.parameters()) + list(mt.dec.parameters()))
pall = set(id(p) for p in mt.parameters())
g15 = (len(p1 & p2) == 0) and (len(pall - (p1 | p2)) == 0)

print(f"G12={int(g12)} G13={int(g13)} diff={diff:.2e} G15={int(g15)}")
EOF
)
G12_OK=$(echo "$ML_OUT" | sed -n 's/.*G12=\([0-9]\).*/\1/p')
G13_OK=$(echo "$ML_OUT" | sed -n 's/.*G13=\([0-9]\).*/\1/p')
G15_OK=$(echo "$ML_OUT" | sed -n 's/.*G15=\([0-9]\).*/\1/p')
gate "G12" "Voice DNA 男女双样本物理自适应收敛" "${G12_OK:-0}" "$ML_OUT"
gate "G13" "四档路由 + 768x768 代数融合误差 <1e-4" "${G13_OK:-0}" "$ML_OUT"
gate "G15" "Few-Shot/Full-Tune 参数组零重叠全覆盖" "${G15_OK:-0}" "$ML_OUT"

# G14: Real SOTA RVC v2 ONNX audio quality check
G14_OUT=$($PY - << 'EOF'
import torch, numpy as np, soundfile as sf, sys
from pathlib import Path
from scipy.signal import resample_poly
sys.path.insert(0, "/Users/rudy/broadcast/python/sota")
from rmvpe_net import RmvpeNet
p = Path("/tmp/avb_tests/voice_audit/personalized_dna_natural_female.wav")
if not p.exists():
    print("G14=0 missing_wav")
    raise SystemExit(0)
rmvpe = RmvpeNet.from_checkpoint(Path("/Users/rudy/broadcast/models/sota_bases/rmvpe.pt"))
wav, sr = sf.read(str(p), dtype="float32")
wav16 = resample_poly(wav, 1, 3).astype(np.float32)
with torch.no_grad():
    f0 = rmvpe(torch.from_numpy(wav16[:16000*8]).unsqueeze(0)).squeeze(0).numpy()
nz = f0[f0 > 20.0]
f0_med = float(np.median(nz))
rms_db = float(20 * np.log10(np.sqrt(np.mean(wav**2)) + 1e-12))
clip = float(np.mean(np.abs(wav) >= 0.999))
ok = (abs(f0_med - 217.0) <= 15.0) and (clip == 0.0) and (-24.0 <= rms_db <= -10.0)
print(f"G14={int(ok)} f0={f0_med:.1f}Hz rms={rms_db:.2f}dBFS clip={clip:.5f}")
EOF
)
G14_OK=$(echo "$G14_OUT" | sed -n 's/.*G14=\([0-9]\).*/\1/p')
gate "G14" "SOTA RVC v2 真音频基频/响度/零削波验收" "${G14_OK:-0}" "$G14_OUT"

# G16-G23 + G28: Chrome CDP Automated UI/UX + Preflight Suite (require FAIL=0 AND WARN=0!)
UI_OUT=$(AVB_SCREENSHOT_DIR=/tmp/avb_tests/release_gate_shots node "$ROOT/tests/run_ui_ux_tests.mjs" 2>&1)
UI_EC=$?
UI_SUM=$(echo "$UI_OUT" | grep "=== SUMMARY:" | tail -n1)
UI_FAIL=$(echo "$UI_SUM" | sed -n 's/.*FAIL=\([0-9]*\).*/\1/p')
UI_WARN=$(echo "$UI_SUM" | sed -n 's/.*WARN=\([0-9]*\).*/\1/p')
PF_PASS=$(echo "$UI_OUT" | grep -c "\[PASS\] PF-01" || true)
gate "G16-G23" "Chrome CDP 全量 UI/UX/WCAG/无障碍/稳定性零告警" "$([ "$UI_EC" -eq 0 ] && [ "${UI_FAIL:-99}" -eq 0 ] && [ "${UI_WARN:-99}" -eq 0 ] && echo 1 || echo 0)" "$UI_SUM"

# G25: Brand unification purity (zero legacy AnimeVoiceBridge / com.animevoicebridge in code/configs/scripts)
BRAND_STALE=$(grep -rn --exclude-dir=target --exclude-dir=binaries --exclude-dir=.venv --exclude-dir=node_modules --exclude-dir=build --exclude-dir=third_party --exclude-dir=models --exclude-dir=docs --exclude-dir=gen --exclude="Cargo.lock" --exclude="package-lock.json" --exclude="run_release_gate.sh" --exclude="RELEASE_QUALITY_STANDARD.md" \
  -E "AnimeVoiceBridge|animevoicebridge|anime-voice-bridge" "$ROOT" 2>/dev/null || true)
BRAND_CNT=$(printf '%s' "$BRAND_STALE" | grep -c . || true)
gate "G25" "品牌标识全栈统一 VoiceBridge Studio" "$([ "$BRAND_CNT" -eq 0 ] && echo 1 || echo 0)" "legacy_brand_matches=$BRAND_CNT"

# G26: Single-file modular complexity guard (all ui/ and src-tauri/src/ files <= 1500 lines)
MOD_OUT=$("$PY" - << 'PYEOF'
from pathlib import Path
root = Path("/Users/rudy/broadcast")
files = list((root / "ui").rglob("*")) + list((root / "src-tauri/src").rglob("*.rs"))
src_files = [p for p in files if p.is_file() and p.suffix in {".html", ".css", ".js", ".rs"}]
worst = max(((len(p.read_text().splitlines()), str(p.relative_to(root))) for p in src_files), default=(0, ""))
over = [(len(p.read_text().splitlines()), str(p.relative_to(root))) for p in src_files if len(p.read_text().splitlines()) > 1500]
print(f"files={len(src_files)} max_lines={worst[0]} ({worst[1]}) over_1500={len(over)}")
PYEOF
)
OVER_CNT=$(echo "$MOD_OUT" | sed -n 's/.*over_1500=\([0-9]*\).*/\1/p')
gate "G26" "模块化复杂度红线 (单文件 <= 1500 行)" "$([ "$OVER_CNT" = "0" ] && echo 1 || echo 0)" "$MOD_OUT"

# G27: Schema v2 presence across configs & model metadata + C++ rejection verified in G05
SCHEMA_OK=$("$PY" - << 'PYEOF'
import json
from pathlib import Path
root = Path("/Users/rudy/broadcast")
targets = [
    root / "configs/voicebridge_mac.json",
    root / "configs/voicebridge_windows.json",
    root / "models/sota_rvc_onnx/onnx_meta.json",
]
ok = all(json.loads(p.read_text()).get("schema_version") == 2 for p in targets if p.exists())
print(int(ok))
PYEOF
)
gate "G27" "schema_version: 2 全量配置/元数据强校验" "$([ "$SCHEMA_OK" = "1" ] && [ "$CPP_TEST_OK" -eq 1 ] && echo 1 || echo 0)" "json_v2=$SCHEMA_OK cpp_reject_test=$CPP_TEST_OK"

# G28: Preflight 3-state UX & non-blocking audition guard
gate "G28" "首启硬件体检三态与非阻塞离线试听守卫" "$([ "$PF_PASS" -ge 1 ] && echo 1 || echo 0)" "pf01_pass=$PF_PASS"

echo "================================================================="
echo "  RELEASE GATE RESULT: PASS=$PASS_N | FAIL=$FAIL_N"
echo "================================================================="
[ "$FAIL_N" -eq 0 ] && exit 0 || exit 1
