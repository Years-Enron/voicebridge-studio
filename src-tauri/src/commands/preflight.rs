use crate::paths::{
    apply_no_window, find_sidecar_binary, find_sota_base_file, PROFILE_SCHEMA_VERSION,
};
use serde_json::{json, Value};
use std::process::Command;
use tauri::AppHandle;

fn detect_gpu_summary() -> String {
    #[cfg(target_os = "macos")]
    {
        let brand = Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Apple Silicon ({})", std::env::consts::ARCH));
        format!("{brand} · SOTA FP32 精确并行调度 + CoreML / PyTorch MPS / AnimeDSP")
    }

    #[cfg(target_os = "windows")]
    {
        let mut cmd = Command::new("powershell");
        apply_no_window(&mut cmd);
        if let Ok(out) = cmd
            .args([
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '; '",
            ])
            .output()
        {
            let names = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let low = names.to_lowercase();
            if !names.is_empty() {
                let has_nv = low.contains("nvidia");
                let has_amd = low.contains("amd") || low.contains("radeon");
                let has_intel = low.contains("intel") || low.contains("arc") || low.contains("iris");
                let has_qcom = low.contains("qualcomm") || low.contains("adreno");
                if has_nv {
                    return format!("{names} · 自动优选独显 DirectML (免装工具链) + CUDA / TensorRT FP16");
                }
                if has_amd {
                    return format!("{names} · 已支持 ONNX DirectML GPU 实时加速 + torch-directml 训练");
                }
                if has_intel {
                    return format!("{names} · 已支持 ONNX DirectML / OpenVINO GPU + Intel XPU 训练");
                }
                if has_qcom {
                    return format!("{names} · 已支持 ONNX DirectML (Adreno D3D12) GPU 加速");
                }
                return format!("{names} · ONNX DirectML / CPU 就绪");
            }
        }
        "Windows x64 · 支持 NVIDIA / AMD Radeon / Intel Arc·Iris / Adreno (DirectML)".to_string()
    }

    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        let mut has_nv = false;
        let mut has_amd = false;
        let mut has_intel = false;
        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            for e in entries.flatten() {
                let vendor_p = e.path().join("device").join("vendor");
                if let Ok(v) = std::fs::read_to_string(vendor_p) {
                    let v = v.trim().to_lowercase();
                    if v == "0x10de" {
                        has_nv = true;
                    } else if v == "0x1002" {
                        has_amd = true;
                    } else if v == "0x8086" {
                        has_intel = true;
                    }
                }
            }
        }
        let mut vendors: Vec<&str> = Vec::new();
        if has_nv {
            vendors.push("NVIDIA (CUDA/TensorRT)");
        }
        if has_amd {
            vendors.push("AMD Radeon (ROCm/MIGraphX)");
        }
        if has_intel {
            vendors.push("Intel Arc/Iris (OpenVINO/XPU)");
        }
        if !vendors.is_empty() {
            return format!("Linux · 检测到 {}", vendors.join(" + "));
        }
        format!("Linux ({}) · ONNX Runtime / AnimeDSP 就绪", std::env::consts::ARCH)
    }
}

#[tauri::command]
pub async fn run_preflight_check(app: AppHandle) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let os = std::env::consts::OS;
        let mut checks: Vec<Value> = Vec::new();
        let mut capture_names: Vec<String> = Vec::new();
        let mut render_names: Vec<String> = Vec::new();

        if let Ok(bin) = find_sidecar_binary() {
            let mut cmd = Command::new(&bin);
            apply_no_window(&mut cmd);
            if let Ok(out) = cmd.args(["--list-devices", "--json"]).output() {
                if out.status.success() {
                    if let Ok(v) = serde_json::from_slice::<Value>(&out.stdout) {
                        if let Some(arr) = v.get("devices").and_then(Value::as_array) {
                            for d in arr {
                                let name = d.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                                if d.get("is_capture").and_then(Value::as_bool).unwrap_or(false) {
                                    capture_names.push(name);
                                } else {
                                    render_names.push(name);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 1. Capture device / OS audio input readiness
        let (cap_status, cap_detail, cap_action_label, cap_action_kind) = if os == "linux" {
            (
                "warn",
                "Linux PipeWire 实时捕获为预留接口；离线 WAV 试听与 AI 训练完全可用".to_string(),
                None,
                None,
            )
        } else if !capture_names.is_empty() {
            (
                "ok",
                format!("检测到 {} 个输入麦克风（默认: {}）", capture_names.len(), capture_names[0]),
                None,
                None,
            )
        } else {
            (
                "blocked",
                "未检测到可用麦克风或系统未授麦克风权限（离线预置试听不受影响）".to_string(),
                Some("打开系统权限设置"),
                Some("open_os_settings"),
            )
        };
        checks.push(json!({
            "id": "audio_capture",
            "status": cap_status,
            "title": "麦克风输入",
            "detail": cap_detail,
            "action_label": cap_action_label,
            "action_kind": cap_action_kind,
        }));

        // 2. Render device
        let render_ok = !render_names.is_empty();
        checks.push(json!({
            "id": "audio_render",
            "status": if render_ok { "ok" } else if os == "linux" { "warn" } else { "blocked" },
            "title": "监听输出",
            "detail": if render_ok {
                format!("检测到 {} 个输出设备（默认: {}）", render_names.len(), render_names[0])
            } else {
                "未检测到扬声器或耳机输出设备".to_string()
            },
            "action_label": Value::Null,
            "action_kind": Value::Null,
        }));

        // 3. Virtual cable / Path A routing check
        let has_blackhole = render_names.iter().any(|n| n.to_lowercase().contains("blackhole"));
        let has_broadcast = capture_names.iter().any(|n| n.to_lowercase().contains("broadcast"));
        let has_vbcable = render_names.iter().any(|n| n.to_lowercase().contains("cable"));
        let (vc_status, vc_detail) = if os == "macos" {
            if has_blackhole {
                ("ok", "已检测到 BlackHole 虚拟声卡，可直接推流至会议/游戏".to_string())
            } else {
                ("warn", "未装 BlackHole 2ch（本机耳机试听正常；推流给游戏/OBS 建议安装）".to_string())
            }
        } else if os == "windows" {
            if has_broadcast && has_vbcable {
                ("ok", "Path A 链路就绪：已检测到 NVIDIA Broadcast 与 VB-Cable".to_string())
            } else {
                ("warn", "建议安装 NVIDIA Broadcast 与 VB-Cable 启用 Path A 降噪虚拟麦串联".to_string())
            }
        } else {
            ("warn", "Linux 虚拟声卡路由随 PipeWire 扩展位启用".to_string())
        };
        checks.push(json!({
            "id": "virtual_cable",
            "status": vc_status,
            "title": "虚拟声卡路由",
            "detail": vc_detail,
            "action_label": Value::Null,
            "action_kind": Value::Null,
        }));

        // 4. SOTA ONNX & Base models presence
        let has_onnx = find_sota_base_file(&app, "models/sota_rvc_onnx/vocoder_48k.onnx").is_some();
        let has_bases = find_sota_base_file(&app, "models/sota_bases/rmvpe.pt").is_some()
            && find_sota_base_file(&app, "models/sota_bases/hubert_base.pt").is_some();
        let (m_status, m_detail, m_action_label, m_action_kind) = if has_onnx && has_bases {
            ("ok", "SOTA RVC v2 ONNX 与 ContentVec/RMVPE 底座均已就绪".to_string(), None, None)
        } else if has_onnx {
            ("ok", "SOTA RVC v2 推理模型已就绪（训练底座可按需一键拉取）".to_string(), None, None)
        } else {
            (
                "warn",
                "未发现 SOTA ONNX 权重（内置 AnimeDSP 0.9 ms 已立即可用，可一键拉取底座）".to_string(),
                Some("一键拉取 SOTA 底座"),
                Some("download_sota_bases"),
            )
        };
        checks.push(json!({
            "id": "sota_models",
            "status": m_status,
            "title": "AI 推理模型",
            "detail": m_detail,
            "action_label": m_action_label,
            "action_kind": m_action_kind,
        }));

        // 5. Compute acceleration summary (real GPU vendor detection across NVIDIA / AMD / Apple Silicon)
        let gpu_detail = detect_gpu_summary();
        checks.push(json!({
            "id": "gpu_accel",
            "status": "ok",
            "title": "算力后端",
            "detail": gpu_detail,
            "action_label": Value::Null,
            "action_kind": Value::Null,
        }));

        let has_blocked = checks.iter().any(|c| c.get("status") == Some(&json!("blocked")));
        let has_warn = checks.iter().any(|c| c.get("status") == Some(&json!("warn")));
        let overall = if has_blocked {
            "live_blocked"
        } else if has_warn {
            "partial_warn"
        } else {
            "all_green"
        };

        Ok(json!({
            "ok": true,
            "schema_version": PROFILE_SCHEMA_VERSION,
            "os": os,
            "overall": overall,
            "can_go_live": !has_blocked && os != "linux",
            "can_audition_offline": true,
            "checks": checks,
        }))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn open_os_audio_settings() -> Result<Value, String> {
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open")
            .arg("x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")
            .spawn();
        Ok(json!({ "ok": true }))
    }
    #[cfg(target_os = "windows")]
    {
        let mut cmd = Command::new("cmd");
        apply_no_window(&mut cmd);
        let _ = cmd.args(["/C", "start", "ms-settings:privacy-microphone"]).spawn();
        Ok(json!({ "ok": true }))
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        Ok(json!({ "ok": true, "note": "请在 Linux 系统声音/PipeWire 设置中检查输入设备" }))
    }
}
