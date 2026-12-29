//! Real-time audio engine lifecycle, device enumeration, live tuning, config
//! persistence, and hardware benchmark commands.

use crate::paths::{
    apply_no_window, backend_flag, find_python_bin, find_resource_root, find_sidecar_binary,
    resolve_writable_config, resolve_writable_workdir, PROFILE_SCHEMA_VERSION,
};
use crate::state::{stop_engine_internal, AppState, RunningEngine};
use serde::Deserialize;
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use tauri::{AppHandle, Emitter, State};

#[tauri::command]
pub fn get_status(app: AppHandle, state: State<'_, AppState>) -> Result<Value, String> {
    let cfg_path = resolve_writable_config(&app)?;
    let cfg_json: Value = fs::read_to_string(&cfg_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}));
    let sidecar = find_sidecar_binary();
    let telemetry = state.0.lock().unwrap().telemetry.clone();

    Ok(json!({
        "ok": true,
        "app_version": env!("CARGO_PKG_VERSION"),
        "schema_version": PROFILE_SCHEMA_VERSION,
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "host_bin": sidecar.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
        "host_exists": sidecar.is_ok(),
        "config_path": cfg_path.display().to_string(),
        "config": cfg_json,
        "telemetry": telemetry,
    }))
}

#[tauri::command]
pub async fn list_devices() -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let bin = find_sidecar_binary()?;
        let mut cmd = Command::new(&bin);
        apply_no_window(&mut cmd);
        let out = cmd
            .args(["--list-devices", "--json"])
            .output()
            .map_err(|e| format!("Failed to invoke avb_host --list-devices: {e}"))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Ok(json!({
                "ok": false,
                "error": if err.is_empty() { "Failed to enumerate audio devices".to_string() } else { err },
                "platform": std::env::consts::OS,
                "devices": []
            }));
        }
        let mut parsed: Value = serde_json::from_slice(&out.stdout)
            .map_err(|e| format!("Invalid JSON from avb_host --list-devices: {e}"))?;
        if let Some(obj) = parsed.as_object_mut() {
            obj.insert("ok".to_string(), Value::Bool(true));
        }
        Ok(parsed)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Deserialize)]
pub struct StartEngineArgs {
    pub backend: String,
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    pub pitch: Option<f64>,
    pub formant: Option<f64>,
    pub dry_wet: Option<f64>,
    pub gain_db: Option<f64>,
    pub denoise: Option<f64>,
    pub target_ref: Option<String>,
    pub diffusion_steps: Option<u32>,
}

#[tauri::command]
pub fn start_engine(
    app: AppHandle,
    state: State<'_, AppState>,
    args: StartEngineArgs,
) -> Result<Value, String> {
    stop_engine_internal(&state, Some(&app));

    let workdir = resolve_writable_workdir(&app);
    let is_seedvc = args.backend == "seed-vc";
    let mut cmd = if is_seedvc {
        let py = find_python_bin(&app);
        let res_script = find_resource_root(&app)
            .join("python")
            .join("sota")
            .join("seed_vc_engine.py");
        let script = if res_script.exists() {
            res_script
        } else {
            workdir.join("python").join("sota").join("seed_vc_engine.py")
        };
        if !script.exists() {
            return Ok(json!({
                "ok": false,
                "error": format!("Seed-VC engine script not found: {}", script.display())
            }));
        }
        let mut c = Command::new(&py);
        apply_no_window(&mut c);
        c.current_dir(&workdir);
        c.args([
            script.to_string_lossy().as_ref(),
            "--mode",
            "live",
            "--ipc",
            "--diffusion-steps",
            &args.diffusion_steps.unwrap_or(6).clamp(4, 25).to_string(),
        ]);
        if let Some(ref r) = args.target_ref {
            if !r.trim().is_empty() {
                c.args(["--target-ref", r.trim()]);
            }
        }
        c
    } else {
        let bin = find_sidecar_binary()?;
        let cfg_path = resolve_writable_config(&app)?;
        let flag = backend_flag(&args.backend);
        let mut c = Command::new(&bin);
        apply_no_window(&mut c);
        c.current_dir(&workdir);
        c.args(["--config", &cfg_path.to_string_lossy(), flag, "--ipc"]);
        c
    };

    if let Some(ref d) = args.input_device {
        if !d.is_empty() {
            cmd.args(["--input-device", d]);
        }
    }
    if let Some(ref d) = args.output_device {
        if !d.is_empty() {
            cmd.args(["--output-device", d]);
        }
    }
    if let Some(v) = args.pitch {
        cmd.args(["--pitch", &format!("{v:.3}")]);
    }
    if let Some(v) = args.formant {
        cmd.args(["--formant", &format!("{v:.3}")]);
    }
    if let Some(v) = args.dry_wet {
        cmd.args(["--dry-wet", &format!("{v:.3}")]);
    }
    if let Some(v) = args.gain_db {
        cmd.args(["--gain", &format!("{v:.3}")]);
    }
    if let Some(v) = args.denoise {
        cmd.args(["--denoise", &format!("{v:.3}")]);
    }

    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to spawn avb_host: {e}"))?;

    let stdin = child.stdin.take();
    let stdout = child.stdout.take().ok_or("Missing avb_host stdout pipe")?;
    let stderr = child.stderr.take().ok_or("Missing avb_host stderr pipe")?;

    let err_buf = Arc::new(Mutex::new(Vec::<String>::new()));
    let err_buf_reader = err_buf.clone();
    thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            let trimmed = line.trim().to_string();
            if !trimmed.is_empty() {
                err_buf_reader.lock().unwrap().push(trimmed);
            }
        }
    });

    {
        let mut guard = state.0.lock().unwrap();
        guard.engine = Some(RunningEngine { child, stdin });
        guard.telemetry.running = true;
        guard.telemetry.backend = args.backend.clone();
        guard.telemetry.last_error.clear();
        let _ = app.emit("telemetry", &guard.telemetry);
    }

    let ready_flag = Arc::new(Mutex::new(false));
    let ready_flag_reader = ready_flag.clone();
    let state_clone = state.inner().clone();
    let app_clone = app.clone();
    let err_buf_out = err_buf.clone();
    thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                match v.get("type").and_then(Value::as_str) {
                    Some("ready") => {
                        *ready_flag_reader.lock().unwrap() = true;
                    }
                    Some("telemetry") => {
                        *ready_flag_reader.lock().unwrap() = true;
                        let snap = {
                            let mut guard = state_clone.0.lock().unwrap();
                            let t = &mut guard.telemetry;
                            t.running = true;
                            t.hops = v.get("hops").and_then(Value::as_u64).unwrap_or(t.hops);
                            t.vad_skipped = v.get("vad_skipped").and_then(Value::as_u64).unwrap_or(t.vad_skipped);
                            t.vad_active = v.get("vad_active").and_then(Value::as_bool).unwrap_or(false);
                            t.in_dbfs = v.get("in_dbfs").and_then(Value::as_f64).unwrap_or(-120.0);
                            t.out_dbfs = v.get("out_dbfs").and_then(Value::as_f64).unwrap_or(-120.0);
                            t.avg_hop_ms = v.get("avg_hop_ms").and_then(Value::as_f64).unwrap_or(0.0);
                            t.max_hop_ms = v.get("max_hop_ms").and_then(Value::as_f64).unwrap_or(0.0);
                            t.rtf = v.get("rtf").and_then(Value::as_f64).unwrap_or(0.0);
                            t.overruns = v.get("overruns").and_then(Value::as_u64).unwrap_or(0);
                            t.underruns = v.get("underruns").and_then(Value::as_u64).unwrap_or(0);
                            t.pitch = v.get("pitch").and_then(Value::as_f64).unwrap_or(t.pitch);
                            t.formant = v.get("formant").and_then(Value::as_f64).unwrap_or(t.formant);
                            t.dry_wet = v.get("dry_wet").and_then(Value::as_f64).unwrap_or(t.dry_wet);
                            t.gain_db = v.get("gain_db").and_then(Value::as_f64).unwrap_or(t.gain_db);
                            t.bypass = v.get("bypass").and_then(Value::as_bool).unwrap_or(false);
                            t.clone()
                        };
                        let _ = app_clone.emit("telemetry", &snap);
                    }
                    Some("stopped") => break,
                    _ => {}
                }
            }
        }
        let errs = err_buf_out.lock().unwrap().join(" ");
        let snap = {
            let mut guard = state_clone.0.lock().unwrap();
            if let Some(mut eng) = guard.engine.take() {
                let _ = eng.child.wait();
            }
            guard.telemetry.running = false;
            guard.telemetry.vad_active = false;
            guard.telemetry.in_dbfs = -120.0;
            guard.telemetry.out_dbfs = -120.0;
            if !errs.is_empty() {
                guard.telemetry.last_error = errs;
            }
            guard.telemetry.clone()
        };
        let _ = app_clone.emit("telemetry", &snap);
    });

    if is_seedvc {
        for _ in 0..100 {
            if *ready_flag.lock().unwrap() || !state.0.lock().unwrap().telemetry.running {
                break;
            }
            thread::sleep(Duration::from_millis(150));
        }
    } else {
        thread::sleep(Duration::from_millis(180));
    }
    let guard = state.0.lock().unwrap();
    if !guard.telemetry.running {
        return Ok(json!({
            "ok": false,
            "error": if guard.telemetry.last_error.is_empty() {
                "avb_host terminated immediately during startup".to_string()
            } else {
                guard.telemetry.last_error.clone()
            }
        }));
    }
    Ok(json!({ "ok": true, "backend": args.backend }))
}

#[tauri::command]
pub fn stop_engine(app: AppHandle, state: State<'_, AppState>) -> Result<Value, String> {
    stop_engine_internal(&state, Some(&app));
    Ok(json!({ "ok": true }))
}

#[derive(Deserialize)]
pub struct TuneArgs {
    pub pitch: Option<f64>,
    pub formant: Option<f64>,
    pub dry_wet: Option<f64>,
    pub gain_db: Option<f64>,
    pub denoise: Option<f64>,
    pub bypass: Option<bool>,
    pub target_ref: Option<String>,
    pub diffusion_steps: Option<u32>,
}

#[tauri::command]
pub fn tune_engine(state: State<'_, AppState>, args: TuneArgs) -> Result<Value, String> {
    let mut guard = state.0.lock().unwrap();
    let Some(ref mut eng) = guard.engine else {
        return Ok(json!({ "ok": false, "error": "Engine not running" }));
    };
    let Some(ref mut stdin) = eng.stdin else {
        return Ok(json!({ "ok": false, "error": "IPC stdin unavailable" }));
    };
    if let Some(v) = args.pitch {
        let _ = writeln!(stdin, "SET_PITCH {v:.3}");
    }
    if let Some(v) = args.formant {
        let _ = writeln!(stdin, "SET_FORMANT {v:.3}");
    }
    if let Some(v) = args.dry_wet {
        let _ = writeln!(stdin, "SET_DRYWET {v:.3}");
    }
    if let Some(v) = args.gain_db {
        let _ = writeln!(stdin, "SET_GAIN {v:.3}");
    }
    if let Some(v) = args.denoise {
        let _ = writeln!(stdin, "SET_DENOISE {v:.3}");
    }
    if let Some(b) = args.bypass {
        let _ = writeln!(stdin, "SET_BYPASS {}", if b { 1 } else { 0 });
    }
    if let Some(ref r) = args.target_ref {
        if !r.trim().is_empty() {
            let _ = writeln!(stdin, "SET_TARGET_REF {}", r.trim());
        }
    }
    if let Some(s) = args.diffusion_steps {
        let _ = writeln!(stdin, "SET_STEPS {}", s.clamp(4, 25));
    }
    let _ = stdin.flush();
    Ok(json!({ "ok": true }))
}

#[tauri::command]
pub fn reset_engine(state: State<'_, AppState>) -> Result<Value, String> {
    let mut guard = state.0.lock().unwrap();
    if let Some(ref mut eng) = guard.engine {
        if let Some(ref mut stdin) = eng.stdin {
            let _ = writeln!(stdin, "RESET");
            let _ = stdin.flush();
            return Ok(json!({ "ok": true }));
        }
    }
    Ok(json!({ "ok": false, "error": "Engine not running" }))
}

#[derive(Deserialize)]
pub struct SaveConfigArgs {
    pub pitch_shift_semitones: Option<f64>,
    pub formant_shift_semitones: Option<f64>,
    pub f0_variance_scale: Option<f64>,
    pub f0_min_hz: Option<f64>,
    pub f0_max_hz: Option<f64>,
    pub protect_voiceless: Option<f64>,
    pub denoise_strength: Option<f64>,
    pub dry_wet_mix: Option<f64>,
    pub output_gain_db: Option<f64>,
    pub vad_open_dbfs: Option<f64>,
    pub vad_close_dbfs: Option<f64>,
    pub input_device_match: Option<String>,
    pub output_device_match: Option<String>,
}

#[tauri::command]
pub fn save_config(app: AppHandle, args: SaveConfigArgs) -> Result<Value, String> {
    let cfg_path = resolve_writable_config(&app)?;
    let mut cfg: Value = fs::read_to_string(&cfg_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}));

    cfg["schema_version"] = json!(PROFILE_SCHEMA_VERSION);
    if cfg.get("tuning").is_none() {
        cfg["tuning"] = json!({});
    }
    if cfg.get("routing").is_none() {
        cfg["routing"] = json!({});
    }
    if cfg.get("vad").is_none() {
        cfg["vad"] = json!({});
    }
    if let Some(v) = args.pitch_shift_semitones {
        cfg["tuning"]["pitch_shift_semitones"] = json!(v);
    }
    if let Some(v) = args.formant_shift_semitones {
        cfg["tuning"]["formant_shift_semitones"] = json!(v);
    }
    if let Some(v) = args.f0_variance_scale {
        cfg["tuning"]["f0_variance_scale"] = json!(v);
    }
    if let Some(v) = args.f0_min_hz {
        cfg["tuning"]["f0_min_hz"] = json!(v);
    }
    if let Some(v) = args.f0_max_hz {
        cfg["tuning"]["f0_max_hz"] = json!(v);
    }
    if let Some(v) = args.protect_voiceless {
        cfg["tuning"]["protect_voiceless"] = json!(v);
    }
    if let Some(v) = args.denoise_strength {
        cfg["tuning"]["denoise_strength"] = json!(v);
    }
    if let Some(v) = args.dry_wet_mix {
        cfg["tuning"]["dry_wet_mix"] = json!(v);
    }
    if let Some(v) = args.output_gain_db {
        cfg["tuning"]["output_gain_db"] = json!(v);
    }
    if let Some(v) = args.vad_open_dbfs {
        cfg["vad"]["open_threshold_dbfs"] = json!(v);
    }
    if let Some(v) = args.vad_close_dbfs {
        cfg["vad"]["close_threshold_dbfs"] = json!(v);
    }
    if let Some(v) = args.input_device_match {
        cfg["routing"]["input_device_match"] = json!(v);
    }
    if let Some(v) = args.output_device_match {
        cfg["routing"]["output_device_match"] = json!(v);
    }

    let formatted = serde_json::to_string_pretty(&cfg).map_err(|e| e.to_string())?;
    fs::write(&cfg_path, format!("{formatted}\n"))
        .map_err(|e| format!("Failed to save config to {}: {e}", cfg_path.display()))?;
    Ok(json!({ "ok": true, "path": cfg_path.display().to_string(), "config": cfg }))
}

#[tauri::command]
pub async fn run_benchmark(app: AppHandle, backend: String, hops: u32) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let workdir = resolve_writable_workdir(&app);
        let out = if backend == "seed-vc" {
            let py = find_python_bin(&app);
            let res_script = find_resource_root(&app)
                .join("python")
                .join("sota")
                .join("seed_vc_engine.py");
            let script = if res_script.exists() {
                res_script
            } else {
                workdir.join("python").join("sota").join("seed_vc_engine.py")
            };
            let mut cmd = Command::new(&py);
            apply_no_window(&mut cmd);
            cmd.current_dir(&workdir);
            cmd.args([
                script.to_string_lossy().as_ref(),
                "--mode",
                "benchmark",
                "--diffusion-steps",
                "6",
                "--hops",
                &hops.clamp(6, 12).to_string(),
            ])
            .output()
            .map_err(|e| format!("Failed to run Seed-VC benchmark: {e}"))?
        } else {
            let bin = find_sidecar_binary()?;
            let cfg_path = resolve_writable_config(&app)?;
            let flag = backend_flag(&backend);
            let mut cmd = Command::new(&bin);
            apply_no_window(&mut cmd);
            cmd.current_dir(&workdir);
            cmd.args([
                "--config",
                &cfg_path.to_string_lossy(),
                flag,
                "--benchmark",
                &hops.to_string(),
            ])
            .output()
            .map_err(|e| format!("Failed to run benchmark: {e}"))?
        };

        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let bench_line = combined
            .lines()
            .find(|l| l.starts_with("[BENCH]"))
            .unwrap_or("")
            .to_string();

        if bench_line.is_empty() {
            return Ok(json!({ "ok": false, "error": combined.trim() }));
        }

        let mut map = serde_json::Map::new();
        for tok in bench_line.split_whitespace().skip(1) {
            if let Some((k, v)) = tok.split_once('=') {
                if let Ok(n) = v.parse::<f64>() {
                    map.insert(k.to_string(), json!(n));
                } else {
                    map.insert(k.to_string(), json!(v));
                }
            }
        }
        map.insert("ok".to_string(), Value::Bool(true));
        Ok(Value::Object(map))
    })
    .await
    .map_err(|e| e.to_string())?
}
