use crate::paths::{
    apply_no_window, find_python_bin, find_resource_root, find_sidecar_binary,
    find_sota_base_file, resolve_writable_workdir,
};
use crate::wav_utils::compute_wav_peaks;
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use tauri::{AppHandle, Manager};

#[derive(Deserialize)]
pub struct RecordVoiceArgs {
    pub input_device: Option<String>,
    pub duration_sec: Option<f64>,
}

#[tauri::command]
pub async fn record_user_voice(app: AppHandle, args: RecordVoiceArgs) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let bin = find_sidecar_binary()?;
        let data_dir = app
            .path()
            .app_config_dir()
            .map_err(|e| format!("Failed to resolve app_config_dir: {e}"))?;
        fs::create_dir_all(&data_dir).map_err(|e| e.to_string())?;
        let out_wav = data_dir.join("user_voiceprint_48k.wav");
        let dur = args.duration_sec.unwrap_or(15.0).clamp(2.0, 60.0);
        let dev = args.input_device.unwrap_or_else(|| "default".to_string());

        let mut cmd = Command::new(&bin);
        apply_no_window(&mut cmd);
        cmd.current_dir(resolve_writable_workdir(&app));
        let proc = cmd
            .args([
                "--input-device",
                &dev,
                "--record-wav",
                &out_wav.to_string_lossy(),
                "--record-sec",
                &format!("{dur:.1}"),
            ])
            .output()
            .map_err(|e| format!("Failed to record microphone voiceprint: {e}"))?;

        if !proc.status.success() {
            let err = String::from_utf8_lossy(&proc.stderr).trim().to_string();
            return Ok(json!({ "ok": false, "error": if err.is_empty() { "录音失败，请检查麦克风权限".to_string() } else { err } }));
        }

        let bytes = fs::read(&out_wav).map_err(|e| e.to_string())?;
        let peaks = compute_wav_peaks(&bytes, 72);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
        Ok(json!({
            "ok": true,
            "wav_path": out_wav.display().to_string(),
            "host_log": String::from_utf8_lossy(&proc.stdout).trim(),
            "audio_data_url": format!("data:audio/wav;base64,{b64}"),
            "peaks": peaks,
        }))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Deserialize)]
pub struct AnalyzeVoiceArgs {
    pub wav_path: Option<String>,
    pub preset_sample: Option<String>,
    pub naturalness: Option<f64>,
    pub warmth: Option<f64>,
    pub brightness: Option<f64>,
}

#[tauri::command]
pub async fn analyze_and_generate_voices(app: AppHandle, args: AnalyzeVoiceArgs) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let py = find_python_bin(&app);
        let res_root = find_resource_root(&app);
        let cfg_dir = app
            .path()
            .app_config_dir()
            .map_err(|e| format!("Failed to resolve app_config_dir: {e}"))?;
        fs::create_dir_all(&cfg_dir).map_err(|e| e.to_string())?;

        let sample_wav = if let Some(ref p) = args.wav_path {
            if !p.trim().is_empty() {
                PathBuf::from(p.trim())
            } else {
                res_root.join("assets").join("presets").join("preset_male_zh_48k.wav")
            }
        } else {
            let fname = if args.preset_sample.as_deref() == Some("female_zh") {
                "preset_female_zh_48k.wav"
            } else {
                "preset_male_zh_48k.wav"
            };
            res_root.join("assets").join("presets").join(fname)
        };

        if !sample_wav.exists() {
            return Ok(json!({ "ok": false, "error": format!("未找到声纹样本文件: {}", sample_wav.display()) }));
        }

        let script = res_root.join("python").join("sota").join("adaptive_voice_designer.py");
        let dna_json = cfg_dir.join("user_voice_dna.json");
        let rmvpe_opt = find_sota_base_file(&app, "models/sota_bases/rmvpe.pt");

        let mut cmd = Command::new(&py);
        apply_no_window(&mut cmd);
        cmd.current_dir(resolve_writable_workdir(&app));
        cmd.args([
            script.to_string_lossy().as_ref(),
            "--wav",
            sample_wav.to_string_lossy().as_ref(),
            "--naturalness",
            &format!("{:.2}", args.naturalness.unwrap_or(0.85)),
            "--warmth",
            &format!("{:.2}", args.warmth.unwrap_or(0.0)),
            "--brightness",
            &format!("{:.2}", args.brightness.unwrap_or(0.0)),
            "--out-json",
            dna_json.to_string_lossy().as_ref(),
        ]);
        if let Some(rmvpe_p) = rmvpe_opt {
            cmd.args(["--rmvpe-pt", rmvpe_p.to_string_lossy().as_ref()]);
        }

        let out = cmd
            .output()
            .map_err(|e| format!("Failed to run adaptive_voice_designer.py: {e}"))?;

        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Ok(json!({ "ok": false, "error": if err.is_empty() { "声纹分析失败".to_string() } else { err } }));
        }

        let mut parsed: Value = serde_json::from_slice(&out.stdout)
            .map_err(|e| format!("Invalid JSON from adaptive_voice_designer.py: {e}"))?;
        if let Ok(bytes) = fs::read(&sample_wav) {
            let peaks = compute_wav_peaks(&bytes, 72);
            let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
            if let Some(obj) = parsed.as_object_mut() {
                obj.insert("audio_data_url".into(), json!(format!("data:audio/wav;base64,{b64}")));
                obj.insert("peaks".into(), json!(peaks));
                obj.insert("source_wav".into(), json!(sample_wav.display().to_string()));
            }
        }
        Ok(parsed)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn get_saved_voice_dna(app: AppHandle) -> Result<Value, String> {
    let cfg_dir = app
        .path()
        .app_config_dir()
        .map_err(|e| format!("Failed to resolve app_config_dir: {e}"))?;
    let dna_json = cfg_dir.join("user_voice_dna.json");
    if !dna_json.exists() {
        return Ok(json!({ "ok": true, "has_dna": false }));
    }
    let parsed: Value = fs::read_to_string(&dna_json)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}));
    Ok(json!({
        "ok": true,
        "has_dna": true,
        "profile": parsed.get("profile").cloned().unwrap_or(Value::Null),
        "voices": parsed.get("voices").cloned().unwrap_or_else(|| json!([])),
    }))
}

#[tauri::command]
pub fn get_phonetic_prompts(app: AppHandle) -> Result<Value, String> {
    let p = find_resource_root(&app)
        .join("python")
        .join("sota")
        .join("phonetic_prompts.json");
    let text = fs::read_to_string(&p)
        .map_err(|e| format!("Failed to read phonetic_prompts.json ({}): {e}", p.display()))?;
    let mut parsed: Value = serde_json::from_str(&text)
        .map_err(|e| format!("Invalid phonetic_prompts.json: {e}"))?;
    if let Some(obj) = parsed.as_object_mut() {
        obj.insert("ok".into(), Value::Bool(true));
    }
    Ok(parsed)
}
