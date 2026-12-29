//! Offline WAV audition and bundled preset audio preview commands.
//!
//! Uses per-session unique temporary files (`wav_utils::next_audition_pair`) so
//! rapid successive card clicks cannot race or corrupt WAV reads/writes.

use crate::paths::{
    apply_no_window, backend_flag, find_python_bin, find_resource_root, find_sidecar_binary,
    resolve_writable_config, resolve_writable_workdir,
};
use crate::wav_utils::{compute_wav_peaks, next_audition_pair, write_synthetic_voice_wav};
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tauri::AppHandle;

#[derive(Deserialize)]
pub struct AuditionArgs {
    pub backend: String,
    pub preset_sample: Option<String>,
    pub tts_text: Option<String>,
    pub in_wav: Option<String>,
    pub pitch: f64,
    pub formant: f64,
    pub dry_wet: f64,
    pub gain_db: f64,
    pub denoise: Option<f64>,
    pub target_ref: Option<String>,
    pub diffusion_steps: Option<u32>,
}

#[tauri::command]
pub async fn run_wav_audition(app: AppHandle, args: AuditionArgs) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let bin = find_sidecar_binary()?;
        let cfg_path = resolve_writable_config(&app)?;
        let res_root = find_resource_root(&app);
        let (in_wav, out_wav) = next_audition_pair()?;

        let user_wav = args.in_wav.unwrap_or_default().trim().to_string();
        let preset_key = args.preset_sample.unwrap_or_else(|| "male_zh".to_string());
        if preset_key == "custom" && !user_wav.is_empty() {
            let src = PathBuf::from(&user_wav);
            if !src.exists() {
                return Ok(json!({ "ok": false, "error": format!("Input WAV not found: {}", src.display()) }));
            }
            let ff = Command::new("ffmpeg")
                .args(["-y", "-loglevel", "error", "-i", &src.to_string_lossy(), "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", &in_wav.to_string_lossy()])
                .status();
            if !matches!(ff, Ok(s) if s.success()) {
                fs::copy(&src, &in_wav).map_err(|e| format!("Failed to copy input WAV: {e}"))?;
            }
        } else if preset_key == "male_zh" || preset_key == "female_zh" {
            let fname = if preset_key == "female_zh" {
                "preset_female_zh_48k.wav"
            } else {
                "preset_male_zh_48k.wav"
            };
            let bundled = res_root.join("assets").join("presets").join(fname);
            if bundled.exists() {
                fs::copy(&bundled, &in_wav)
                    .map_err(|e| format!("Failed to copy bundled preset WAV {}: {e}", bundled.display()))?;
            } else {
                write_synthetic_voice_wav(&in_wav)?;
            }
        } else {
            let text = args
                .tts_text
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "你好，欢迎体验多风格实时变声测试，男声女声卡通角色自由切换。".to_string());
            let aiff = in_wav.with_extension("aiff");
            let tts_ok = if cfg!(target_os = "macos") {
                let s1 = Command::new("say").args(["-o", &aiff.to_string_lossy(), &text]).status();
                let s2 = if matches!(s1, Ok(s) if s.success()) {
                    Command::new("ffmpeg")
                        .args(["-y", "-loglevel", "error", "-i", &aiff.to_string_lossy(), "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", &in_wav.to_string_lossy()])
                        .status()
                        .ok()
                } else {
                    None
                };
                let _ = fs::remove_file(&aiff);
                matches!(s2, Some(s) if s.success())
            } else {
                false
            };
            if !tts_ok {
                write_synthetic_voice_wav(&in_wav)?;
            }
        }

        let workdir = resolve_writable_workdir(&app);
        let proc = if args.backend == "seed-vc" {
            let py = find_python_bin(&app);
            let res_script = res_root.join("python").join("sota").join("seed_vc_engine.py");
            let script = if res_script.exists() {
                res_script
            } else {
                workdir.join("python").join("sota").join("seed_vc_engine.py")
            };
            let ref_arg = args.target_ref.unwrap_or_default().trim().to_string();
            let resolved_ref = if !ref_arg.is_empty() && Path::new(&ref_arg).exists() {
                PathBuf::from(ref_arg)
            } else {
                let ref_fname = if args.pitch < -1.5 {
                    "ref_natural_male_zh_48k.wav"
                } else {
                    "ref_natural_female_zh_48k.wav"
                };
                let c1 = res_root.join("assets").join("presets").join(ref_fname);
                if c1.exists() {
                    c1
                } else {
                    workdir.join("assets").join("presets").join(ref_fname)
                }
            };
            let mut cmd = Command::new(&py);
            apply_no_window(&mut cmd);
            cmd.current_dir(&workdir);
            cmd.args([
                script.to_string_lossy().as_ref(),
                "--mode",
                "wav",
                "--in-wav",
                in_wav.to_string_lossy().as_ref(),
                "--out-wav",
                out_wav.to_string_lossy().as_ref(),
                "--target-ref",
                resolved_ref.to_string_lossy().as_ref(),
                "--diffusion-steps",
                &args.diffusion_steps.unwrap_or(10).clamp(4, 25).to_string(),
                "--dry-wet",
                &format!("{:.3}", args.dry_wet),
                "--gain",
                &format!("{:.3}", args.gain_db),
            ])
            .output()
            .map_err(|e| format!("Failed to execute Seed-VC WAV mode: {e}"))?
        } else {
            let flag = backend_flag(&args.backend);
            let mut cmd = Command::new(&bin);
            apply_no_window(&mut cmd);
            cmd.current_dir(&workdir);
            let mut host_args = vec![
                "--config".to_string(),
                cfg_path.to_string_lossy().into_owned(),
                flag.to_string(),
                "--pitch".to_string(),
                format!("{:.3}", args.pitch),
                "--formant".to_string(),
                format!("{:.3}", args.formant),
                "--dry-wet".to_string(),
                format!("{:.3}", args.dry_wet),
                "--gain".to_string(),
                format!("{:.3}", args.gain_db),
                "--in-wav".to_string(),
                in_wav.to_string_lossy().into_owned(),
                "--out-wav".to_string(),
                out_wav.to_string_lossy().into_owned(),
            ];
            if let Some(d) = args.denoise {
                host_args.push("--denoise".to_string());
                host_args.push(format!("{d:.3}"));
            }
            cmd.args(&host_args)
                .output()
                .map_err(|e| format!("Failed to execute avb_host WAV mode: {e}"))?
        };

        if !proc.status.success() {
            let err = String::from_utf8_lossy(&proc.stderr).trim().to_string();
            let _ = fs::remove_file(&in_wav);
            let _ = fs::remove_file(&out_wav);
            return Ok(json!({ "ok": false, "error": err }));
        }

        let in_bytes = fs::read(&in_wav).map_err(|e| e.to_string())?;
        let out_bytes = fs::read(&out_wav).map_err(|e| e.to_string())?;
        let in_peaks = compute_wav_peaks(&in_bytes, 72);
        let out_peaks = compute_wav_peaks(&out_bytes, 72);
        let in_b64 = base64::engine::general_purpose::STANDARD.encode(&in_bytes);
        let out_b64 = base64::engine::general_purpose::STANDARD.encode(&out_bytes);

        let py = find_python_bin(&app);
        let eval_script = res_root.join("python").join("04_eval_voice_quality.py");
        let run_eval = |wav_p: &Path| -> Value {
            if !eval_script.exists() {
                return json!({});
            }
            let mut c = Command::new(&py);
            apply_no_window(&mut c);
            c.args([eval_script.to_string_lossy().as_ref(), "--wav", wav_p.to_string_lossy().as_ref()])
                .output()
                .ok()
                .and_then(|o| serde_json::from_slice(&o.stdout).ok())
                .unwrap_or_else(|| json!({}))
        };

        let res_obj = json!({
            "ok": true,
            "host_log": String::from_utf8_lossy(&proc.stdout).trim(),
            "in_audio_data_url": format!("data:audio/wav;base64,{in_b64}"),
            "out_audio_data_url": format!("data:audio/wav;base64,{out_b64}"),
            "in_peaks": in_peaks,
            "out_peaks": out_peaks,
            "in_eval": run_eval(&in_wav),
            "out_eval": run_eval(&out_wav),
        });
        let _ = fs::remove_file(&in_wav);
        let _ = fs::remove_file(&out_wav);
        Ok(res_obj)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn get_preset_sample_audio(app: AppHandle, preset_sample: String) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let res_root = find_resource_root(&app);
        let fname = if preset_sample == "female_zh" {
            "preset_female_zh_48k.wav"
        } else {
            "preset_male_zh_48k.wav"
        };
        let p = res_root.join("assets").join("presets").join(fname);
        if !p.exists() {
            return Ok(json!({ "ok": false, "error": format!("Preset sample not found: {}", p.display()) }));
        }
        let bytes = fs::read(&p).map_err(|e| format!("Failed to read preset WAV: {e}"))?;
        let peaks = compute_wav_peaks(&bytes, 72);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
        Ok(json!({
            "ok": true,
            "audio_data_url": format!("data:audio/wav;base64,{b64}"),
            "peaks": peaks,
            "path": p.display().to_string(),
        }))
    })
    .await
    .map_err(|e| e.to_string())?
}
