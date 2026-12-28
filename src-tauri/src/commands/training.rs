use crate::paths::{
    apply_no_window, find_python_bin, find_resource_root, find_sota_base_file,
    resolve_writable_config, resolve_writable_workdir,
};
use crate::state::{stop_job_internal, AppState};
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use tauri::{AppHandle, State};

#[derive(Deserialize)]
pub struct CurateTargetArgs {
    pub target_path: String,
    pub out_dir: Option<String>,
}

#[tauri::command]
pub async fn curate_target_audio(app: AppHandle, args: CurateTargetArgs) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let py = find_python_bin(&app);
        let res_root = find_resource_root(&app);
        let workdir = resolve_writable_workdir(&app);
        let script = res_root.join("python").join("sota").join("target_curator.py");
        let out_dir = args.out_dir.unwrap_or_else(|| "data/curated_target".to_string());
        let rmvpe_opt = find_sota_base_file(&app, "models/sota_bases/rmvpe.pt");

        let mut cmd = Command::new(&py);
        apply_no_window(&mut cmd);
        cmd.current_dir(&workdir);
        cmd.args([
            script.to_string_lossy().as_ref(),
            "--input",
            args.target_path.trim(),
            "--out-dir",
            &out_dir,
        ]);
        if let Some(rmvpe_p) = rmvpe_opt {
            cmd.args(["--rmvpe-pt", rmvpe_p.to_string_lossy().as_ref()]);
        }

        let out = cmd
            .output()
            .map_err(|e| format!("Failed to execute target_curator.py: {e}"))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Ok(json!({ "ok": false, "error": if err.is_empty() { "目标音频质检失败".to_string() } else { err } }));
        }
        let mut parsed: Value = serde_json::from_slice(&out.stdout)
            .map_err(|e| format!("Invalid JSON from target_curator.py: {e}"))?;
        if let Some(golden_str) = parsed.get("golden_ref_wav").and_then(Value::as_str) {
            if let Ok(bytes) = fs::read(golden_str) {
                let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                if let Some(obj) = parsed.as_object_mut() {
                    obj.insert("golden_audio_data_url".into(), json!(format!("data:audio/wav;base64,{b64}")));
                }
            }
        }
        Ok(parsed)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Deserialize)]
pub struct AlignSpeakersArgs {
    pub source_wav: String,
    pub target_wav: String,
    pub is_parallel: Option<bool>,
    pub out_dir: Option<String>,
}

#[tauri::command]
pub async fn align_source_and_target(app: AppHandle, args: AlignSpeakersArgs) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let py = find_python_bin(&app);
        let res_root = find_resource_root(&app);
        let workdir = resolve_writable_workdir(&app);
        let script = res_root.join("python").join("sota").join("source_target_aligner.py");
        let out_dir = args.out_dir.unwrap_or_else(|| "data/alignment".to_string());
        let hubert_opt = find_sota_base_file(&app, "models/sota_bases/hubert_base.pt");
        let rmvpe_opt = find_sota_base_file(&app, "models/sota_bases/rmvpe.pt");

        let mut cmd = Command::new(&py);
        apply_no_window(&mut cmd);
        cmd.current_dir(&workdir);
        cmd.args([
            script.to_string_lossy().as_ref(),
            "--source-wav",
            args.source_wav.trim(),
            "--target-wav",
            args.target_wav.trim(),
            "--out-dir",
            &out_dir,
        ]);
        if args.is_parallel.unwrap_or(false) {
            cmd.arg("--parallel");
        }
        if let Some(hp) = hubert_opt {
            cmd.args(["--hubert-pt", hp.to_string_lossy().as_ref()]);
        }
        if let Some(rp) = rmvpe_opt {
            cmd.args(["--rmvpe-pt", rp.to_string_lossy().as_ref()]);
        }

        let out = cmd
            .output()
            .map_err(|e| format!("Failed to execute source_target_aligner.py: {e}"))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Ok(json!({ "ok": false, "error": if err.is_empty() { "双端声学对齐失败".to_string() } else { err } }));
        }
        let parsed: Value = serde_json::from_slice(&out.stdout)
            .map_err(|e| format!("Invalid JSON from source_target_aligner.py: {e}"))?;
        Ok(parsed)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Deserialize)]
pub struct JobStartArgs {
    pub kind: String,
    pub curated_dir: Option<String>,
    pub regime: Option<String>,
    pub epochs: Option<u32>,
    pub batch_size: Option<u32>,
    pub device: Option<String>,
    pub out_pth: Option<String>,
    pub out_dir: Option<String>,
    pub onnx_dir: Option<String>,
    pub rvc_pth: Option<String>,
    pub speaker_id: Option<u32>,
    pub speaker_mix: Option<String>,
    pub alignment_pt: Option<String>,
    pub source_wav: Option<String>,
    pub ref_wav: Option<String>,
    pub out_wav: Option<String>,
    pub pitch: Option<f64>,
}

#[tauri::command]
pub fn start_job(
    app: AppHandle,
    state: State<'_, AppState>,
    args: JobStartArgs,
) -> Result<Value, String> {
    let py = find_python_bin(&app);
    let res_root = find_resource_root(&app);
    let cfg_path = resolve_writable_config(&app)?;
    let py_dir = res_root.join("python");

    let cmd_args: Vec<String> = match args.kind.as_str() {
        "download_sota" => vec![
            py_dir.join("sota").join("download_sota_bases.py").to_string_lossy().into_owned(),
            "--out-dir".into(),
            args.out_dir.unwrap_or_else(|| "models/sota_bases".into()),
        ],
        "train_adaptive_rvc" => {
            let mut v = vec![
                py_dir.join("sota").join("train_rvc_v2_adaptive.py").to_string_lossy().into_owned(),
                "--curated-dir".into(),
                args.curated_dir.unwrap_or_else(|| "data/curated_target".into()),
                "--regime".into(),
                args.regime.unwrap_or_else(|| "auto".into()),
                "--epochs".into(),
                args.epochs.unwrap_or(0).to_string(),
                "--batch-size".into(),
                args.batch_size.unwrap_or(4).to_string(),
                "--device".into(),
                args.device.unwrap_or_else(|| "auto".into()),
                "--out-pth".into(),
                args.out_pth.unwrap_or_else(|| "runs/adaptive_rvc_v2.pth".into()),
                "--export-onnx-dir".into(),
                args.out_dir.unwrap_or_else(|| "models/sota_rvc_onnx".into()),
                "--profile-json".into(),
                cfg_path.to_string_lossy().into_owned(),
            ];
            if let Some(ap) = args.alignment_pt {
                if !ap.trim().is_empty() {
                    v.push("--alignment-pt".into());
                    v.push(ap);
                }
            }
            v
        }
        "export_rvc_v2" => {
            let mut v = vec![
                py_dir.join("sota").join("export_rvc_v2_onnx.py").to_string_lossy().into_owned(),
                "--rvc-pth".into(),
                args.rvc_pth.unwrap_or_else(|| "models/sota_bases/pretrained_v2/f0G48k.pth".into()),
                "--speaker-id".into(),
                args.speaker_id.unwrap_or(12).to_string(),
                "--out-dir".into(),
                args.out_dir.unwrap_or_else(|| "models/sota_rvc_onnx".into()),
                "--profile-json".into(),
                cfg_path.to_string_lossy().into_owned(),
            ];
            if let Some(mix) = args.speaker_mix {
                if !mix.trim().is_empty() {
                    v.push("--speaker-mix".into());
                    v.push(mix);
                    v.push("--skip-shared".into());
                }
            }
            if let Some(ap) = args.alignment_pt {
                if !ap.trim().is_empty() {
                    v.push("--alignment-pt".into());
                    v.push(ap);
                }
            }
            v
        }
        "seed_vc" => vec![
            py_dir.join("sota").join("seed_vc_zeroshot.py").to_string_lossy().into_owned(),
            "--source".into(),
            args.source_wav.unwrap_or_else(|| "assets/presets/preset_male_zh_48k.wav".into()),
            "--reference".into(),
            args.ref_wav.unwrap_or_else(|| "assets/presets/preset_female_zh_48k.wav".into()),
            "--output".into(),
            args.out_wav.unwrap_or_else(|| "runs/seed_vc_out.wav".into()),
            "--pitch".into(),
            format!("{:.1}", args.pitch.unwrap_or(0.0)),
        ],
        "export_trt" => {
            let onnx_dir = PathBuf::from(args.onnx_dir.unwrap_or_else(|| "models/sota_rvc_onnx".into()));
            vec![
                py_dir.join("03_export_trt_sm120.py").to_string_lossy().into_owned(),
                "--content-onnx".into(),
                onnx_dir.join("content_encoder.onnx").to_string_lossy().into_owned(),
                "--f0-onnx".into(),
                onnx_dir.join("rmvpe.onnx").to_string_lossy().into_owned(),
                "--vocoder-onnx".into(),
                onnx_dir.join("vocoder_48k.onnx").to_string_lossy().into_owned(),
                "--out-dir".into(),
                args.out_dir.unwrap_or_else(|| "models/sota_rvc_sm120".into()),
                "--profile-json".into(),
                cfg_path.to_string_lossy().into_owned(),
            ]
        }
        other => return Ok(json!({ "ok": false, "error": format!("Unknown job kind: {other}") })),
    };

    {
        let guard = state.0.lock().unwrap();
        if guard.job.running {
            return Ok(json!({ "ok": false, "error": format!("Job '{}' is already running", guard.job.name) }));
        }
    }

    let mut cmd = Command::new(&py);
    apply_no_window(&mut cmd);
    cmd.current_dir(resolve_writable_workdir(&app));
    let mut child = cmd
        .args(&cmd_args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to start Python job: {e}"))?;

    let stdout = child.stdout.take().ok_or("Missing job stdout")?;
    let stderr = child.stderr.take().ok_or("Missing job stderr")?;

    {
        let mut guard = state.0.lock().unwrap();
        guard.job.name = args.kind.clone();
        guard.job.running = true;
        guard.job.exit_code = None;
        guard.job.logs = vec![format!("$ {} {}", py, cmd_args.join(" "))];
        guard.job.child = Some(child);
    }

    let st_err = state.inner().clone();
    thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            let mut guard = st_err.0.lock().unwrap();
            guard.job.logs.push(line);
            if guard.job.logs.len() > 400 {
                let drop_n = guard.job.logs.len() - 400;
                guard.job.logs.drain(0..drop_n);
            }
        }
    });

    let st_out = state.inner().clone();
    thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            let mut guard = st_out.0.lock().unwrap();
            guard.job.logs.push(line);
            if guard.job.logs.len() > 400 {
                let drop_n = guard.job.logs.len() - 400;
                guard.job.logs.drain(0..drop_n);
            }
        }
        let mut guard = st_out.0.lock().unwrap();
        let c = guard
            .job
            .child
            .as_mut()
            .and_then(|ch| ch.wait().ok())
            .and_then(|s| s.code());
        guard.job.child = None;
        guard.job.running = false;
        guard.job.exit_code = c;
        guard.job.logs.push(format!("[EXIT CODE = {}]", c.unwrap_or(-1)));
    });

    Ok(json!({ "ok": true, "job": args.kind }))
}

#[tauri::command]
pub fn stop_job(state: State<'_, AppState>) -> Result<Value, String> {
    stop_job_internal(&state);
    Ok(json!({ "ok": true }))
}

#[tauri::command]
pub fn get_job_status(state: State<'_, AppState>) -> Result<Value, String> {
    let guard = state.0.lock().unwrap();
    Ok(json!({
        "job": guard.job.name,
        "running": guard.job.running,
        "exit_code": guard.job.exit_code,
        "logs": guard.job.logs,
    }))
}
