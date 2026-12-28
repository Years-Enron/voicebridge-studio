use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tauri::{AppHandle, Manager};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub const PROFILE_SCHEMA_VERSION: u64 = 2;

pub fn apply_no_window(cmd: &mut Command) -> &mut Command {
    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

pub fn target_triple() -> &'static str {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        return "aarch64-apple-darwin";
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        return "x86_64-apple-darwin";
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        return "x86_64-pc-windows-msvc";
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        return "x86_64-unknown-linux-gnu";
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        return "aarch64-unknown-linux-gnu";
    }
    #[allow(unreachable_code)]
    "unknown"
}

pub fn find_sidecar_binary() -> Result<PathBuf, String> {
    let ext = if cfg!(target_os = "windows") { ".exe" } else { "" };
    let exe_dir = std::env::current_exe()
        .map_err(|e| format!("Failed to locate current exe: {e}"))?
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "Failed to locate executable directory".to_string())?;

    let triple = target_triple();
    let mut candidates = vec![
        exe_dir.join(format!("avb_host{ext}")),
        exe_dir.join(format!("avb_host-{triple}{ext}")),
    ];

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    candidates.push(manifest_dir.join("binaries").join(format!("avb_host-{triple}{ext}")));
    if let Some(repo_root) = manifest_dir.parent() {
        candidates.push(repo_root.join("build").join("Release").join(format!("avb_host{ext}")));
        candidates.push(repo_root.join("build").join(format!("avb_host{ext}")));
    }

    for c in &candidates {
        if c.exists() {
            return Ok(c.clone());
        }
    }
    Err(format!("avb_host sidecar not found. Checked: {:?}", candidates))
}

pub fn find_resource_root(app: &AppHandle) -> PathBuf {
    if let Ok(res_dir) = app.path().resource_dir() {
        if res_dir.join("configs").exists() {
            return res_dir;
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(repo_root) = manifest_dir.parent() {
        if repo_root.join("configs").exists() {
            return repo_root.to_path_buf();
        }
    }
    manifest_dir
}

pub fn resolve_writable_config(app: &AppHandle) -> Result<PathBuf, String> {
    let fname = if cfg!(target_os = "windows") {
        "voicebridge_windows.json"
    } else {
        "voicebridge_mac.json"
    };
    let cfg_dir = app
        .path()
        .app_config_dir()
        .map_err(|e| format!("Failed to resolve app_config_dir: {e}"))?;
    fs::create_dir_all(&cfg_dir).map_err(|e| format!("Failed to create config dir: {e}"))?;

    let user_cfg = cfg_dir.join(fname);
    let needs_seed = if user_cfg.exists() {
        let parsed: Option<Value> = fs::read_to_string(&user_cfg)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
        parsed
            .and_then(|v| v.get("schema_version").and_then(Value::as_u64))
            != Some(PROFILE_SCHEMA_VERSION)
    } else {
        true
    };

    if needs_seed {
        let bundled = find_resource_root(app).join("configs").join(fname);
        if bundled.exists() {
            fs::copy(&bundled, &user_cfg)
                .map_err(|e| format!("Failed to seed user config from {}: {e}", bundled.display()))?;
        }
    }
    Ok(user_cfg)
}

pub fn resolve_writable_workdir(app: &AppHandle) -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(repo_root) = manifest_dir.parent() {
        if repo_root.join("models").exists() || repo_root.join("python").exists() {
            return repo_root.to_path_buf();
        }
    }
    if let Ok(data_dir) = app.path().app_data_dir() {
        let _ = fs::create_dir_all(&data_dir);
        return data_dir;
    }
    std::env::temp_dir()
}

pub fn find_sota_base_file(app: &AppHandle, rel: &str) -> Option<PathBuf> {
    let candidates = [
        resolve_writable_workdir(app).join(rel),
        find_resource_root(app).join(rel),
    ];
    candidates.into_iter().find(|c| c.exists())
}

pub fn find_python_bin(app: &AppHandle) -> String {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(repo_root) = manifest_dir.parent() {
        let venv = if cfg!(target_os = "windows") {
            repo_root.join(".venv").join("Scripts").join("python.exe")
        } else {
            repo_root.join(".venv").join("bin").join("python")
        };
        if venv.exists() {
            return venv.to_string_lossy().into_owned();
        }
    }
    let res_root = find_resource_root(app);
    let res_venv = if cfg!(target_os = "windows") {
        res_root.join(".venv").join("Scripts").join("python.exe")
    } else {
        res_root.join(".venv").join("bin").join("python")
    };
    if res_venv.exists() {
        return res_venv.to_string_lossy().into_owned();
    }
    if cfg!(target_os = "windows") {
        "python".to_string()
    } else {
        "python3".to_string()
    }
}

pub fn backend_flag(backend: &str) -> &'static str {
    match backend {
        "onnx" => "--onnx",
        "tensorrt" => "--tensorrt",
        "passthrough" => "--passthrough",
        _ => "--dsp-anime",
    }
}
