#[cfg(target_os = "windows")]
use crate::paths::apply_no_window;
use serde::Deserialize;
use serde_json::{json, Value};
use std::process::Command;

#[derive(Deserialize)]
pub struct PickPathArgs {
    pub mode: Option<String>,
    pub title: Option<String>,
}

#[tauri::command]
pub async fn pick_path(args: PickPathArgs) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let is_dir = args.mode.as_deref() == Some("dir");
        let title = args
            .title
            .unwrap_or_else(|| if is_dir { "选择目录".into() } else { "选择文件".into() })
            .replace(['"', '\'', '\\'], "");

        #[cfg(target_os = "macos")]
        let output = {
            let script = if is_dir {
                format!("POSIX path of (choose folder with prompt \"{title}\")")
            } else {
                format!("POSIX path of (choose file with prompt \"{title}\")")
            };
            Command::new("osascript").args(["-e", &script]).output()
        };

        #[cfg(target_os = "windows")]
        let output = {
            let ps = if is_dir {
                format!(
                    "Add-Type -AssemblyName System.Windows.Forms; \
                     $d = New-Object System.Windows.Forms.FolderBrowserDialog; \
                     $d.Description = '{title}'; \
                     if ($d.ShowDialog() -eq 'OK') {{ Write-Output $d.SelectedPath }}"
                )
            } else {
                format!(
                    "Add-Type -AssemblyName System.Windows.Forms; \
                     $d = New-Object System.Windows.Forms.OpenFileDialog; \
                     $d.Title = '{title}'; \
                     if ($d.ShowDialog() -eq 'OK') {{ Write-Output $d.FileName }}"
                )
            };
            let mut cmd = Command::new("powershell");
            apply_no_window(&mut cmd);
            cmd.args(["-NoProfile", "-STA", "-Command", &ps]).output()
        };

        #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
        let output = {
            let mut cmd = Command::new("zenity");
            cmd.arg("--file-selection").args(["--title", &title]);
            if is_dir {
                cmd.arg("--directory");
            }
            cmd.output()
        };

        match output {
            Ok(out) if out.status.success() => {
                let picked = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if picked.is_empty() {
                    Ok(json!({ "ok": false, "cancelled": true }))
                } else {
                    Ok(json!({ "ok": true, "path": picked }))
                }
            }
            Ok(_) => Ok(json!({ "ok": false, "cancelled": true })),
            Err(e) => Ok(json!({ "ok": false, "error": format!("无法打开系统选择器: {e}") })),
        }
    })
    .await
    .map_err(|e| e.to_string())?
}
