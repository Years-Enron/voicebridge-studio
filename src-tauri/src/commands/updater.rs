//! Cryptographically verified in-app auto-updater commands backed by
//! `tauri-plugin-updater` (Ed25519 Minisign + GitHub Releases `latest.json`).

use crate::state::{stop_engine_internal, stop_job_internal, AppState};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tauri::{AppHandle, Emitter, State};
use tauri_plugin_updater::UpdaterExt;

const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

#[tauri::command]
pub async fn check_for_update(app: AppHandle) -> Result<Value, String> {
    let updater = match app.updater() {
        Ok(u) => u,
        Err(e) => {
            return Ok(json!({
                "ok": true,
                "available": false,
                "offline": true,
                "current_version": CURRENT_VERSION,
                "error_detail": format!("Updater unavailable: {e}"),
            }));
        }
    };

    match updater.check().await {
        Ok(Some(update)) => {
            let pub_date = update.date.map(|d| d.to_string()).unwrap_or_default();
            let notes = update.body.clone().unwrap_or_default();
            Ok(json!({
                "ok": true,
                "available": true,
                "offline": false,
                "current_version": CURRENT_VERSION,
                "version": update.version,
                "notes": notes,
                "pub_date": pub_date,
            }))
        }
        Ok(None) => Ok(json!({
            "ok": true,
            "available": false,
            "offline": false,
            "current_version": CURRENT_VERSION,
        })),
        Err(e) => {
            // Treat network / manifest fetch errors gracefully so offline users
            // never see blocking crashes or modal dialogs.
            Ok(json!({
                "ok": true,
                "available": false,
                "offline": true,
                "current_version": CURRENT_VERSION,
                "error_detail": e.to_string(),
            }))
        }
    }
}

#[tauri::command]
pub async fn install_update(app: AppHandle, state: State<'_, AppState>) -> Result<Value, String> {
    let updater = app
        .updater()
        .map_err(|e| format!("Failed to initialize updater: {e}"))?;

    let Some(update) = updater
        .check()
        .await
        .map_err(|e| format!("Failed to check update manifest: {e}"))?
    else {
        return Ok(json!({
            "ok": false,
            "error": "Already running the latest version",
            "current_version": CURRENT_VERSION,
        }));
    };

    let target_version = update.version.clone();

    // Stop active audio sidecar (`avb_host`) and any background Python job
    // BEFORE installer execution so Windows NSIS never hits a file lock on
    // `avb_host.exe`, `onnxruntime.dll`, or `DirectML.dll`.
    let _ = app.emit(
        "update-progress",
        json!({
            "phase": "stopping_engine",
            "version": target_version,
            "downloaded": 0u64,
            "total": 0u64,
            "percent": 0u8,
        }),
    );
    stop_engine_internal(&state, Some(&app));
    stop_job_internal(&state);

    let downloaded = Arc::new(AtomicU64::new(0));
    let last_reported_pct = Arc::new(AtomicU64::new(u64::MAX));
    let downloaded_cb = downloaded.clone();
    let last_pct_cb = last_reported_pct.clone();
    let app_dl = app.clone();
    let app_fin = app.clone();
    let ver_dl = target_version.clone();
    let ver_fin = target_version.clone();

    update
        .download_and_install(
            move |chunk_len, content_length| {
                let done = downloaded_cb.fetch_add(chunk_len as u64, Ordering::Relaxed)
                    + chunk_len as u64;
                let total = content_length.unwrap_or(0);
                let pct = done
                    .saturating_mul(100)
                    .checked_div(total)
                    .unwrap_or(0)
                    .min(100);
                let prev = last_pct_cb.load(Ordering::Relaxed);
                if prev != pct || total == 0 {
                    last_pct_cb.store(pct, Ordering::Relaxed);
                    let _ = app_dl.emit(
                        "update-progress",
                        json!({
                            "phase": "downloading",
                            "version": ver_dl,
                            "downloaded": done,
                            "total": total,
                            "percent": pct,
                        }),
                    );
                }
            },
            move || {
                let _ = app_fin.emit(
                    "update-progress",
                    json!({
                        "phase": "installing",
                        "version": ver_fin,
                        "percent": 100u8,
                    }),
                );
            },
        )
        .await
        .map_err(|e| format!("Failed to download or verify signed update: {e}"))?;

    let _ = app.emit(
        "update-progress",
        json!({
            "phase": "restarting",
            "version": target_version,
            "percent": 100u8,
        }),
    );

    app.restart();
}
