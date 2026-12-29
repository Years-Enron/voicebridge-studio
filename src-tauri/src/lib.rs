mod commands;
mod paths;
mod state;
mod wav_utils;

use crate::commands::{audio, audition, preflight, system, training, updater, voice_dna};
use crate::state::{stop_engine_internal, stop_job_internal, AppState};
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{Manager, RunEvent};

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app_state = AppState::default();
    let exit_state = app_state.clone();

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(app_state)
        .setup(|app| {
            let show_i = MenuItem::with_id(app, "show", "显示主窗口", true, None::<&str>)?;
            let stop_i = MenuItem::with_id(app, "stop_audio", "停止实时变声", true, None::<&str>)?;
            let quit_i = MenuItem::with_id(app, "quit", "退出 VoiceBridge Studio", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show_i, &stop_i, &quit_i])?;

            let mut tray = TrayIconBuilder::new()
                .menu(&menu)
                .tooltip("VoiceBridge Studio")
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => {
                        if let Some(w) = app.get_webview_window("main") {
                            let _ = w.show();
                            let _ = w.set_focus();
                        }
                    }
                    "stop_audio" => {
                        let st = app.state::<AppState>();
                        stop_engine_internal(&st, Some(app));
                    }
                    "quit" => {
                        let st = app.state::<AppState>();
                        stop_engine_internal(&st, Some(app));
                        stop_job_internal(&st);
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        if let Some(w) = tray.app_handle().get_webview_window("main") {
                            let _ = w.show();
                            let _ = w.set_focus();
                        }
                    }
                });

            if let Some(icon) = app.default_window_icon().cloned() {
                tray = tray.icon(icon);
            }
            let _ = tray.build(app)?;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            audio::get_status,
            audio::list_devices,
            audio::start_engine,
            audio::stop_engine,
            audio::tune_engine,
            audio::reset_engine,
            audio::save_config,
            audio::run_benchmark,
            audition::run_wav_audition,
            audition::get_preset_sample_audio,
            voice_dna::record_user_voice,
            voice_dna::analyze_and_generate_voices,
            voice_dna::get_saved_voice_dna,
            voice_dna::get_phonetic_prompts,
            training::curate_target_audio,
            training::align_source_and_target,
            training::start_job,
            training::stop_job,
            training::get_job_status,
            preflight::run_preflight_check,
            preflight::open_os_audio_settings,
            preflight::setup_virtual_mic,
            system::pick_path,
            updater::check_for_update,
            updater::install_update,
        ])
        .build(tauri::generate_context!())
        .expect("error while building VoiceBridge Studio Tauri application");

    app.run(move |app_handle, event| {
        if let RunEvent::Exit = event {
            stop_engine_internal(&exit_state, Some(app_handle));
            stop_job_internal(&exit_state);
        }
    });
}
