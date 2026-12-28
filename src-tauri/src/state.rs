use serde::{Deserialize, Serialize};
use std::io::Write;
use std::process::{Child, ChildStdin};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryState {
    pub running: bool,
    pub backend: String,
    pub in_dbfs: f64,
    pub out_dbfs: f64,
    pub vad_active: bool,
    pub avg_hop_ms: f64,
    pub max_hop_ms: f64,
    pub rtf: f64,
    pub hops: u64,
    pub vad_skipped: u64,
    pub overruns: u64,
    pub underruns: u64,
    pub pitch: f64,
    pub formant: f64,
    pub dry_wet: f64,
    pub gain_db: f64,
    pub bypass: bool,
    pub last_error: String,
}

impl Default for TelemetryState {
    fn default() -> Self {
        Self {
            running: false,
            backend: "idle".to_string(),
            in_dbfs: -120.0,
            out_dbfs: -120.0,
            vad_active: false,
            avg_hop_ms: 0.0,
            max_hop_ms: 0.0,
            rtf: 0.0,
            hops: 0,
            vad_skipped: 0,
            overruns: 0,
            underruns: 0,
            pitch: 9.0,
            formant: 2.5,
            dry_wet: 1.0,
            gain_db: 0.0,
            bypass: false,
            last_error: String::new(),
        }
    }
}

pub struct RunningEngine {
    pub child: Child,
    pub stdin: Option<ChildStdin>,
}

#[derive(Default)]
pub struct JobRuntime {
    pub child: Option<Child>,
    pub name: String,
    pub running: bool,
    pub exit_code: Option<i32>,
    pub logs: Vec<String>,
}

pub struct InnerState {
    pub engine: Option<RunningEngine>,
    pub telemetry: TelemetryState,
    pub job: JobRuntime,
}

#[derive(Clone)]
pub struct AppState(pub Arc<Mutex<InnerState>>);

impl Default for AppState {
    fn default() -> Self {
        Self(Arc::new(Mutex::new(InnerState {
            engine: None,
            telemetry: TelemetryState::default(),
            job: JobRuntime::default(),
        })))
    }
}

pub fn stop_engine_internal(state: &AppState, app: Option<&AppHandle>) {
    let running = {
        let mut guard = state.0.lock().unwrap();
        guard.engine.take()
    };

    if let Some(mut eng) = running {
        if let Some(mut stdin) = eng.stdin.take() {
            let _ = writeln!(stdin, "QUIT");
            let _ = stdin.flush();
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = eng.child.try_wait() {
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        let _ = eng.child.kill();
        let _ = eng.child.wait();
    }

    let snapshot = {
        let mut guard = state.0.lock().unwrap();
        guard.telemetry.running = false;
        guard.telemetry.vad_active = false;
        guard.telemetry.in_dbfs = -120.0;
        guard.telemetry.out_dbfs = -120.0;
        guard.telemetry.clone()
    };
    if let Some(a) = app {
        let _ = a.emit("telemetry", &snapshot);
    }
}

pub fn stop_job_internal(state: &AppState) {
    let mut guard = state.0.lock().unwrap();
    if let Some(mut child) = guard.job.child.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
    guard.job.running = false;
}
