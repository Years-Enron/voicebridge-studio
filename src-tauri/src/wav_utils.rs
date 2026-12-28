use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static AUDITION_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn next_audition_pair() -> Result<(PathBuf, PathBuf), String> {
    let work_dir = std::env::temp_dir().join("avb_tauri_audition");
    fs::create_dir_all(&work_dir).map_err(|e| e.to_string())?;
    let seq = AUDITION_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    Ok((
        work_dir.join(format!("in_{pid}_{seq}.wav")),
        work_dir.join(format!("out_{pid}_{seq}.wav")),
    ))
}

pub fn compute_wav_peaks(wav_bytes: &[u8], num_bars: usize) -> Vec<f32> {
    if wav_bytes.len() <= 44 || num_bars == 0 {
        return vec![0.0; num_bars];
    }
    let mut pos = 12usize;
    let mut data_slice: &[u8] = &wav_bytes[44..];
    while pos + 8 <= wav_bytes.len() {
        let sz = u32::from_le_bytes([
            wav_bytes[pos + 4],
            wav_bytes[pos + 5],
            wav_bytes[pos + 6],
            wav_bytes[pos + 7],
        ]) as usize;
        let body = pos + 8;
        if body + sz > wav_bytes.len() {
            break;
        }
        if &wav_bytes[pos..pos + 4] == b"data" {
            data_slice = &wav_bytes[body..body + sz];
            break;
        }
        pos = body + sz + (sz & 1);
    }
    let total_samples = data_slice.len() / 2;
    if total_samples == 0 {
        return vec![0.0; num_bars];
    }
    let step = (total_samples / num_bars).max(1);
    let mut peaks = Vec::with_capacity(num_bars);
    for b in 0..num_bars {
        let start = b * step;
        let end = ((b + 1) * step).min(total_samples);
        let mut max_v = 0.0f32;
        for i in start..end {
            let s = i16::from_le_bytes([data_slice[i * 2], data_slice[i * 2 + 1]]) as f32 / 32768.0;
            let a = s.abs();
            if a > max_v {
                max_v = a;
            }
        }
        peaks.push((max_v * 100.0).round() / 100.0);
    }
    peaks
}

pub fn write_synthetic_voice_wav(path: &Path) -> Result<(), String> {
    let sr: u32 = 48000;
    let num_samples = (sr * 3) as usize;
    let data_bytes = (num_samples * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&sr.to_le_bytes());
    buf.extend_from_slice(&(sr * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    let two_pi = std::f64::consts::TAU;
    for i in 0..num_samples {
        let t = (i as f64) / (sr as f64);
        let f0 = 195.0 + 30.0 * (two_pi * 1.4 * t).sin();
        let s = 0.28 * (two_pi * f0 * t).sin()
            + 0.14 * (two_pi * 2.0 * f0 * t).sin()
            + 0.07 * (two_pi * 3.0 * f0 * t).sin();
        let pcm = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&pcm.to_le_bytes());
    }
    fs::write(path, buf).map_err(|e| format!("Failed to write synthetic WAV: {e}"))
}
