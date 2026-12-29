import { t } from './i18n.js';
import { safeInvoke, showLiveError, showToast } from './ipc.js';
import { appState } from './state.js';
import { stopAuditionPlayback } from './studio.js';

export function selectBackend(el) {
  document.querySelectorAll('.engine-pill').forEach(p => p.classList.remove('selected'));
  el.classList.add('selected');
  const nextBackend = el.dataset.backend;
  const changed = nextBackend !== appState.selectedBackend;
  appState.selectedBackend = nextBackend;
  if (appState.isRunning && changed) {
    showToast(t('toast_backend_restart', { backend: appState.selectedBackend.toUpperCase() }));
  } else {
    document.getElementById('dockEngineTag').textContent = appState.selectedBackend.toUpperCase();
  }
}

export async function refreshDevices() {
  const data = await safeInvoke('list_devices');
  const inSel = document.getElementById('inputDevice');
  const outSel = document.getElementById('outputDevice');
  inSel.innerHTML = `<option value="default">${t('dev_default_in')}</option>`;
  outSel.innerHTML = `<option value="default">${t('dev_default_out')}</option>`;
  if (data.ok && Array.isArray(data.devices)) {
    const badge = document.getElementById('platformBadge');
    badge.removeAttribute('data-i18n');
    badge.textContent = data.platform;
    for (const d of data.devices) {
      const opt = document.createElement('option');
      opt.value = d.name;
      opt.textContent = `${d.name} (${d.sample_rate} Hz, ${d.channels} ch)`;
      if (d.is_capture) inSel.appendChild(opt);
      else outSel.appendChild(opt);
    }
  } else if (data.error) {
    showLiveError(data.error);
  }
}

export async function toggleEngine() {
  if (appState.engineBusy) return;
  appState.engineBusy = true;
  const runBtn = document.getElementById('toggleRunBtn');
  runBtn.disabled = true;
  showLiveError('');
  try {
    if (appState.isRunning) {
      await safeInvoke('stop_engine');
      document.getElementById('dockEngineTag').textContent = appState.selectedBackend.toUpperCase();
      return;
    }
    stopAuditionPlayback();
    document.getElementById('dockEngineTag').textContent = appState.selectedBackend.toUpperCase();
    const data = await safeInvoke('start_engine', {
      args: {
        backend: appState.selectedBackend,
        input_device: document.getElementById('inputDevice').value,
        output_device: document.getElementById('outputDevice').value,
        pitch: parseFloat(document.getElementById('pitchSlider').value),
        formant: parseFloat(document.getElementById('formantSlider').value),
        dry_wet: parseFloat(document.getElementById('dryWetSlider').value),
        gain_db: parseFloat(document.getElementById('gainSlider').value),
        denoise: parseFloat(document.getElementById('denoiseSlider')?.value ?? '0.0'),
        target_ref: document.getElementById('seedvcRefPath')?.value?.trim() || undefined,
        diffusion_steps: parseInt(document.getElementById('seedvcStepsSlider')?.value ?? '6', 10),
      },
    });
    if (!data.ok) {
      showLiveError(data.error || '启动失败');
    }
  } finally {
    appState.engineBusy = false;
    runBtn.disabled = false;
  }
}

export async function toggleBypass() {
  if (!appState.isRunning) return;
  await safeInvoke('tune_engine', { args: { bypass: !appState.isBypass } });
}

export async function sendReset() {
  if (!appState.isRunning) return;
  await safeInvoke('reset_engine');
  showToast(t('toast_reset'));
}

export async function saveCurrentConfig() {
  const data = await safeInvoke('save_config', {
    args: {
      pitch_shift_semitones: parseFloat(document.getElementById('pitchSlider').value),
      formant_shift_semitones: parseFloat(document.getElementById('formantSlider').value),
      dry_wet_mix: parseFloat(document.getElementById('dryWetSlider').value),
      output_gain_db: parseFloat(document.getElementById('gainSlider').value),
      denoise_strength: parseFloat(document.getElementById('denoiseSlider')?.value ?? '0.7'),
      input_device_match: document.getElementById('inputDevice').value,
      output_device_match: document.getElementById('outputDevice').value,
    },
  });
  showToast(data.ok ? t('toast_saved') : t('toast_save_fail', { err: data.error }));
}

export async function runBenchmark() {
  if (appState.benchBusy) return;
  appState.benchBusy = true;
  const btn = document.getElementById('benchRunBtn');
  const out = document.getElementById('benchOut');
  btn.disabled = true;
  const hops = appState.selectedBackend === 'seed-vc'
    ? 8
    : (appState.selectedBackend === 'onnx' ? 30 : 120);
  out.textContent = t('bench_running', { backend: appState.selectedBackend, hops });
  try {
    const d = await safeInvoke('run_benchmark', { backend: appState.selectedBackend, hops });
    if (!d.ok) {
      out.textContent = '[ERROR]\n' + (d.error || '压测失败');
      return;
    }
    out.textContent =
      `后端引擎      : ${d.backend}\n` +
      `单帧时间预算  : ${Number(d.hop_budget_ms).toFixed(1)} ms\n` +
      `平均单帧耗时  : ${Number(d.avg_hop_ms).toFixed(3)} ms\n` +
      `P95 单帧耗时  : ${Number(d.p95_hop_ms).toFixed(3)} ms\n` +
      `最大单帧耗时  : ${Number(d.max_hop_ms).toFixed(3)} ms\n` +
      `实时率 (RTF)  : ${Number(d.rtf).toFixed(4)}\n` +
      `实时判定      : ${d.realtime_verdict}`;
  } finally {
    appState.benchBusy = false;
    btn.disabled = false;
  }
}

export async function runCustomAudition() {
  const btn = document.getElementById('customAuditionBtn');
  const customPath = document.getElementById('inWavPath').value.trim();
  const rep = document.getElementById('auditionReport');
  document.getElementById('customAuditionPlayers').style.display = 'block';
  rep.textContent = '正在执行 48 kHz 实时流式转换...';
  btn.disabled = true;
  try {
    const d = await safeInvoke('run_wav_audition', {
      args: {
        backend: appState.selectedBackend,
        preset_sample: customPath ? 'custom' : 'tts',
        tts_text: document.getElementById('ttsText').value,
        in_wav: customPath,
        pitch: parseFloat(document.getElementById('pitchSlider').value),
        formant: parseFloat(document.getElementById('formantSlider').value),
        dry_wet: parseFloat(document.getElementById('dryWetSlider').value),
        gain_db: parseFloat(document.getElementById('gainSlider').value),
        denoise: parseFloat(document.getElementById('denoiseSlider')?.value ?? '0.0'),
        target_ref: document.getElementById('seedvcRefPath')?.value?.trim() || undefined,
        diffusion_steps: parseInt(document.getElementById('seedvcStepsSlider')?.value ?? '10', 10),
      },
    });
    if (!d.ok) {
      rep.textContent = '[ERROR] ' + (d.error || '转换失败');
      return;
    }
    document.getElementById('audioIn').src = d.in_audio_data_url;
    document.getElementById('audioOut').src = d.out_audio_data_url;
    rep.textContent =
      `${d.host_log}\n` +
      `输入中位 F0 : ${d.in_eval?.f0?.median_hz ?? '-'} Hz\n` +
      `输出中位 F0 : ${d.out_eval?.f0?.median_hz ?? '-'} Hz\n` +
      `输出削波比  : ${d.out_eval?.clipping_ratio ?? '-'}`;
  } finally {
    btn.disabled = false;
  }
}
