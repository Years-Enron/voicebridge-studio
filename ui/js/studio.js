import { safeInvoke, showLiveError, showToast } from './ipc.js';
import { appState, VOICE_ROLES } from './state.js';

export function switchPage(name, btn) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(b => {
    b.classList.remove('active');
    b.removeAttribute('aria-current');
  });
  const target = document.getElementById('page-' + name);
  if (target) target.classList.add('active');
  if (btn) {
    btn.classList.add('active');
    btn.setAttribute('aria-current', 'page');
  }
  if (name === 'studio') drawWaveform();
}

export function setAuditionControlsDisabled(disabled) {
  appState.auditionBusy = disabled;
  const playVc = document.getElementById('playVcBtn');
  if (playVc) {
    playVc.disabled = disabled;
    playVc.textContent = disabled ? '转换中...' : '▶ 一键试听当前声色';
  }
  document.querySelectorAll('.vc-try-btn').forEach(b => { b.disabled = disabled; });
}

export function stopAuditionPlayback() {
  const player = document.getElementById('quickPlayer');
  if (player) {
    player.pause();
    player.currentTime = 0;
  }
  const stopBtn = document.getElementById('stopAudioBtn');
  if (stopBtn) stopBtn.style.display = 'none';
}

export function playAudioUrl(url, label) {
  const player = document.getElementById('quickPlayer');
  player.src = url;
  player.currentTime = 0;
  player.onended = () => {
    const sb = document.getElementById('stopAudioBtn');
    if (sb) sb.style.display = 'none';
  };
  const sb = document.getElementById('stopAudioBtn');
  if (sb) sb.style.display = 'inline-block';
  player.play().catch(() => {});
  if (label) showToast(label);
}

export function selectPresetSample(key) {
  appState.selectedPresetSample = key;
  document.getElementById('sampleMaleBtn').classList.toggle('active', key === 'male_zh');
  document.getElementById('sampleFemaleBtn').classList.toggle('active', key === 'female_zh');
  appState.lastAudition.inUrl = '';
  appState.lastAudition.outUrl = '';
  document.getElementById('activeF0Result').textContent = '点击试听查看真实 F0 偏移';
  document.getElementById('waveCaption').textContent =
    (key === 'male_zh' ? '已选内置 48 kHz 男声样本' : '已选内置 48 kHz 女声样本') + ' · 点击任意卡片「试听」即时体验';
}

export function filterRoles(cat, btn) {
  appState.currentFilter = cat;
  document.querySelectorAll('.filter-pill').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderVoiceCards();
}

export function renderVoiceCards() {
  const grid = document.getElementById('voiceGrid');
  if (!grid) return;
  grid.innerHTML = '';
  const list = appState.currentFilter === 'all' ? VOICE_ROLES : VOICE_ROLES.filter(r => r.cat === appState.currentFilter);
  for (const r of list) {
    const card = document.createElement('div');
    card.className = 'voice-card' + (r.id === appState.selectedRoleId ? ' selected' : '');
    card.tabIndex = 0;
    card.setAttribute('role', 'button');
    card.setAttribute('aria-pressed', r.id === appState.selectedRoleId ? 'true' : 'false');
    const pSign = r.pitch >= 0 ? '+' : '';
    const fSign = r.formant >= 0 ? '+' : '';
    card.innerHTML = `
      <div class="vc-top">
        <div class="vc-icon" style="background:${r.grad}">${r.icon}</div>
        <span class="vc-cat">${r.catLabel}</span>
      </div>
      <div class="vc-name">${r.name}</div>
      <div class="vc-desc">${r.desc}</div>
      <div class="vc-foot">
        <span class="vc-params">音高 ${pSign}${r.pitch} · 共振峰 ${fSign}${r.formant}</span>
        <button class="vc-try-btn" type="button" ${appState.auditionBusy ? 'disabled' : ''}>▶ 试听</button>
      </div>
    `;
    card.addEventListener('click', () => applyRole(r.id, false));
    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        applyRole(r.id, false);
      }
    });
    card.querySelector('.vc-try-btn').addEventListener('click', (e) => {
      e.stopPropagation();
      applyRole(r.id, true);
    });
    grid.appendChild(card);
  }
}

export function applyRole(roleId, autoAudition) {
  const role = VOICE_ROLES.find(r => r.id === roleId);
  if (!role) return;
  appState.selectedRoleId = role.id;
  document.getElementById('pitchSlider').value = role.pitch;
  document.getElementById('formantSlider').value = role.formant;
  document.getElementById('activeOrb').textContent = role.icon;
  document.getElementById('activeOrb').style.background = role.grad;
  document.getElementById('activeRoleName').textContent = role.name;
  document.getElementById('activeF0Result').textContent = '点击试听查看真实 F0 偏移';
  onTuneChange();
  renderVoiceCards();
  if (autoAudition) runQuickPresetAudition();
}

export function updateSliderLabels() {
  const p = parseFloat(document.getElementById('pitchSlider').value);
  const f = parseFloat(document.getElementById('formantSlider').value);
  const dw = parseFloat(document.getElementById('dryWetSlider').value);
  const g = parseFloat(document.getElementById('gainSlider').value);
  const pTxt = (p >= 0 ? '+' : '') + p.toFixed(1) + ' st';
  const fTxt = (f >= 0 ? '+' : '') + f.toFixed(2) + ' st';
  document.getElementById('pitchVal').textContent = pTxt;
  document.getElementById('formantVal').textContent = fTxt;
  document.getElementById('dryWetVal').textContent = Math.round(dw * 100) + '%';
  document.getElementById('gainVal').textContent = (g >= 0 ? '+' : '') + g.toFixed(1) + ' dB';
  document.getElementById('activePitchTag').textContent = 'Pitch ' + pTxt;
  document.getElementById('activeFormantTag').textContent = 'Formant ' + fTxt;
}

let tuneTimer = null;
export function onTuneChange() {
  updateSliderLabels();
  if (!appState.isRunning) return;
  clearTimeout(tuneTimer);
  tuneTimer = setTimeout(() => {
    safeInvoke('tune_engine', {
      args: {
        pitch: parseFloat(document.getElementById('pitchSlider').value),
        formant: parseFloat(document.getElementById('formantSlider').value),
        dry_wet: parseFloat(document.getElementById('dryWetSlider').value),
        gain_db: parseFloat(document.getElementById('gainSlider').value),
      },
    });
  }, 25);
}

export function drawWaveform() {
  const canvas = document.getElementById('waveCanvas');
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 720;
  const h = canvas.clientHeight || 54;
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const peaksOut = appState.waveMode === 'audition' && appState.lastAudition.outPeaks.length
    ? appState.lastAudition.outPeaks
    : appState.liveHistoryOut;
  const peaksIn = appState.waveMode === 'audition' && appState.lastAudition.inPeaks.length
    ? appState.lastAudition.inPeaks
    : appState.liveHistoryIn;
  const n = peaksOut.length || 72;
  const gap = w / n;
  const barW = Math.max(2, gap * 0.56);
  const midY = h / 2;

  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(w, midY);
  ctx.stroke();

  const grad = ctx.createLinearGradient(0, 0, w, 0);
  grad.addColorStop(0, '#76b900');
  grad.addColorStop(0.5, '#38bdf8');
  grad.addColorStop(1, '#a855f7');

  for (let i = 0; i < n; i++) {
    const x = i * gap + (gap - barW) / 2;
    const vIn = Math.max(0.03, Math.min(1, peaksIn[i] || 0.03));
    const vOut = Math.max(0.04, Math.min(1, peaksOut[i] || 0.04));

    const hIn = vIn * (h * 0.72);
    ctx.fillStyle = 'rgba(148, 163, 184, 0.18)';
    ctx.fillRect(x, midY - hIn / 2, barW, hIn);

    const hOut = vOut * (h * 0.82);
    ctx.fillStyle = grad;
    ctx.fillRect(x, midY - hOut / 2, barW, hOut);
  }
  ctx.restore();
}

function dbToNorm(db) {
  return Math.max(0, Math.min(1, (db + 65) / 65));
}

export function updateTelemetryUI(t) {
  appState.isRunning = !!t.running;
  appState.isBypass = !!t.bypass;

  document.getElementById('dockDot').className = 'dot' + (appState.isRunning ? ' live' : '');
  document.getElementById('dockState').textContent = appState.isRunning ? 'LIVE 运行中' : '待机 STANDBY';
  document.getElementById('dockLatency').textContent = (t.avg_hop_ms ?? 0).toFixed(2) + ' ms';
  document.getElementById('dockRtf').textContent = (t.rtf ?? 0).toFixed(3);

  const runBtn = document.getElementById('toggleRunBtn');
  runBtn.textContent = appState.isRunning ? '停止实时麦克风' : '启动实时麦克风';
  runBtn.className = appState.isRunning ? 'btn-live-main stop' : 'btn-live-main';

  const bypassBtn = document.getElementById('bypassBtn');
  const resetBtn = document.getElementById('resetBtn');
  bypassBtn.disabled = !appState.isRunning;
  resetBtn.disabled = !appState.isRunning;
  bypassBtn.textContent = appState.isBypass ? '原声: 开' : '原声对比';
  bypassBtn.className = appState.isBypass ? 'btn-ghost warn-on' : 'btn-ghost';

  const inDb = t.in_dbfs ?? -120;
  const outDb = t.out_dbfs ?? -120;
  document.getElementById('inDbVal').textContent = inDb.toFixed(1) + ' dBFS';
  document.getElementById('outDbVal').textContent = outDb.toFixed(1) + ' dBFS';
  document.getElementById('inMeter').style.width = (dbToNorm(inDb) * 100) + '%';
  document.getElementById('outMeter').style.width = (dbToNorm(outDb) * 100) + '%';

  const vadDot = document.getElementById('vadDot');
  const vadLabel = document.getElementById('vadLabel');
  if (appState.isRunning && t.vad_active) {
    vadDot.className = 'dot live';
    vadLabel.textContent = '检测到人声 · 正在转换';
  } else if (appState.isRunning) {
    vadDot.className = 'dot';
    vadLabel.textContent = '静音门控省电中';
  } else {
    vadDot.className = 'dot';
    vadLabel.textContent = '静音门控待机';
  }

  if (appState.isRunning) {
    appState.waveMode = 'live';
    appState.liveHistoryIn.shift();
    appState.liveHistoryIn.push(Math.max(0.03, dbToNorm(inDb)));
    appState.liveHistoryOut.shift();
    appState.liveHistoryOut.push(Math.max(0.03, dbToNorm(outDb)));
    drawWaveform();
  }

  if (t.last_error) showLiveError(t.last_error);
}

export async function playOriginalPreset() {
  if (appState.lastAudition.inUrl) {
    playAudioUrl(appState.lastAudition.inUrl, '正在播放：预设原声样本');
    return;
  }
  const d = await safeInvoke('get_preset_sample_audio', { presetSample: appState.selectedPresetSample });
  if (!d.ok) {
    showLiveError(d.error || '无法加载预设原声');
    return;
  }
  appState.lastAudition.inUrl = d.audio_data_url;
  appState.lastAudition.inPeaks = d.peaks || [];
  if (!appState.lastAudition.outPeaks.length) appState.lastAudition.outPeaks = d.peaks || [];
  appState.waveMode = 'audition';
  drawWaveform();
  playAudioUrl(d.audio_data_url, '正在播放：预设原声样本');
}

export async function runQuickPresetAudition() {
  if (appState.auditionBusy) return;
  setAuditionControlsDisabled(true);
  showLiveError('');
  try {
    const d = await safeInvoke('run_wav_audition', {
      args: {
        backend: appState.selectedBackend,
        preset_sample: appState.selectedPresetSample,
        pitch: parseFloat(document.getElementById('pitchSlider').value),
        formant: parseFloat(document.getElementById('formantSlider').value),
        dry_wet: parseFloat(document.getElementById('dryWetSlider').value),
        gain_db: parseFloat(document.getElementById('gainSlider').value),
      },
    });
    if (!d.ok) {
      showLiveError(d.error || '试听转换失败');
      return;
    }
    appState.lastAudition = {
      inUrl: d.in_audio_data_url,
      outUrl: d.out_audio_data_url,
      inPeaks: d.in_peaks || [],
      outPeaks: d.out_peaks || [],
    };
    appState.waveMode = 'audition';
    drawWaveform();

    const inF0 = d.in_eval?.f0?.median_hz ?? '-';
    const outF0 = d.out_eval?.f0?.median_hz ?? '-';
    const clip = d.out_eval?.clipping_ratio ?? 0;
    const rtfMatch = (d.host_log || '').match(/rtf=([\d.]+)/);
    const hopMatch = (d.host_log || '').match(/avg_hop_ms=([\d.]+)/);
    const rtfStr = rtfMatch ? Number(rtfMatch[1]).toFixed(2) : '-';
    const hopStr = hopMatch ? Number(hopMatch[1]).toFixed(1) : '-';
    document.getElementById('activeF0Result').textContent = `实测 F0: ${inF0} Hz → ${outF0} Hz · 削波 ${clip}`;
    document.getElementById('waveCaption').textContent =
      `试听 [${document.getElementById('activeRoleName').textContent}] · 耗时 ${hopStr} ms/帧 · RTF ${rtfStr}`;
    playAudioUrl(d.out_audio_data_url, `正在播放：${document.getElementById('activeRoleName').textContent}`);
  } finally {
    setAuditionControlsDisabled(false);
  }
}
