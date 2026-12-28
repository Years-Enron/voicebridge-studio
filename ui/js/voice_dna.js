import { t } from './i18n.js';
import { safeInvoke, showLiveError, showToast } from './ipc.js';
import { appState } from './state.js';
import { onTuneChange, playAudioUrl, setAuditionControlsDisabled, stopAuditionPlayback, switchPage } from './studio.js';

export function getActivePromptTier() {
  const tiers = appState.promptCatalog.tiers || [];
  return tiers.find(t => t.id === appState.activePromptTierId) || tiers[0] || {
    id: 'tier1_core_15s',
    duration_sec: 15,
    purpose: '闭合元音三角 /a,i,u,y/、四声极值与清擦送气音，同时支持双端平行 DTW 对齐',
    segments: [
      { label: '句 1 · 平静陈述', tags: ['基频中心', '元音三角'], text: '你好，今天天气特别清朗，微风吹过银杏树叶，沙沙作响。我和朋友在湖边喝热茶、吃烤鱼，聊起去年夏天的趣事。' },
      { label: '句 2 · 情绪起伏', tags: ['高音上扬 ↗', '清擦送气'], text: '（轻笑）哇，真的吗？你确定明天七点十五分出发，不怕起不来啊？哎——那我可要提前设好闹钟，绝不迟到！' },
    ],
  };
}

export function renderPrompter() {
  const tier = getActivePromptTier();
  const box = document.getElementById('prompterBox');
  if (!box) return;
  document.getElementById('promptTier1Btn')?.classList.toggle('active', tier.id === 'tier1_core_15s');
  document.getElementById('promptTier2Btn')?.classList.toggle('active', tier.id === 'tier2_extended_45s');
  const purp = document.getElementById('promptPurpose');
  if (purp) purp.textContent = tier.purpose || '';
  const recBtn = document.getElementById('dnaRecordBtn');
  if (recBtn && !recBtn.disabled) {
    recBtn.textContent = t('dna_record_btn', { sec: tier.duration_sec });
  }
  box.innerHTML = '';
  for (const seg of (tier.segments || [])) {
    const div = document.createElement('div');
    div.className = 'prompter-seg';
    const tagsHtml = (seg.tags || []).map(t => `<span class="tag-pill">${t}</span>`).join('');
    div.innerHTML = `
      <div class="prompter-seg-head"><b>${seg.label}</b>${tagsHtml}</div>
      <div class="prompter-seg-text">${seg.text}</div>
    `;
    box.appendChild(div);
  }
}

export function selectPromptTier(tierId) {
  appState.activePromptTierId = tierId;
  renderPrompter();
}

export async function loadPhoneticPrompts() {
  const d = await safeInvoke('get_phonetic_prompts');
  if (d && d.ok && Array.isArray(d.tiers)) {
    appState.promptCatalog = d;
  }
  renderPrompter();
}

export function updateDnaSliderLabels() {
  const nat = Math.round(parseFloat(document.getElementById('dnaNatSlider').value) * 100);
  const warm = Math.round(parseFloat(document.getElementById('dnaWarmSlider').value) * 100);
  const bright = Math.round(parseFloat(document.getElementById('dnaBrightSlider').value) * 100);
  document.getElementById('dnaNatVal').textContent = `${nat}%`;
  document.getElementById('dnaWarmVal').textContent = `${warm >= 0 ? '+' : ''}${warm}%`;
  document.getElementById('dnaBrightVal').textContent = `${bright >= 0 ? '+' : ''}${bright}%`;
}

export function playDnaSourceAudio() {
  if (!appState.dnaState.sourceAudioUrl) {
    showToast('当前尚未加载声纹样本');
    return;
  }
  playAudioUrl(appState.dnaState.sourceAudioUrl, '正在回放：声纹采集原声');
}

export async function recordAndAnalyzeVoice() {
  const tier = getActivePromptTier();
  const durSec = Number(tier.duration_sec) || 15;
  const btn = document.getElementById('dnaRecordBtn');
  const prog = document.getElementById('dnaProgress');
  const fill = document.getElementById('dnaProgressFill');
  stopAuditionPlayback();
  if (appState.isRunning && typeof window.toggleEngine === 'function') {
    await window.toggleEngine();
  }

  btn.disabled = true;
  btn.textContent = t('dna_recording_btn', { sec: durSec });
  prog.style.display = 'block';
  fill.style.width = '0%';
  const t0 = Date.now();
  const timer = setInterval(() => {
    const pct = Math.min(98, ((Date.now() - t0) / (durSec * 1000)) * 100);
    fill.style.width = pct + '%';
  }, 100);

  try {
    const rec = await safeInvoke('record_user_voice', {
      args: { input_device: document.getElementById('inputDevice').value, duration_sec: durSec },
    });
    clearInterval(timer);
    fill.style.width = '100%';
    if (!rec.ok) {
      showLiveError(rec.error || '麦克风采集失败');
      return;
    }
    appState.dnaState.sourceWav = rec.wav_path;
    appState.dnaState.sourceAudioUrl = rec.audio_data_url;
    appState.dnaState.presetKey = '';
    const alignSrc = document.getElementById('alignSourceWav');
    if (alignSrc) alignSrc.value = rec.wav_path;
    showToast(`${durSec} 秒声纹采集完成，正在分析元音共振峰与声道长度...`);
    await runDnaAnalysis({ wav_path: rec.wav_path });
  } finally {
    clearInterval(timer);
    btn.disabled = false;
    renderPrompter();
    setTimeout(() => { prog.style.display = 'none'; }, 500);
  }
}

export async function analyzeVoiceSource(presetKey) {
  appState.dnaState.presetKey = presetKey;
  appState.dnaState.sourceWav = '';
  await runDnaAnalysis({ preset_sample: presetKey });
}

export async function regenerateDnaVoices() {
  if (!appState.dnaState.sourceWav && !appState.dnaState.presetKey) {
    await analyzeVoiceSource('male_zh');
    return;
  }
  await runDnaAnalysis(
    appState.dnaState.sourceWav
      ? { wav_path: appState.dnaState.sourceWav }
      : { preset_sample: appState.dnaState.presetKey }
  );
}

export async function runDnaAnalysis(sourceArg) {
  const regenBtn = document.getElementById('dnaRegenBtn');
  regenBtn.disabled = true;
  regenBtn.textContent = t('dna_analyzing');
  showLiveError('');
  try {
    const d = await safeInvoke('analyze_and_generate_voices', {
      args: {
        ...sourceArg,
        naturalness: parseFloat(document.getElementById('dnaNatSlider').value),
        warmth: parseFloat(document.getElementById('dnaWarmSlider').value),
        brightness: parseFloat(document.getElementById('dnaBrightSlider').value),
      },
    });
    if (!d.ok) {
      showLiveError(d.error || '声纹分析失败');
      return;
    }
    appState.dnaState.profile = d.profile;
    appState.dnaState.voices = d.voices || [];
    if (d.source_wav) appState.dnaState.sourceWav = d.source_wav;
    if (d.audio_data_url) appState.dnaState.sourceAudioUrl = d.audio_data_url;
    renderVoiceDna();
    showToast(`声纹建模完成：识别为「${d.profile.voice_class_label}」，已生成 ${appState.dnaState.voices.length} 款专属自然音色`);
  } finally {
    regenBtn.disabled = false;
    regenBtn.textContent = t('dna_regen');
  }
}

export function renderVoiceDna() {
  const pr = appState.dnaState.profile;
  if (!pr) return;
  document.getElementById('dnaProfilePanel').style.display = 'block';
  document.getElementById('dnaVoicesEmpty').style.display = 'none';
  if (appState.dnaState.sourceAudioUrl) document.getElementById('dnaPlayRawBtn').style.display = 'inline-block';

  document.getElementById('dnaSourceBadge').textContent = `已建模 · ${pr.duration_sec}s (${pr.f0_method})`;
  document.getElementById('dnaClassLabel').textContent = pr.voice_class_label;
  document.getElementById('dnaMethodLabel').textContent = `浊音占比 ${Math.round((pr.voiced_ratio || 0) * 100)}%`;
  document.getElementById('dnaF0Med').textContent = `${pr.f0_median_hz} Hz`;
  document.getElementById('dnaF0Range').textContent = `音域 ${pr.f0_p10_hz}–${pr.f0_p90_hz} Hz`;
  document.getElementById('dnaVtl').textContent = `${pr.vtl_cm} cm`;
  document.getElementById('dnaFormants').textContent = `F1 ${Math.round(pr.f1_hz)} / F2 ${Math.round(pr.f2_hz)} / F3 ${Math.round(pr.f3_hz)}`;
  document.getElementById('dnaHnr').textContent = `${pr.hnr_db} dB`;
  document.getElementById('dnaCentroid').textContent = `质心 ${Math.round(pr.centroid_hz)} Hz`;
  document.getElementById('dnaVad').textContent = `${pr.recommended_vad_open_dbfs} dBFS`;
  document.getElementById('dnaGain').textContent = `底噪 ${pr.noise_floor_dbfs} · 建议增益 ${pr.recommended_gain_db >= 0 ? '+' : ''}${pr.recommended_gain_db} dB`;

  const grid = document.getElementById('dnaVoiceGrid');
  grid.innerHTML = '';
  for (const v of appState.dnaState.voices) {
    const card = document.createElement('div');
    card.className = 'dna-card';
    const pSign = v.pitch >= 0 ? '+' : '';
    const fSign = v.formant >= 0 ? '+' : '';
    card.innerHTML = `
      <div class="dna-card-head">
        <div style="display:flex;align-items:center;gap:10px;">
          <div class="vc-icon" style="background:${v.grad}">${v.icon}</div>
          <div>
            <div class="vc-name">${v.name}</div>
            <div style="font-size:11px;color:var(--text-3);font-family:var(--mono);">${t('dna_card_meta', { p: `${pSign}${v.pitch}`, f: `${fSign}${v.formant}`, f0: v.target_f0_hz })}</div>
          </div>
        </div>
        <span class="dna-score">${t('dna_score', { score: v.naturalness_score })}</span>
      </div>
      <div class="vc-desc" style="min-height:auto;">${v.desc}</div>
      <div class="dna-reason">${v.reason}</div>
      <div class="dna-card-actions">
        <button class="btn-play-vc" type="button" data-act="audition">${t('dna_btn_audition')}</button>
        <button class="btn-sec" type="button" data-act="apply">${t('dna_btn_apply')}</button>
        <button class="btn-sec" type="button" data-act="export">${t('dna_btn_export')}</button>
      </div>
    `;
    card.querySelector('[data-act="audition"]').addEventListener('click', (e) => auditionDnaVoice(v, e.currentTarget));
    card.querySelector('[data-act="apply"]').addEventListener('click', () => applyDnaVoiceToStudio(v));
    card.querySelector('[data-act="export"]').addEventListener('click', () => exportDnaRvcVoice(v));
    grid.appendChild(card);
  }
}

async function auditionDnaVoice(v, btn) {
  if (appState.auditionBusy) return;
  setAuditionControlsDisabled(true);
  const oldTxt = btn.textContent;
  btn.disabled = true;
  btn.textContent = t('dna_btn_synth');
  try {
    const d = await safeInvoke('run_wav_audition', {
      args: {
        backend: appState.selectedBackend,
        preset_sample: appState.dnaState.sourceWav ? 'custom' : (appState.dnaState.presetKey || 'male_zh'),
        in_wav: appState.dnaState.sourceWav || '',
        pitch: v.pitch,
        formant: v.formant,
        dry_wet: 1.0,
        gain_db: v.gain_db ?? 0.0,
      },
    });
    if (!d.ok) {
      showLiveError(d.error || '专属音色试听失败');
      return;
    }
    playAudioUrl(d.out_audio_data_url, `试听专属音色：${v.name} (实测 F0: ${d.out_eval?.f0?.median_hz ?? '-'} Hz)`);
  } finally {
    btn.disabled = false;
    btn.textContent = oldTxt;
    setAuditionControlsDisabled(false);
  }
}

async function applyDnaVoiceToStudio(v) {
  document.getElementById('pitchSlider').value = v.pitch;
  document.getElementById('formantSlider').value = v.formant;
  document.getElementById('gainSlider').value = v.gain_db ?? 0.0;
  document.getElementById('activeOrb').textContent = v.icon;
  document.getElementById('activeOrb').style.background = v.grad;
  document.getElementById('activeRoleName').textContent = v.name;
  document.getElementById('activeF0Result').textContent = `专属校准目标 ${v.target_f0_hz} Hz · 自然度 ${v.naturalness_score}`;
  onTuneChange();

  const pr = appState.dnaState.profile || {};
  await safeInvoke('save_config', {
    args: {
      pitch_shift_semitones: v.pitch,
      formant_shift_semitones: v.formant,
      f0_variance_scale: v.f0_variance_scale,
      dry_wet_mix: 1.0,
      output_gain_db: v.gain_db ?? 0.0,
      vad_open_dbfs: pr.recommended_vad_open_dbfs,
      vad_close_dbfs: pr.recommended_vad_close_dbfs,
    },
  });
  switchPage('studio', document.querySelectorAll('.nav-item')[0]);
  showToast(`已将「${v.name}」参数与推荐 VAD 门限写入工作台`);
}

async function exportDnaRvcVoice(v) {
  const mixJson = JSON.stringify(v.speaker_mix || {});
  switchPage('train', document.querySelectorAll('.nav-item')[3]);
  const d = await safeInvoke('start_job', {
    args: {
      kind: 'export_rvc_v2',
      rvc_pth: document.getElementById('rvcPthPath').value,
      speaker_id: 12,
      speaker_mix: mixJson,
      out_dir: 'models/sota_rvc_onnx',
    },
  });
  if (!d.ok) {
    showLiveError(d.error || '导出专属 RVC v2 失败');
    return;
  }
  showToast(`开始融合导出「${v.name}」专属 256 维 RVC v2 模型...`);
  document.getElementById('jobConsole').scrollIntoView({ behavior: 'smooth', block: 'center' });
  if (typeof window.startJobPolling === 'function') window.startJobPolling();
}
