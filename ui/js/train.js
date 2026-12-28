import { t } from './i18n.js';
import { safeInvoke, showLiveError, showToast } from './ipc.js';
import { appState } from './state.js';
import { onTuneChange, playAudioUrl } from './studio.js';

export function startJobPolling() {
  pollJob();
  if (appState.jobPollTimer) return;
  appState.jobPollTimer = setInterval(async () => {
    const running = await pollJob();
    if (!running) {
      clearInterval(appState.jobPollTimer);
      appState.jobPollTimer = null;
    }
  }, 1200);
}

export async function runTargetCurator() {
  const btn = document.getElementById('curateBtn');
  const box = document.getElementById('curateResultBox');
  const badge = document.getElementById('curateRegimeBadge');
  btn.disabled = true;
  btn.textContent = t('btn_curating');
  showLiveError('');
  try {
    const d = await safeInvoke('curate_target_audio', {
      args: {
        target_path: document.getElementById('targetInputPath').value,
        out_dir: document.getElementById('curatedOutDir').value,
      },
    });
    if (!d.ok) {
      showLiveError(d.error || '目标音频质检失败');
      return;
    }
    appState.curateState.report = d;
    appState.curateState.goldenAudioUrl = d.golden_audio_data_url || '';
    badge.textContent = d.regime_label || d.regime;
    const tp = d.target_profile || {};
    const warnHtml = (d.warnings && d.warnings.length)
      ? `<div style="margin-top:6px;color:#fde68a;">⚠ ${d.warnings.join('；')}</div>` : '';
    box.style.display = 'block';
    box.innerHTML =
      `<b>${d.regime_label}</b><br/>` +
      `原始时长 ${d.raw_duration_sec}s → 有效纯净人声 <b>${d.effective_clean_sec}s</b>（${d.segment_count} 切片 + ${d.augmented_count} 音高增强切片） · ` +
      `信噪比 ${d.mean_snr_db} dB · 音素多样性 ${d.phonetic_diversity_score}/100<br/>` +
      `目标生理声纹：<b>${tp.voice_class_label || '-'}</b> · 基频 ${tp.f0_median_hz} Hz（${tp.f0_p10_hz}–${tp.f0_p90_hz} Hz）· 声道 ${tp.vtl_cm} cm<br/>` +
      `策略建议：${d.recommendation}${warnHtml}`;

    if (appState.curateState.goldenAudioUrl) {
      document.getElementById('playGoldenBtn').style.display = 'inline-block';
    }
    if (d.golden_ref_wav) {
      document.getElementById('alignTargetWav').value = d.golden_ref_wav;
    }
    if (d.regime === 'regime_C_fewshot') {
      document.getElementById('adaptiveRegime').value = 'fewshot';
    } else if (d.regime === 'regime_D_fulltune') {
      document.getElementById('adaptiveRegime').value = 'fulltune';
    }
    showToast(`目标质检完成：推荐 ${d.regime_label}`);
  } finally {
    btn.disabled = false;
    btn.textContent = t('btn_curate');
  }
}

export function playGoldenTarget() {
  if (!appState.curateState.goldenAudioUrl) {
    showToast('请先执行目标音频质检');
    return;
  }
  playAudioUrl(appState.curateState.goldenAudioUrl, '正在播放：自动提纯的 12 秒黄金目标参考段');
}

export async function runDualAlignment() {
  const btn = document.getElementById('alignBtn');
  const box = document.getElementById('alignResultBox');
  const badge = document.getElementById('alignModeBadge');
  btn.disabled = true;
  btn.textContent = t('btn_aligning');
  showLiveError('');
  try {
    const d = await safeInvoke('align_source_and_target', {
      args: {
        source_wav: document.getElementById('alignSourceWav').value,
        target_wav: document.getElementById('alignTargetWav').value,
        is_parallel: !!document.getElementById('alignParallelChk').checked,
        out_dir: 'data/alignment',
      },
    });
    if (!d.ok) {
      showLiveError(d.error || '双端声学对齐失败');
      return;
    }
    appState.alignState.report = d;
    appState.alignState.adapterPt = d.adapter_pt || '';
    badge.textContent = d.alignment_mode || 'aligned';
    const fm = d.feature_metrics || {};
    const extra = d.alignment_mode === 'parallel_dtw_ridge_768'
      ? `平行 DTW 对齐帧=${fm.aligned_pairs} · 验证集音素余弦相似度 ${fm.val_cosine_before} → ${fm.val_cosine_after} (${fm.cosine_gain >= 0 ? '+' : ''}${fm.cosine_gain})`
      : `非平行源偏差白化 α=${fm.whitening_alpha ?? 0.3} · 偏移 L2=${fm.mean_shift_l2 ?? '-'}`;
    box.style.display = 'block';
    box.innerHTML = `<b>${d.summary}</b><br/>${extra}<br/>适配器已保存：<code>${d.adapter_pt || '-'}</code>（后续训练或导出 ONNX 将自动以 0 ms 开销代数融合进声码器）`;
    document.getElementById('applyAlignBtn').style.display = 'inline-block';
    showToast('双端声学与 768 维特征对齐完成');
  } finally {
    btn.disabled = false;
    btn.textContent = t('btn_align');
  }
}

export async function applyAlignmentToStudio() {
  const ct = appState.alignState.report?.calibrated_tuning;
  if (!ct) return;
  document.getElementById('pitchSlider').value = ct.pitch_shift_semitones;
  document.getElementById('formantSlider').value = ct.formant_shift_semitones;
  document.getElementById('gainSlider').value = ct.output_gain_db ?? 0.0;
  document.getElementById('activeRoleName').textContent = '双端对齐 · 目标专属音色';
  document.getElementById('activeF0Result').textContent = `安全音域 ${ct.f0_min_hz}–${ct.f0_max_hz} Hz · 清辅音保护 ${ct.protect_voiceless}`;
  onTuneChange();
  await safeInvoke('save_config', { args: ct });
  showToast('已将双端分位数移调、安全音域钳位与清辅音保护写入配置');
}

export async function startJob(kind) {
  let outDir = document.getElementById('trtOutDir').value;
  if (kind === 'download_sota') outDir = 'models/sota_bases';
  else if (kind === 'export_rvc_v2' || kind === 'train_adaptive_rvc') outDir = document.getElementById('onnxOutDir').value;

  const d = await safeInvoke('start_job', {
    args: {
      kind,
      curated_dir: document.getElementById('curatedOutDir').value,
      regime: document.getElementById('adaptiveRegime').value,
      epochs: parseInt(document.getElementById('trainEpochs').value, 10) || 0,
      batch_size: parseInt(document.getElementById('trainBatch').value, 10) || 4,
      device: document.getElementById('trainDevice').value,
      out_pth: document.getElementById('outPthPath').value,
      out_dir: outDir,
      onnx_dir: document.getElementById('onnxOutDir').value,
      rvc_pth: document.getElementById('rvcPthPath').value,
      speaker_id: parseInt(document.getElementById('rvcSpeakerId').value, 10) || 0,
      alignment_pt: appState.alignState.adapterPt || '',
      source_wav: document.getElementById('alignSourceWav').value,
      ref_wav: document.getElementById('alignTargetWav').value,
      pitch: parseFloat(document.getElementById('pitchSlider').value) || 0,
    },
  });
  if (!d.ok) {
    showToast(d.error || '任务启动失败');
    return;
  }
  showToast(t('toast_job_started', { kind }));
  document.getElementById('jobConsole').scrollIntoView({ behavior: 'smooth', block: 'center' });
  startJobPolling();
}

export async function stopJob() {
  await safeInvoke('stop_job');
  showToast(t('toast_job_stopped'));
  pollJob();
}

export async function pollJob() {
  const d = await safeInvoke('get_job_status');
  const lbl = document.getElementById('jobStateLabel');
  lbl.textContent = d.running
    ? t('job_running', { job: d.job })
    : (d.job ? t('job_done', { job: d.job, code: d.exit_code }) : t('job_idle'));
  if (d.logs && d.logs.length) {
    const pre = document.getElementById('jobConsole');
    pre.textContent = d.logs.join('\n');
    pre.scrollTop = pre.scrollHeight;
  }
  return !!d.running;
}
