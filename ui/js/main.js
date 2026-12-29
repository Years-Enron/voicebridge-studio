import { applyI18nToDom, getLang, getRoleText, setLanguage, t } from './i18n.js';
import { listenEvent, pickPathFor, safeInvoke, showLiveError } from './ipc.js';
import { collapsePreflightPanel, renderPreflight, runPreflightCheck, setupVirtualMic, togglePreflightPanel } from './preflight.js';
import {
  refreshDevices,
  runBenchmark,
  runCustomAudition,
  saveCurrentConfig,
  selectBackend,
  sendReset,
  toggleBypass,
  toggleEngine,
} from './routing.js';
import { appState, VOICE_ROLES } from './state.js';
import {
  applyRole,
  drawWaveform,
  filterRoles,
  onTuneChange,
  playOriginalPreset,
  renderVoiceCards,
  runQuickPresetAudition,
  selectPresetSample,
  stopAuditionPlayback,
  switchPage,
  updateSliderLabels,
  updateTelemetryUI,
} from './studio.js';
import {
  applyAlignmentToStudio,
  playGoldenTarget,
  pollJob,
  runDualAlignment,
  runTargetCurator,
  startJob,
  startJobPolling,
  stopJob,
} from './train.js';
import {
  checkForUpdate,
  dismissUpdateBanner,
  handleUpdateProgress,
  installAppUpdate,
  renderUpdateBanner,
  setAppVersionLabel,
} from './updater.js';
import {
  analyzeVoiceSource,
  loadPhoneticPrompts,
  playDnaSourceAudio,
  recordAndAnalyzeVoice,
  regenerateDnaVoices,
  renderVoiceDna,
  selectPromptTier,
  updateDnaSliderLabels,
} from './voice_dna.js';

// Expose module actions & state for semantic HTML handlers and automated CDP harness
window.__AVB_STATE__ = appState;
Object.assign(window, {
  switchPage,
  applyRole,
  drawWaveform,
  selectPresetSample,
  playOriginalPreset,
  runQuickPresetAudition,
  stopAuditionPlayback,
  filterRoles,
  onTuneChange,
  saveCurrentConfig,
  selectPromptTier,
  recordAndAnalyzeVoice,
  analyzeVoiceSource,
  playDnaSourceAudio,
  regenerateDnaVoices,
  updateDnaSliderLabels,
  refreshDevices,
  selectBackend,
  runBenchmark,
  runCustomAudition,
  toggleEngine,
  toggleBypass,
  sendReset,
  pickPathFor,
  runTargetCurator,
  playGoldenTarget,
  runDualAlignment,
  applyAlignmentToStudio,
  startJob,
  stopJob,
  pollJob,
  startJobPolling,
  runPreflightCheck,
  renderPreflight,
  togglePreflightPanel,
  collapsePreflightPanel,
  setupVirtualMic,
  checkForUpdate,
  installAppUpdate,
  dismissUpdateBanner,
  setLanguage,
  getLang,
});

window.__ON_LANG_CHANGE__ = () => {
  renderVoiceCards();
  const activeRole = VOICE_ROLES.find(r => r.id === appState.selectedRoleId);
  if (activeRole) {
    document.getElementById('activeRoleName').textContent = getRoleText(activeRole).name;
  }
  if (appState.preflightReport) renderPreflight(appState.preflightReport);
  if (appState.dnaState.profile) renderVoiceDna();
  renderUpdateBanner();
  updateTelemetryUI({ running: appState.isRunning, bypass: appState.isBypass });
  const recBtn = document.getElementById('dnaRecordBtn');
  if (recBtn && !recBtn.disabled) {
    const tier = (appState.promptCatalog.tiers || []).find(x => x.id === appState.activePromptTierId);
    recBtn.textContent = t('dna_record_btn', { sec: tier?.duration_sec || 15 });
  }
};

async function bootstrap() {
  applyI18nToDom();
  renderVoiceCards();
  updateSliderLabels();
  updateDnaSliderLabels();
  await loadPhoneticPrompts();
  window.addEventListener('resize', drawWaveform);

  const st = await safeInvoke('get_status');
  if (st.app_version) {
    setAppVersionLabel(st.app_version);
  }
  if (st.os) {
    const badge = document.getElementById('platformBadge');
    badge.removeAttribute('data-i18n');
    badge.textContent = `${st.os} · ${st.arch}`;
  }
  if (st.config && st.config.tuning) {
    const savedPitch = st.config.tuning.pitch_shift_semitones ?? 9.5;
    const savedFormant = st.config.tuning.formant_shift_semitones ?? 2.5;
    document.getElementById('pitchSlider').value = savedPitch;
    document.getElementById('formantSlider').value = savedFormant;
    document.getElementById('dryWetSlider').value = st.config.tuning.dry_wet_mix ?? 1.0;
    document.getElementById('gainSlider').value = st.config.tuning.output_gain_db ?? 0.0;
    const dnsEl = document.getElementById('denoiseSlider');
    if (dnsEl) dnsEl.value = st.config.tuning.denoise_strength ?? 0.35;
    const matched = VOICE_ROLES.find(
      r => Math.abs(r.pitch - savedPitch) < 0.05 && Math.abs(r.formant - savedFormant) < 0.05
    );
    if (matched) {
      appState.selectedRoleId = matched.id;
      document.getElementById('activeOrb').textContent = matched.icon;
      document.getElementById('activeOrb').style.background = matched.grad;
      document.getElementById('activeRoleName').textContent = getRoleText(matched).name;
    } else {
      appState.selectedRoleId = '';
      document.getElementById('activeRoleName').textContent = t('saved_custom_role');
    }
    renderVoiceCards();
    updateSliderLabels();
  }

  await refreshDevices();
  if (st.config && st.config.routing) {
    const trySelect = (selId, match) => {
      const sel = document.getElementById(selId);
      for (const opt of sel.options) {
        if (opt.value.includes(match)) { sel.value = opt.value; break; }
      }
    };
    trySelect('inputDevice', st.config.routing.input_device_match || 'default');
    trySelect('outputDevice', st.config.routing.output_device_match || 'default');
  }

  const savedDna = await safeInvoke('get_saved_voice_dna');
  if (savedDna.ok && savedDna.has_dna && savedDna.profile) {
    appState.dnaState.profile = savedDna.profile;
    appState.dnaState.voices = savedDna.voices || [];
    appState.dnaState.sourceWav = savedDna.profile.source_wav || '';
    if (appState.dnaState.sourceWav) {
      const alignSrc = document.getElementById('alignSourceWav');
      if (alignSrc) alignSrc.value = appState.dnaState.sourceWav;
    }
    renderVoiceDna();
  }

  await runPreflightCheck(false);
  updateTelemetryUI(st.telemetry || {});
  drawWaveform();
  await listenEvent('telemetry', (event) => updateTelemetryUI(event.payload));
  await listenEvent('update-progress', (event) => handleUpdateProgress(event.payload));
  setTimeout(() => { checkForUpdate(false); }, 3000);
}

bootstrap().catch((err) => showLiveError(String(err)));
