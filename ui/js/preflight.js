import { getPreflightActionLabel, getPreflightTitle, t } from './i18n.js';
import { safeInvoke, showToast } from './ipc.js';
import { appState } from './state.js';

export function renderPreflight(report) {
  appState.preflightReport = report;
  const chip = document.getElementById('preflightChip');
  const bar = document.getElementById('preflightBar');
  const titleEl = document.getElementById('preflightTitle');
  const listEl = document.getElementById('preflightList');
  if (!chip || !bar || !titleEl || !listEl || !report || !report.ok) return;

  const overall = report.overall || 'all_green';
  chip.className = 'preflight-chip' + (overall === 'live_blocked' ? ' blocked' : overall === 'partial_warn' ? ' warn' : '');
  chip.textContent = overall === 'all_green'
    ? t('pf_chip_green')
    : overall === 'live_blocked'
      ? t('pf_chip_blocked')
      : t('pf_chip_warn');

  // Auto-collapse when all_green (preserves above-the-fold density); expand automatically on live_blocked
  const shouldShow = appState.preflightExpanded || overall === 'live_blocked';
  bar.style.display = shouldShow ? 'block' : 'none';
  bar.className = 'preflight-bar' + (overall === 'live_blocked' ? ' blocked' : overall === 'all_green' ? ' ok' : '');
  titleEl.textContent = overall === 'all_green'
    ? t('pf_title_green')
    : overall === 'live_blocked'
      ? t('pf_title_blocked')
      : t('pf_title_warn');

  listEl.innerHTML = '';
  for (const item of (report.checks || [])) {
    const div = document.createElement('div');
    div.className = `pf-item ${item.status || 'ok'}`;
    const icon = item.status === 'ok' ? '✓' : item.status === 'blocked' ? '✕' : '!';
    const span = document.createElement('span');
    const titleTxt = getPreflightTitle(item.id, item.title);
    span.textContent = `${icon} ${titleTxt}: ${item.detail}`;
    div.appendChild(span);

    if (item.action_kind && item.action_label) {
      const actBtn = document.createElement('button');
      actBtn.type = 'button';
      actBtn.className = 'pf-act-btn';
      actBtn.textContent = getPreflightActionLabel(item.action_kind, item.action_label);
      actBtn.addEventListener('click', () => handlePreflightAction(item.action_kind));
      div.appendChild(actBtn);
    }
    listEl.appendChild(div);
  }
}

let vmicBusy = false;
export async function setupVirtualMic() {
  if (vmicBusy) return;
  vmicBusy = true;
  const btn = document.getElementById('installVmicBtn');
  if (btn) btn.disabled = true;
  try {
    const res = await safeInvoke('setup_virtual_mic');
    if (res && res.ok) {
      showToast(res.message || 'Virtual microphone setup launched');
      if (typeof window.refreshDevices === 'function') {
        await window.refreshDevices();
        const outSel = document.getElementById('outputDevice');
        if (outSel) {
          for (const opt of outSel.options) {
            const low = opt.value.toLowerCase();
            if (low.includes('cable') || low.includes('blackhole') || low.includes('voicebridge')) {
              outSel.value = opt.value;
              break;
            }
          }
        }
      }
      await runPreflightCheck(false);
    } else {
      showToast(res?.error || 'Virtual microphone setup failed');
    }
  } finally {
    vmicBusy = false;
    if (btn) btn.disabled = false;
  }
}

async function handlePreflightAction(kind) {
  if (kind === 'open_os_settings') {
    await safeInvoke('open_os_audio_settings');
    showToast(t('pf_opened_settings'));
  } else if (kind === 'install_virtual_mic') {
    await setupVirtualMic();
  } else if (kind === 'download_sota_bases') {
    if (typeof window.switchPage === 'function') {
      window.switchPage('train', document.querySelectorAll('.nav-item')[3]);
    }
    if (typeof window.startJob === 'function') {
      await window.startJob('download_sota');
    }
  } else {
    await runPreflightCheck(true);
  }
}

export async function runPreflightCheck(forceExpand = false) {
  if (forceExpand) appState.preflightExpanded = true;
  const rep = await safeInvoke('run_preflight_check');
  if (rep && rep.ok) {
    renderPreflight(rep);
  }
  return rep;
}

export function togglePreflightPanel() {
  appState.preflightExpanded = !appState.preflightExpanded;
  if (appState.preflightReport) {
    renderPreflight(appState.preflightReport);
  } else {
    runPreflightCheck(true);
  }
}

export function collapsePreflightPanel() {
  appState.preflightExpanded = false;
  const bar = document.getElementById('preflightBar');
  if (bar) bar.style.display = 'none';
}
