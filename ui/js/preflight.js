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
    ? '✓ 环境就绪'
    : overall === 'live_blocked'
      ? '✕ 麦克风未就绪'
      : '⚠ 环境有提醒';

  // Auto-collapse when all_green (preserves above-the-fold density); expand automatically on live_blocked
  const shouldShow = appState.preflightExpanded || overall === 'live_blocked';
  bar.style.display = shouldShow ? 'block' : 'none';
  bar.className = 'preflight-bar' + (overall === 'live_blocked' ? ' blocked' : overall === 'all_green' ? ' ok' : '');
  titleEl.textContent = overall === 'all_green'
    ? '环境自检通过 · 实时麦克风与离线试听全部就绪'
    : overall === 'live_blocked'
      ? '实时麦克风尚未就绪（不影响下方内置男女声离线试听与 AI 训练）'
      : '环境自检完成 · 存在可选优化项（实时变声与离线试听均可用）';

  listEl.innerHTML = '';
  for (const item of (report.checks || [])) {
    const div = document.createElement('div');
    div.className = `pf-item ${item.status || 'ok'}`;
    const icon = item.status === 'ok' ? '✓' : item.status === 'blocked' ? '✕' : '!';
    const span = document.createElement('span');
    span.textContent = `${icon} ${item.title}：${item.detail}`;
    div.appendChild(span);

    if (item.action_kind && item.action_label) {
      const actBtn = document.createElement('button');
      actBtn.type = 'button';
      actBtn.className = 'pf-act-btn';
      actBtn.textContent = item.action_label;
      actBtn.addEventListener('click', () => handlePreflightAction(item.action_kind));
      div.appendChild(actBtn);
    }
    listEl.appendChild(div);
  }
}

async function handlePreflightAction(kind) {
  if (kind === 'open_os_settings') {
    await safeInvoke('open_os_audio_settings');
    showToast('已打开系统隐私设置，授权后点击「重新体检」');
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
