import { t } from './i18n.js';
import { safeInvoke, showToast } from './ipc.js';

let latestUpdate = null;
let isChecking = false;
let isInstalling = false;

export function setAppVersionLabel(version) {
  const el = document.getElementById('appVersionTag');
  if (el && version) {
    const clean = String(version).replace(/^v/i, '');
    el.textContent = `v${clean}`;
  }
}

function updateCheckButtonLabel() {
  const btn = document.getElementById('checkUpdateBtn');
  if (!btn) return;
  if (isChecking) {
    btn.textContent = t('upd_checking');
    btn.disabled = true;
    return;
  }
  btn.disabled = isInstalling;
  if (latestUpdate && latestUpdate.available) {
    btn.textContent = t('upd_available_btn', { ver: latestUpdate.version });
    btn.classList.add('has-update');
  } else {
    btn.textContent = t('upd_check_btn');
    btn.classList.remove('has-update');
  }
}

export function renderUpdateBanner() {
  const banner = document.getElementById('updateBanner');
  if (!banner) return;
  updateCheckButtonLabel();

  if (!latestUpdate || !latestUpdate.available) {
    banner.style.display = 'none';
    return;
  }

  const titleEl = document.getElementById('updateBannerTitle');
  const notesEl = document.getElementById('updateBannerNotes');
  if (titleEl) {
    titleEl.textContent = t('upd_banner_title', {
      cur: latestUpdate.current_version || '2.0.3',
      ver: latestUpdate.version || '',
    });
  }
  if (notesEl) {
    const rawNotes = String(latestUpdate.notes || '').trim();
    const firstLine = rawNotes.split('\n').map((s) => s.trim()).find(Boolean) || '';
    notesEl.textContent = firstLine ? firstLine.slice(0, 140) : t('upd_banner_default_note');
  }
}

export async function checkForUpdate(manual = false) {
  if (isChecking || isInstalling) return;
  isChecking = true;
  if (manual) updateCheckButtonLabel();

  const res = await safeInvoke('check_for_update');
  isChecking = false;

  if (res && res.current_version) {
    setAppVersionLabel(res.current_version);
  }

  if (res && res.ok && res.available) {
    latestUpdate = res;
    renderUpdateBanner();
    const banner = document.getElementById('updateBanner');
    if (banner) banner.style.display = 'block';
    if (manual) {
      showToast(t('upd_toast_found', { ver: res.version }));
    }
    return;
  }

  latestUpdate = null;
  renderUpdateBanner();

  if (!manual) {
    // Silent background check respects 100% offline-first UX
    return;
  }

  if (res && res.ok && res.offline) {
    showToast(t('upd_toast_offline'));
  } else if (res && res.ok) {
    showToast(t('upd_toast_latest', { ver: res.current_version || '2.0.3' }));
  } else {
    showToast(t('upd_toast_error', { err: (res && res.error) || 'unknown' }));
  }
}

export function handleUpdateProgress(payload) {
  if (!payload) return;
  const wrap = document.getElementById('updateProgressWrap');
  const fill = document.getElementById('updateProgressFill');
  const text = document.getElementById('updateProgressText');
  if (wrap) wrap.style.display = 'block';

  const pct = Math.max(0, Math.min(100, Number(payload.percent || 0)));
  if (fill) fill.style.width = `${pct}%`;

  if (!text) return;
  switch (payload.phase) {
    case 'stopping_engine':
      text.textContent = t('upd_phase_stopping');
      break;
    case 'downloading': {
      const doneMb = (Number(payload.downloaded || 0) / 1048576).toFixed(1);
      const total = Number(payload.total || 0);
      const totalMb = total > 0 ? (total / 1048576).toFixed(1) : '?';
      text.textContent = t('upd_phase_downloading', { pct, mb: doneMb, totalMb });
      break;
    }
    case 'installing':
      text.textContent = t('upd_phase_installing');
      break;
    case 'restarting':
      text.textContent = t('upd_phase_restarting');
      break;
    default:
      break;
  }
}

export async function installAppUpdate() {
  if (isInstalling) return;
  isInstalling = true;

  const installBtn = document.getElementById('updateInstallBtn');
  const laterBtn = document.getElementById('updateLaterBtn');
  if (installBtn) installBtn.disabled = true;
  if (laterBtn) laterBtn.disabled = true;
  updateCheckButtonLabel();

  handleUpdateProgress({ phase: 'stopping_engine', percent: 0 });
  const res = await safeInvoke('install_update');

  // On success the Rust backend calls app.restart(); reaching here means error or already latest.
  isInstalling = false;
  if (installBtn) installBtn.disabled = false;
  if (laterBtn) laterBtn.disabled = false;
  updateCheckButtonLabel();

  if (!res || !res.ok) {
    const wrap = document.getElementById('updateProgressWrap');
    if (wrap) wrap.style.display = 'none';
    showToast(t('upd_toast_error', { err: (res && res.error) || 'install failed' }));
  }
}

export function dismissUpdateBanner() {
  const banner = document.getElementById('updateBanner');
  if (banner) banner.style.display = 'none';
}
