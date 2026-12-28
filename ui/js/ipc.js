const tauriCore = window.__TAURI__.core;
const tauriEvent = window.__TAURI__.event;

export async function safeInvoke(cmd, payload) {
  try {
    return await tauriCore.invoke(cmd, payload);
  } catch (err) {
    return { ok: false, error: String(err) };
  }
}

export function listenEvent(name, handler) {
  return tauriEvent.listen(name, handler);
}

export function showToast(msg) {
  const el = document.getElementById('toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => el.classList.remove('show'), 2800);
}

export function showLiveError(msg) {
  const errBox = document.getElementById('liveError');
  if (!errBox) return;
  if (msg) {
    errBox.style.display = 'block';
    errBox.textContent = msg;
  } else {
    errBox.style.display = 'none';
    errBox.textContent = '';
  }
}

export async function pickPathFor(inputId, mode, title) {
  const d = await safeInvoke('pick_path', { args: { mode, title } });
  if (d && d.ok && d.path) {
    const el = document.getElementById(inputId);
    if (el) el.value = d.path;
    showToast(`已选择：${d.path}`);
  } else if (d && d.error) {
    showLiveError(d.error);
  }
}
