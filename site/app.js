document.addEventListener('DOMContentLoaded', () => {
  const tabs = Array.from(document.querySelectorAll('.shot-tab'));
  const img = document.getElementById('showcaseImg');
  const frame = img?.closest('.shot-frame');
  const caption = document.getElementById('showcaseCaption');
  if (!tabs.length || !img) return;

  // Keep decoded Image objects pinned in memory so browser never re-decodes on tab switch
  const decodedCache = new Map();
  const readySet = new Set([img.getAttribute('src')]);
  let switchSeq = 0;

  function warmImage(src) {
    if (!src) return Promise.resolve();
    if (decodedCache.has(src)) return decodedCache.get(src);
    const preloadImg = new Image();
    preloadImg.decoding = 'async';
    preloadImg.src = src;
    const p = (typeof preloadImg.decode === 'function'
      ? preloadImg.decode()
      : new Promise((res) => { preloadImg.onload = res; preloadImg.onerror = res; })
    )
      .catch(() => {})
      .then(() => {
        readySet.add(src);
        return preloadImg;
      });
    decodedCache.set(src, p);
    return p;
  }

  // Background pre-fetch + GPU decode all other tabs right after first paint
  const scheduleWarm = window.requestIdleCallback
    ? (fn) => window.requestIdleCallback(fn, { timeout: 600 })
    : (fn) => window.setTimeout(fn, 120);

  scheduleWarm(() => {
    tabs.forEach((btn) => {
      if (btn.dataset.src && !readySet.has(btn.dataset.src)) {
        warmImage(btn.dataset.src);
      }
    });
  });

  tabs.forEach((btn) => {
    // Also warm immediately on hover/focus in case user moves fast
    const prewarm = () => { if (btn.dataset.src) warmImage(btn.dataset.src); };
    btn.addEventListener('pointerenter', prewarm, { passive: true });
    btn.addEventListener('focus', prewarm, { passive: true });

    btn.addEventListener('click', async () => {
      const targetSrc = btn.dataset.src;
      if (!targetSrc) return;
      const seq = ++switchSeq;

      tabs.forEach((t) => {
        t.classList.remove('active');
        t.setAttribute('aria-selected', 'false');
      });
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
      if (caption && btn.dataset.caption) caption.textContent = btn.dataset.caption;

      if (readySet.has(targetSrc)) {
        img.src = targetSrc;
        if (btn.dataset.alt) img.alt = btn.dataset.alt;
        frame?.classList.remove('is-loading');
        return;
      }

      // If clicked before background preload finished, show smooth shimmer & swap only after decode completes
      frame?.classList.add('is-loading');
      await warmImage(targetSrc);
      if (seq !== switchSeq) return;
      img.src = targetSrc;
      if (btn.dataset.alt) img.alt = btn.dataset.alt;
      frame?.classList.remove('is-loading');
    });
  });
});
