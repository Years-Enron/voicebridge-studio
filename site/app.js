document.addEventListener('DOMContentLoaded', () => {
  const tabs = Array.from(document.querySelectorAll('.shot-tab'));
  const img = document.getElementById('showcaseImg');
  const sourceEl = document.getElementById('showcaseWebp');
  const frame = img?.closest('.shot-frame');
  const caption = document.getElementById('showcaseCaption');
  if (!tabs.length || !img) return;

  const toPng = (src) => (src ? src.replace(/\.webp$/i, '.png') : src);
  const decodedCache = new Map();
  const readySet = new Set();
  let supportsWebp = true;
  let switchSeq = 0;

  // Standard 1x1 lossy WebP capability probe (no canvas false-positives)
  const webpProbe = new Promise((resolve) => {
    const probe = new Image();
    probe.onload = () => resolve(probe.width === 1 && probe.height === 1);
    probe.onerror = () => resolve(false);
    probe.src = 'data:image/webp;base64,UklGRiIAAABXRUJQVlA4IBYAAAAwAQCdASoBAAEADsD+JaQAA3AAAAAA';
  });

  function resolveUrl(webpSrc) {
    return supportsWebp ? webpSrc : toPng(webpSrc);
  }

  function warmImage(url) {
    if (!url) return Promise.resolve();
    if (decodedCache.has(url)) return decodedCache.get(url);
    const preloadImg = new Image();
    preloadImg.decoding = 'async';
    preloadImg.src = url;
    const p = (typeof preloadImg.decode === 'function'
      ? preloadImg.decode()
      : new Promise((res) => { preloadImg.onload = res; preloadImg.onerror = res; })
    )
      .catch(() => {})
      .then(() => {
        readySet.add(url);
        return preloadImg;
      });
    decodedCache.set(url, p);
    return p;
  }

  function applyMedia(webpSrc, altText) {
    const pngSrc = toPng(webpSrc);
    if (supportsWebp && sourceEl) {
      sourceEl.setAttribute('srcset', webpSrc);
      img.src = pngSrc;
    } else {
      if (sourceEl) sourceEl.remove();
      img.src = pngSrc;
    }
    if (altText) img.alt = altText;
  }

  // Last-resort runtime fallback if a specific .webp ever fails to decode
  img.addEventListener('error', () => {
    const currentSrc = img.currentSrc || img.src || '';
    if (/\.webp(\?|$)/i.test(currentSrc)) {
      supportsWebp = false;
      if (sourceEl) sourceEl.remove();
      img.src = toPng(currentSrc);
    }
  });

  // Detect WebP support once, then pre-fetch & GPU-decode all tabs in the matching format
  webpProbe.then((ok) => {
    supportsWebp = ok;
    if (!ok && sourceEl) sourceEl.remove();
    const initialActive = tabs.find((b) => b.classList.contains('active'));
    if (initialActive?.dataset.src) {
      readySet.add(resolveUrl(initialActive.dataset.src));
    }
    const scheduleWarm = window.requestIdleCallback
      ? (fn) => window.requestIdleCallback(fn, { timeout: 600 })
      : (fn) => window.setTimeout(fn, 120);

    scheduleWarm(() => {
      tabs.forEach((btn) => {
        if (!btn.dataset.src) return;
        const url = resolveUrl(btn.dataset.src);
        if (!readySet.has(url)) warmImage(url);
      });
    });
  });

  tabs.forEach((btn) => {
    const prewarm = () => {
      if (btn.dataset.src) warmImage(resolveUrl(btn.dataset.src));
    };
    btn.addEventListener('pointerenter', prewarm, { passive: true });
    btn.addEventListener('focus', prewarm, { passive: true });

    btn.addEventListener('click', async () => {
      const rawSrc = btn.dataset.src;
      if (!rawSrc) return;
      const seq = ++switchSeq;
      await webpProbe;
      if (seq !== switchSeq) return;

      const targetUrl = resolveUrl(rawSrc);
      tabs.forEach((t) => {
        t.classList.remove('active');
        t.setAttribute('aria-selected', 'false');
      });
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
      if (caption && btn.dataset.caption) caption.textContent = btn.dataset.caption;

      if (readySet.has(targetUrl)) {
        applyMedia(rawSrc, btn.dataset.alt);
        frame?.classList.remove('is-loading');
        return;
      }

      frame?.classList.add('is-loading');
      await warmImage(targetUrl);
      if (seq !== switchSeq) return;
      applyMedia(rawSrc, btn.dataset.alt);
      frame?.classList.remove('is-loading');
    });
  });
});
