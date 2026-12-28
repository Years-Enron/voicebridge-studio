document.addEventListener('DOMContentLoaded', () => {
  const tabs = document.querySelectorAll('.shot-tab');
  const img = document.getElementById('showcaseImg');
  const caption = document.getElementById('showcaseCaption');
  if (tabs.length && img) {
    tabs.forEach((btn) => {
      btn.addEventListener('click', () => {
        tabs.forEach((t) => {
          t.classList.remove('active');
          t.setAttribute('aria-selected', 'false');
        });
        btn.classList.add('active');
        btn.setAttribute('aria-selected', 'true');
        if (btn.dataset.src) img.src = btn.dataset.src;
        if (btn.dataset.alt) img.alt = btn.dataset.alt;
        if (caption && btn.dataset.caption) caption.textContent = btn.dataset.caption;
      });
    });
  }
});
