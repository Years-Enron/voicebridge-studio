import { PREFLIGHT_ACTION_I18N, PREFLIGHT_TITLE_I18N, ROLE_I18N, SUPPORTED_LANGS, TRANSLATIONS } from './i18n_data.js';
import { appState } from './state.js';

const STORAGE_KEY = 'voicebridge_lang';

let currentLang = 'zh';
try {
  const saved = window.localStorage?.getItem(STORAGE_KEY);
  if (saved && SUPPORTED_LANGS.includes(saved)) {
    currentLang = saved;
  }
} catch {
  // Ignore storage access errors in restricted webviews
}

export function getLang() {
  return currentLang;
}

export function t(key, vars = {}) {
  const dict = TRANSLATIONS[currentLang] || TRANSLATIONS.zh;
  let text = dict[key] ?? TRANSLATIONS.zh[key] ?? key;
  for (const [k, v] of Object.entries(vars)) {
    text = text.replaceAll(`{${k}}`, String(v));
  }
  return text;
}

export function getRoleText(role) {
  const entry = ROLE_I18N[role.id]?.[currentLang] || ROLE_I18N[role.id]?.zh;
  if (entry) return entry;
  return { name: role.name, cat: role.catLabel, desc: role.desc };
}

export function getPreflightTitle(id, fallback) {
  return PREFLIGHT_TITLE_I18N[id]?.[currentLang] || fallback;
}

export function getPreflightActionLabel(kind, fallback) {
  return PREFLIGHT_ACTION_I18N[kind]?.[currentLang] || fallback;
}

export function applyI18nToDom() {
  document.documentElement.lang = currentLang === 'zh' ? 'zh-CN' : currentLang;
  document.title = t('app_title');

  document.querySelectorAll('[data-i18n]').forEach((el) => {
    const key = el.getAttribute('data-i18n');
    if (key) el.textContent = t(key);
  });
  document.querySelectorAll('[data-i18n-placeholder]').forEach((el) => {
    const key = el.getAttribute('data-i18n-placeholder');
    if (key) el.setAttribute('placeholder', t(key));
  });
  document.querySelectorAll('.lang-btn').forEach((btn) => {
    const active = btn.dataset.lang === currentLang;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
}

export function setLanguage(lang) {
  if (!SUPPORTED_LANGS.includes(lang)) return;
  currentLang = lang;
  appState.lang = lang;
  try {
    window.localStorage?.setItem(STORAGE_KEY, lang);
  } catch {
    // Ignore storage failures
  }
  applyI18nToDom();
  if (typeof window.__ON_LANG_CHANGE__ === 'function') {
    window.__ON_LANG_CHANGE__(lang);
  }
}
