#!/usr/bin/env node
/**
 * Executable Chrome DevTools Protocol (CDP) UI/UX Automated Test Suite
 * for VoiceBridge Studio v2.0 (`ui/` ES Modules + `src-tauri/src/` modular Rust backend).
 *
 * Zero external npm dependencies (uses Node.js built-in http, fs, child_process, WebSocket).
 * Runs real headless Google Chrome across 3 viewports (940x680, 1180x820, 1440x900),
 * audits functional IPC contracts, race conditions, error handling, UX/a11y,
 * WCAG 2.1 contrast ratios, layout overflow/overlap, and captures audit screenshots.
 */

import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const UI_DIR = path.join(REPO_ROOT, 'ui');
const UI_HTML = path.join(UI_DIR, 'index.html');
const RUST_SRC_DIR = path.join(REPO_ROOT, 'src-tauri', 'src');
const RUST_LIB = path.join(RUST_SRC_DIR, 'lib.rs');
const TAURI_CONF = path.join(REPO_ROOT, 'src-tauri', 'tauri.conf.json');
const CHROME_BIN = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

function readDirRecursive(dir, exts) {
  let out = '';
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out += readDirRecursive(full, exts);
    else if (exts.some((ext) => entry.name.endsWith(ext))) out += '\n' + fs.readFileSync(full, 'utf8');
  }
  return out;
}

const SCREENSHOT_DIR = process.env.AVB_SCREENSHOT_DIR || '/tmp/avb_tests/ui_ux_screenshots';
fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });

const results = [];
function record(id, category, title, status, severity, detail, evidence = '') {
  results.push({ id, category, title, status, severity, detail, evidence });
  const icon = status === 'PASS' ? 'PASS' : status === 'WARN' ? 'WARN' : 'FAIL';
  console.log(`[${icon}] ${id.padEnd(7)} | ${severity.padEnd(2)} | ${title} — ${detail}`);
}

// ---------------------------------------------------------------------------
// 1. Static IPC Contract & Rust Backend Security/Race Audit
// ---------------------------------------------------------------------------
function runStaticContractAudits() {
  const html = fs.readFileSync(UI_HTML, 'utf8');
  const allUiJs = readDirRecursive(path.join(UI_DIR, 'js'), ['.js']);
  const allUiCss = readDirRecursive(path.join(UI_DIR, 'styles'), ['.css']);
  const allUi = html + '\n' + allUiJs + '\n' + allUiCss;
  const rustLib = fs.readFileSync(RUST_LIB, 'utf8');
  const rust = readDirRecursive(RUST_SRC_DIR, ['.rs']);
  const conf = JSON.parse(fs.readFileSync(TAURI_CONF, 'utf8'));

  // Extract registered Rust commands in generate_handler![...] (supports module::cmd_name)
  const handlerMatch = rustLib.match(/tauri::generate_handler!\[([\s\S]*?)\]/);
  const rustCmds = new Set(
    (handlerMatch?.[1] || '')
      .split(',')
      .map((s) => s.trim().split('::').pop())
      .filter(Boolean)
  );

  // Extract all safeInvoke/invoke('cmd_name', ...) calls from ui/js/*.js and ui/index.html
  const invokeMatches = [...(html + '\n' + allUiJs).matchAll(/(?:safeInvoke|invoke)\(\s*['"]([a-zA-Z0-9_]+)['"]/g)].map((m) => m[1]);
  const missingCmds = invokeMatches.filter((c) => !rustCmds.has(c));
  if (invokeMatches.length > 0 && missingCmds.length === 0) {
    record(
      'FUNC-01',
      'Functional',
      'Tauri invoke 命令名契约一致',
      'PASS',
      'P0',
      `全部 ${invokeMatches.length} 处 invoke() 调用均命中 lib.rs 注册命令 (${rustCmds.size} 个)`,
      [...new Set(invokeMatches)].join(', ')
    );
  } else {
    const reason = invokeMatches.length === 0 ? '未解析到任何 invoke 调用（正则失效）' : `未注册命令: ${missingCmds.join(', ')}`;
    record('FUNC-01', 'Functional', 'Tauri invoke 命令名契约一致', 'FAIL', 'P0', reason);
  }

  // FUNC-08: Check if start_job sets current_dir or resolves relative paths in lib.rs
  const startJobBlock = rust.slice(rust.indexOf('fn start_job('), rust.indexOf('fn stop_job('));
  const setsCurrentDir = startJobBlock.includes('.current_dir(');
  const hasRelativeDefaults = /"models\/sota_bases"|"raw_anime_vocals"|"data\/anime_48k"|"runs\/anime_vc_best\.pt"/.test(startJobBlock);
  if (!setsCurrentDir && hasRelativeDefaults) {
    record(
      'FUNC-08',
      'Functional',
      '打包后 .app 后台 Python 任务工作目录与相对路径风险',
      'FAIL',
      'P0',
      'lib.rs start_job() 未调用 Command::current_dir()，但默认参数全是相对路径（models/sota_bases、runs/...）；从 Finder 启动 .app 时 CWD 为只读根目录 /，会导致训练与导出直接报 Read-only file system / FileNotFoundError',
      'src-tauri/src/lib.rs:start_job()'
    );
  } else {
    record('FUNC-08', 'Functional', '打包后 .app 后台 Python 任务工作目录', 'PASS', 'P0', '已设置可写工作目录');
  }

  // EDGE-01 backend check: hardcoded temp audition filenames
  const hasFixedAuditionTmp =
    rust.includes('work_dir.join("in_48k.wav")') && rust.includes('work_dir.join("out_48k.wav")');
  if (hasFixedAuditionTmp) {
    record(
      'EDGE-01b',
      'Concurrency',
      '后端试听临时文件并发覆写竞态',
      'FAIL',
      'P1',
      'run_wav_audition() 写死了固定文件名 avb_tauri_audition/{in_48k.wav, out_48k.wav}；连点两张卡片试听时并发进程会同时读写同一文件造成音频损坏或读取错位',
      'src-tauri/src/lib.rs:749-750'
    );
  } else {
    record('EDGE-01b', 'Concurrency', '后端试听临时文件并发隔离', 'PASS', 'P1', '使用唯一会话临时文件名');
  }

  // Check try/catch or safeInvoke() coverage around invoke() across ui/js/*.js
  const uncaughtFns = ['toggleEngine', 'runBenchmark', 'runCustomAudition', 'saveCurrentConfig', 'startJob', 'refreshDevices', 'pollJob']
    .filter((fn) => {
      const idx = allUiJs.indexOf(`async function ${fn}(`);
      if (idx === -1) return false;
      const slice = allUiJs.slice(idx, idx + 900);
      return !slice.includes('try {') && !slice.includes('safeInvoke(');
    });
  if (uncaughtFns.length > 0) {
    record(
      'EDGE-04a',
      'ErrorHandling',
      '前端异步 invoke() 缺少 try/catch 容错',
      'FAIL',
      'P1',
      `${uncaughtFns.length} 个核心异步交互函数未捕获 Tauri Err Rejection: ${uncaughtFns.join(', ')}`,
      'ui/index.html'
    );
  } else {
    record('EDGE-04a', 'ErrorHandling', '前端异步 invoke() try/catch 覆盖', 'PASS', 'P1', '所有核心交互均有异常捕获');
  }

  // Check unified Source-Target & Seed-VC UI inputs
  const hasSeedVcInputs = html.includes('alignSourceWav') && html.includes('alignTargetWav');
  if (!hasSeedVcInputs && html.includes("startJob('seed_vc')")) {
    record(
      'UX-03',
      'Usability',
      'Seed-VC 10 秒零样本克隆缺少源音频与参考人声输入框',
      'FAIL',
      'P1',
      'Tab 3 暴露了「Seed-VC 10 秒零样本克隆」按钮，但界面上没有任何选择/输入源 WAV 与 10 秒参考音频的控件，点击后会静默写死预置男转女并输出到未知路径 runs/seed_vc_out.wav',
      'ui/index.html:921 & src-tauri/src/lib.rs:914-923'
    );
  } else {
    record('UX-03', 'Usability', 'Seed-VC 零样本克隆输入控件完整', 'PASS', 'P1', '具备源与参考音频输入框');
  }

  // Check native file/folder dialog picker button presence
  const hasFilePicker = html.includes('pickPathFor(') && /浏览\.\.\.|文件\.\.\./.test(html);
  if (!hasFilePicker) {
    record(
      'UX-04',
      'Usability',
      '路径输入框缺少原生文件/目录选择按钮',
      'FAIL',
      'P2',
      '路径文本框缺少「浏览...」原生选择器按钮',
      'ui/index.html (Page 2 & Page 3)'
    );
  } else {
    const browseBtns = (html.match(/pickPathFor\(/g) || []).length;
    record('UX-04', 'Usability', '桌面端路径输入框原生「浏览...」选择器覆盖', 'PASS', 'P2', `共配置 ${browseBtns} 处原生文件/目录选择入口`);
  }

  // Check CSS :focus-visible rules across ui/styles/*.css
  const hasFocusVisible = allUi.includes(':focus-visible') || allUi.includes(':focus {');
  if (!hasFocusVisible) {
    record(
      'A11Y-02',
      'Accessibility',
      'CSS 缺少 :focus-visible 键盘焦点高亮样式',
      'FAIL',
      'P2',
      '全站 670 行 CSS 未定义任何 :focus / :focus-visible 焦点指示器，纯键盘操作时焦点位置极难辨认',
      'ui/index.html:<style>'
    );
  }

  // Check benchmark card hardcoded 20 ms wording
  if (html.includes('20 ms Hop 预算') && html.includes('120 帧 = 2.4s')) {
    record(
      'EDGE-06',
      'Usability',
      '压测卡片写死 20 ms Hop / 2.4s 文案，与 SOTA RVC v2 的 110 ms Hop 冲突',
      'WARN',
      'P2',
      '绑定 SOTA RVC v2 后实际配置为 110 ms Hop（120 帧 ≈ 13.2 秒音频），但 UI 标题与进度提示仍硬编码「20 ms Hop 预算」与「120 帧 = 2.4s」',
      'ui/index.html:861,862,1360'
    );
  }

  // Check tauri.conf.json window min dimensions for test harness reference
  return {
    minWidth: conf.app.windows[0].minWidth,
    minHeight: conf.app.windows[0].minHeight,
    defWidth: conf.app.windows[0].width,
    defHeight: conf.app.windows[0].height,
  };
}

// ---------------------------------------------------------------------------
// 2. Minimal Zero-Dependency CDP Client
// ---------------------------------------------------------------------------
class CdpClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.nextId = 1;
    this.pending = new Map();
    this.events = new Map();
  }

  async connect() {
    this.ws = new WebSocket(this.wsUrl);
    await new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve, { once: true });
      this.ws.addEventListener('error', reject, { once: true });
    });
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data.toString());
      if (msg.id) {
        const p = this.pending.get(msg.id);
        if (p) {
          this.pending.delete(msg.id);
          if (msg.error) p.reject(new Error(msg.error.message));
          else p.resolve(msg.result);
        }
      } else if (msg.method) {
        const list = this.events.get(msg.method) || [];
        list.forEach((fn) => fn(msg.params));
      }
    });
  }

  on(method, fn) {
    if (!this.events.has(method)) this.events.set(method, []);
    this.events.get(method).push(fn);
  }

  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async evalJs(expression) {
    const res = await this.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(`JS Eval Exception: ${res.exceptionDetails.text} ${res.exceptionDetails.exception?.description || ''}`);
    }
    return res.result?.value;
  }

  async screenshot(outPath, fullPage = false) {
    let clip;
    if (fullPage) {
      const m = await this.send('Page.getLayoutMetrics');
      clip = {
        x: 0,
        y: 0,
        width: m.contentSize.width,
        height: m.contentSize.height,
        scale: 1,
      };
    }
    const { data } = await this.send('Page.captureScreenshot', {
      format: 'png',
      fromSurface: true,
      ...(clip ? { clip } : {}),
    });
    fs.writeFileSync(outPath, Buffer.from(data, 'base64'));
  }

  close() {
    try {
      this.ws?.close();
    } catch {}
  }
}

// Inject a realistic Tauri mock with controllable failures, latencies, and call logs
const TAURI_MOCK_SCRIPT = `
(() => {
  // Minimal valid 44-byte + 800-sample silent WAV data URL so HTMLAudioElement.play() never errors
  const wavHdr = new Uint8Array(44 + 1600);
  const dv = new DataView(wavHdr.buffer);
  const setStr = (o, s) => { for (let i = 0; i < s.length; i++) wavHdr[o + i] = s.charCodeAt(i); };
  setStr(0, 'RIFF'); dv.setUint32(4, 36 + 1600, true); setStr(8, 'WAVEfmt ');
  dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
  dv.setUint32(24, 48000, true); dv.setUint32(28, 96000, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
  setStr(36, 'data'); dv.setUint32(40, 1600, true);
  let bin = ''; for (let i = 0; i < wavHdr.length; i++) bin += String.fromCharCode(wavHdr[i]);
  const dummyWavUrl = 'data:audio/wav;base64,' + btoa(bin);

  window.__TEST_STATE__ = {
    invokes: [],
    listeners: {},
    config: {
      tuning: { pitch_shift_semitones: -4.5, formant_shift_semitones: -1.5, dry_wet_mix: 1.0, output_gain_db: 0.0 },
      routing: { input_device_match: 'MacBook Pro麦克风', output_device_match: 'MacBook Pro扬声器' }
    },
    running: false,
    bypass: false,
    failNext: {},
    rejectNext: {},
    delayMs: {},
    emit(event, payload) {
      (this.listeners[event] || []).forEach(cb => cb({ event, payload }));
    }
  };

  window.__TAURI__ = {
    core: {
      async invoke(cmd, payload) {
        const st = window.__TEST_STATE__;
        st.invokes.push({ cmd, payload: payload ? JSON.parse(JSON.stringify(payload)) : null, ts: Date.now() });
        if (st.delayMs[cmd]) {
          await new Promise(r => setTimeout(r, st.delayMs[cmd]));
        }
        if (st.rejectNext[cmd]) {
          const msg = st.rejectNext[cmd];
          delete st.rejectNext[cmd];
          throw new Error(msg);
        }
        if (st.failNext[cmd]) {
          const msg = st.failNext[cmd];
          delete st.failNext[cmd];
          return { ok: false, error: msg };
        }
        switch (cmd) {
          case 'get_status':
            return {
              ok: true, app_version: '2.0.4', os: 'macos', arch: 'aarch64', host_exists: true,
              config: st.config,
              telemetry: { running: st.running, bypass: st.bypass, in_dbfs: -120, out_dbfs: -120, avg_hop_ms: 0, rtf: 0, vad_active: false, last_error: '' }
            };
          case 'list_devices':
            return {
              ok: true, platform: 'macOS-CoreAudio-AUHAL',
              devices: [
                { name: 'MacBook Pro麦克风', sample_rate: 48000, channels: 1, is_capture: true },
                { name: 'BlackHole 2ch Virtual Audio Loopback Driver (Ultra-Long Device Name Test)', sample_rate: 48000, channels: 2, is_capture: true },
                { name: 'MacBook Pro扬声器', sample_rate: 48000, channels: 2, is_capture: false },
                { name: 'BlackHole 2ch Virtual Audio Loopback Driver (Ultra-Long Device Name Test)', sample_rate: 48000, channels: 2, is_capture: false }
              ]
            };
          case 'start_engine':
            st.running = true;
            st.emit('telemetry', { running: true, bypass: st.bypass, in_dbfs: -24.5, out_dbfs: -19.2, avg_hop_ms: 0.85, rtf: 0.043, vad_active: true, last_error: '' });
            return { ok: true, backend: payload.args.backend };
          case 'stop_engine':
            st.running = false;
            st.emit('telemetry', { running: false, bypass: false, in_dbfs: -120, out_dbfs: -120, avg_hop_ms: 0, rtf: 0, vad_active: false, last_error: '' });
            return { ok: true };
          case 'tune_engine':
            if (payload?.args?.bypass !== undefined) {
              st.bypass = !!payload.args.bypass;
              st.emit('telemetry', { running: st.running, bypass: st.bypass, in_dbfs: -24.5, out_dbfs: -19.2, avg_hop_ms: 0.85, rtf: 0.043, vad_active: true, last_error: '' });
            }
            return { ok: true };
          case 'reset_engine':
            return { ok: true };
          case 'save_config':
            return { ok: true, path: '/tmp/user_cfg.json' };
          case 'run_benchmark':
            return { ok: true, backend: payload.backend, hop_budget_ms: 110, avg_hop_ms: 81.37, p95_hop_ms: 82.16, max_hop_ms: 89.53, rtf: 0.7397, realtime_verdict: 'PASS' };
          case 'run_wav_audition':
            return {
              ok: true,
              host_log: '[WAV_DONE] backend=' + payload.args.backend + ' audio_ms=9350 wall_ms=6811.46 rtf=0.7285 hops=85 vad_skipped=1 avg_hop_ms=80.694 max_hop_ms=89.2259',
              in_audio_data_url: dummyWavUrl,
              out_audio_data_url: dummyWavUrl,
              in_peaks: Array.from({ length: 72 }, (_, i) => +(0.15 + 0.55 * Math.abs(Math.sin(i * 0.27))).toFixed(2)),
              out_peaks: Array.from({ length: 72 }, (_, i) => +(0.22 + 0.68 * Math.abs(Math.cos(i * 0.23))).toFixed(2)),
              in_eval: { f0: { median_hz: 117.1 }, clipping_ratio: 0 },
              out_eval: { f0: { median_hz: 200.9 }, clipping_ratio: 0 }
            };
          case 'get_preset_sample_audio':
            return {
              ok: true,
              audio_data_url: dummyWavUrl,
              peaks: Array.from({ length: 72 }, (_, i) => +(0.15 + 0.55 * Math.abs(Math.sin(i * 0.27))).toFixed(2)),
              path: '/tmp/preset_male_zh_48k.wav'
            };
          case 'get_saved_voice_dna':
            return { ok: true, has_dna: false };
          case 'pick_path':
            return { ok: true, path: '/Users/demo/selected_voice.wav' };
          case 'get_phonetic_prompts':
            return {
              ok: true,
              tiers: [
                {
                  id: 'tier1_core_15s', duration_sec: 15, purpose: '闭合元音三角、四声极值与清辅音，支持双端平行 DTW 对齐',
                  segments: [
                    { label: '句 1 · 平静陈述', tags: ['基频中心', '元音三角'], text: '你好，今天天气特别清朗，微风吹过银杏树叶，沙沙作响。' },
                    { label: '句 2 · 情绪起伏', tags: ['高音上扬', '清擦送气'], text: '哇，真的吗？你确定明天七点十五分出发，不怕起不来啊？' }
                  ]
                },
                {
                  id: 'tier2_extended_45s', duration_sec: 45, purpose: '补齐高密齿音、耳语气声与中英混读',
                  segments: [{ label: '段 1', tags: ['全特征'], text: '四十四只石狮子坐在石梯上晒太阳。OK，Hello 大家好。' }]
                }
              ]
            };
          case 'curate_target_audio':
            return {
              ok: true, raw_duration_sec: 50.0, effective_clean_sec: 45.8, segment_count: 10, augmented_count: 20,
              mean_snr_db: 26.4, phonetic_diversity_score: 64.2, regime: 'regime_C_fewshot',
              regime_label: '档位 C · 短目标（35 秒–3 分钟）→ Few-Shot 冻结 enc_p 微调',
              recommendation: '已启用冻结 enc_p + ±1.5 半音音高增强防过拟合方案',
              golden_ref_wav: '/tmp/golden_ref_48k.wav', golden_audio_data_url: dummyWavUrl, warnings: [],
              target_profile: { voice_class_label: '自然女声 (Mezzo-Soprano)', f0_median_hz: 236.3, f0_p10_hz: 165.0, f0_p90_hz: 318.0, vtl_cm: 15.7 }
            };
          case 'align_source_and_target':
            return {
              ok: true, alignment_mode: 'parallel_dtw_ridge_768', adapter_pt: '/tmp/alignment_adapter.pt',
              summary: '源(115Hz / 16.9cm) → 目标(236Hz / 15.7cm)：移调 +12.5st、共振峰 +1.25st、安全音域 [146–366 Hz]',
              calibrated_tuning: { pitch_shift_semitones: 12.5, formant_shift_semitones: 1.25, f0_variance_scale: 1.0, f0_min_hz: 146.5, f0_max_hz: 366.5, protect_voiceless: 0.34, output_gain_db: 0.0 },
              feature_metrics: { aligned_pairs: 460, val_cosine_before: 0.219, val_cosine_after: 0.2275, cosine_gain: 0.0085 }
            };
          case 'record_user_voice':
            return {
              ok: true,
              wav_path: '/tmp/user_voiceprint_48k.wav',
              host_log: '[RECORD_DONE] duration_sec=5.00 rms_dbfs=-19.40 peak=0.48',
              audio_data_url: dummyWavUrl,
              peaks: Array.from({ length: 72 }, () => 0.4)
            };
          case 'analyze_and_generate_voices':
            return {
              ok: true,
              source_wav: '/tmp/user_voiceprint_48k.wav',
              audio_data_url: dummyWavUrl,
              profile: {
                duration_sec: 5.0, f0_method: 'RMVPE-Exact', f0_median_hz: 115.0, f0_p10_hz: 80.7, f0_p90_hz: 147.7,
                f0_std_st: 4.0, voiced_ratio: 0.74, f1_hz: 729.7, f2_hz: 1483.9, f3_hz: 2603.8, f4_hz: 3570.1,
                vtl_cm: 16.94, centroid_hz: 1157.2, hnr_db: 4.6, speech_rms_dbfs: -17.9, noise_floor_dbfs: -46.0,
                voice_class: 'baritone_male', voice_class_label: '标准男中音 (Baritone)',
                recommended_gain_db: -0.1, recommended_vad_open_dbfs: -36.0, recommended_vad_close_dbfs: -42.0
              },
              voices: [
                {
                  id: 'auto_natural_female', name: '为你定制 · 自然真女声', cat: 'female', catLabel: '定制女声', icon: '🌸',
                  grad: 'linear-gradient(135deg,#0284c7,#7c3aed)', pitch: 11.0, formant: 2.5, f0_variance_scale: 1.0,
                  gain_db: -0.1, target_f0_hz: 217.1, target_vtl_cm: 14.7, naturalness_score: 88,
                  speaker_mix: { '108': 0.364, '26': 0.321, '102': 0.315 },
                  desc: '根据你的真实基频与声道长度精确换算，自然落入真人女声舒适区，杜绝小黄人失真',
                  reason: '基于你的声纹（中心 115 Hz / 声道 16.9 cm）自动换算：移调 +11.0 st、共振峰 +2.50 st，目标约 217 Hz'
                },
                {
                  id: 'auto_warm_mature', name: '为你定制 · 温柔知性御姐', cat: 'female', catLabel: '定制女声', icon: '🌙',
                  grad: 'linear-gradient(135deg,#4f46e5,#9333ea)', pitch: 9.0, formant: 2.0, f0_variance_scale: 0.93,
                  gain_db: -0.1, target_f0_hz: 193.4, target_vtl_cm: 15.1, naturalness_score: 93,
                  speaker_mix: { '7': 0.431, '26': 0.287, '5': 0.282 },
                  desc: '保留胸腔温润质感与呼吸细节，适合长时间连麦与播客',
                  reason: '基于你的声纹（中心 115 Hz / 声道 16.9 cm）自动换算：移调 +9.0 st、共振峰 +2.00 st，目标约 193 Hz'
                }
              ]
            };
          case 'start_job':
            return { ok: true, job: payload.args.kind };
          case 'stop_job':
            return { ok: true };
          case 'get_job_status':
            return { job: '', running: false, exit_code: null, logs: [] };
          case 'run_preflight_check':
            if (st.preflightOverride) return st.preflightOverride;
            return {
              ok: true, schema_version: 2, os: 'macos', overall: 'all_green',
              can_go_live: true, can_audition_offline: true,
              checks: [
                { id: 'audio_capture', status: 'ok', title: '麦克风输入', detail: '检测到 1 个输入麦克风' },
                { id: 'audio_render', status: 'ok', title: '监听输出', detail: '检测到 1 个输出设备' },
                { id: 'sota_models', status: 'ok', title: 'AI 推理模型', detail: 'SOTA RVC v2 已就绪' }
              ]
            };
          case 'open_os_audio_settings':
            return { ok: true };
          case 'setup_virtual_mic':
            return { ok: true, already_installed: true, message: 'BlackHole 2ch ready' };
          case 'check_for_update':
            if (st.updateOverride) return st.updateOverride;
            return { ok: true, available: false, offline: false, current_version: '2.0.4' };
          case 'install_update':
            return { ok: true };
          default:
            return { ok: false, error: 'Unknown mocked cmd: ' + cmd };
        }
      }
    },
    event: {
      async listen(event, cb) {
        const st = window.__TEST_STATE__;
        if (!st.listeners[event]) st.listeners[event] = [];
        st.listeners[event].push(cb);
        return () => {};
      }
    }
  };
})();
`;

async function waitForDebugPort(port, timeoutMs = 8000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json/list`);
      if (res.ok) {
        const targets = await res.json();
        const page = targets.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
        if (page) return page.webSocketDebuggerUrl;
      }
    } catch {}
    await new Promise((r) => setTimeout(r, 120));
  }
  throw new Error('Timed out waiting for Chrome DevTools endpoint');
}

async function main() {
  console.log('=== VoiceBridge Studio Automated UI/UX Test Suite ===\n');
  const winDims = runStaticContractAudits();

  // Serve ui/ static assets (HTML, CSS, native ES Modules) on ephemeral localhost port
  const MIME = { '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8', '.js': 'application/javascript; charset=utf-8', '.json': 'application/json; charset=utf-8' };
  const server = http.createServer((req, res) => {
    const cleanPath = (req.url || '/').split('?')[0];
    const rel = cleanPath === '/' ? 'index.html' : cleanPath.replace(/^\/+/, '');
    const filePath = path.resolve(UI_DIR, rel);
    if (!filePath.startsWith(UI_DIR) || !fs.existsSync(filePath)) {
      res.writeHead(404);
      res.end('Not Found');
      return;
    }
    const ext = path.extname(filePath);
    res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
    res.end(fs.readFileSync(filePath));
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const httpPort = server.address().port;

  // Launch headless Chrome
  const debugPort = 9222 + Math.floor(Math.random() * 500);
  const userDataDir = `/tmp/avb_tests/chrome_profile_${Date.now()}`;
  fs.mkdirSync(userDataDir, { recursive: true });
  const chrome = spawn(
    CHROME_BIN,
    [
      '--headless=new',
      `--remote-debugging-port=${debugPort}`,
      `--user-data-dir=${userDataDir}`,
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-gpu',
      '--autoplay-policy=no-user-gesture-required',
      `--window-size=${winDims.defWidth},${winDims.defHeight}`,
      'about:blank',
    ],
    { stdio: 'ignore' }
  );

  let cdp;
  try {
    const wsUrl = await waitForDebugPort(debugPort);
    cdp = new CdpClient(wsUrl);
    await cdp.connect();

    const consoleErrors = [];
    const unhandledExceptions = [];
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('DOM.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: winDims.defWidth,
      height: winDims.defHeight,
      deviceScaleFactor: 2,
      mobile: false,
    });

    cdp.on('Runtime.exceptionThrown', (p) => {
      unhandledExceptions.push(p.exceptionDetails?.exception?.description || p.exceptionDetails?.text || 'Unknown exception');
    });
    cdp.on('Runtime.consoleAPICalled', (p) => {
      if (p.type === 'error') {
        consoleErrors.push(p.args.map((a) => a.value ?? a.description).join(' '));
      }
    });

    await cdp.send('Page.addScriptToEvaluateOnNewDocument', { source: TAURI_MOCK_SCRIPT });
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${httpPort}/` });
    await new Promise((r) => setTimeout(r, 700));

    // ---- FUNC-02: Saved config hydration vs Active Role Card ----
    const func02 = await cdp.evalJs(`(() => ({
      pitchSlider: document.getElementById('pitchSlider').value,
      formantSlider: document.getElementById('formantSlider').value,
      activeRoleName: document.getElementById('activeRoleName').textContent,
      selectedCardName: document.querySelector('.voice-card.selected .vc-name')?.textContent || ''
    }))()`);
    if (func02.pitchSlider === '-4.5' && func02.activeRoleName !== '磁性广播男低音') {
      record(
        'FUNC-02',
        'Functional',
        '启动加载用户已保存配置时，角色卡与顶部标题不同步',
        'FAIL',
        'P1',
        `已保存配置为 pitch=-4.5/formant=-1.5（磁性广播男低音），滑块正确回填为 -4.5，但顶部角色名与高亮卡片仍错误停留在「${func02.activeRoleName}」`,
        JSON.stringify(func02)
      );
    } else {
      record('FUNC-02', 'Functional', '启动配置回填同步', 'PASS', 'P1', JSON.stringify(func02));
    }

    // ---- FUNC-03: Initial dock engine tag vs clicked pill ----
    const func03 = await cdp.evalJs(`(() => {
      const before = document.getElementById('dockEngineTag').textContent;
      document.querySelector('.engine-pill[data-backend="dsp-anime"]').click();
      const after = document.getElementById('dockEngineTag').textContent;
      return { before, after };
    })()`);
    if (func03.before !== func03.after) {
      record(
        'FUNC-03',
        'Consistency',
        '侧栏引擎标签命名不一致（初始 DSP vs 点击后 DSP-ANIME）',
        'WARN',
        'P3',
        `初始硬编码 "${func03.before}"，重新点击当前选中的 DSP 引擎后变成 "${func03.after}"`
      );
    } else {
      record('FUNC-03', 'Consistency', '侧栏引擎标签命名一致', 'PASS', 'P3', func03.before);
    }

    // ---- FUNC-05: First click "▶ 听原声" plays original instantly without conversion ----
    const func05 = await cdp.evalJs(`(async () => {
      const beforeCalls = window.__TEST_STATE__.invokes.filter(x => x.cmd === 'run_wav_audition').length;
      const toasts = [];
      const origToast = window.showToast;
      window.showToast = (m) => { toasts.push(m); origToast(m); };
      await playOriginalPreset();
      window.showToast = origToast;
      const afterCalls = window.__TEST_STATE__.invokes.filter(x => x.cmd === 'run_wav_audition').length;
      return { auditionCalls: afterCalls - beforeCalls, toasts };
    })()`);
    if (func05.auditionCalls > 0 || func05.toasts.length > 1) {
      record(
        'FUNC-05',
        'UX/Functional',
        '首次点击「▶ 听原声」被迫执行整段变声转换且连弹两条冲突 Toast',
        'FAIL',
        'P1',
        `点「听原声」触发了 ${func05.auditionCalls} 次 run_wav_audition（SOTA ONNX 下需干等 ~7 秒），并连续弹出 ${func05.toasts.length} 条相互覆盖的提示: ${JSON.stringify(func05.toasts)}`
      );
    } else {
      record('FUNC-05', 'UX/Functional', '首次点击听原声逻辑正常', 'PASS', 'P1', '直接播放原声');
    }

    // ---- EDGE-05: Stale F0 badge after selecting another voice card ----
    const edge05 = await cdp.evalJs(`(async () => {
      await runQuickPresetAudition();
      const f0Before = document.getElementById('activeF0Result').textContent;
      applyRole('dark_boss', false);
      const roleNow = document.getElementById('activeRoleName').textContent;
      const f0After = document.getElementById('activeF0Result').textContent;
      return { roleNow, f0Before, f0After };
    })()`);
    if (edge05.f0After.includes('200.9 Hz') && edge05.roleNow.includes('魔王')) {
      record(
        'EDGE-05',
        'UX/Functional',
        '切换角色卡后仍残留上一角色的「实测 F0」徽章',
        'FAIL',
        'P2',
        `切到「${edge05.roleNow}（-9.5 st）」后，顶部标签仍误导性显示上一角色的 "${edge05.f0After}"`
      );
    } else {
      record('EDGE-05', 'UX/Functional', '切换角色后 F0 徽章正确重置', 'PASS', 'P2', edge05.f0After);
    }

    // ---- UX-01: Bypass & Reset buttons look enabled while stopped, silently no-op ----
    const ux01 = await cdp.evalJs(`(() => {
      const bypassBtn = document.getElementById('bypassBtn');
      const resetBtn = Array.from(document.querySelectorAll('.dock-mini-row button'))[1];
      const before = window.__TEST_STATE__.invokes.length;
      const toastBefore = document.getElementById('toast').textContent;
      bypassBtn.click();
      resetBtn.click();
      return {
        bypassDisabled: bypassBtn.disabled,
        resetDisabled: resetBtn.disabled,
        invokesAdded: window.__TEST_STATE__.invokes.length - before,
        toastChanged: document.getElementById('toast').textContent !== toastBefore
      };
    })()`);
    if (!ux01.bypassDisabled && !ux01.resetDisabled && ux01.invokesAdded === 0 && !ux01.toastChanged) {
      record(
        'UX-01',
        'Usability',
        '待机态「原声对比」「重置状态」按钮未置灰且点击完全无反馈',
        'FAIL',
        'P2',
        '引擎未启动时两按钮样式与可用态完全一致，但点击后静默 return 无任何提示，容易让用户误以为按钮失效'
      );
    } else {
      record('UX-01', 'Usability', '待机态辅助按钮状态清晰', 'PASS', 'P2', JSON.stringify(ux01));
    }

    // ---- UX-02: No Stop/Pause button for audition playback & FUNC-06 no pause on start mic ----
    const ux02Func06 = await cdp.evalJs(`(async () => {
      const player = document.getElementById('quickPlayer');
      let pausedCalled = false;
      const origPause = player.pause.bind(player);
      player.pause = () => { pausedCalled = true; return origPause(); };
      const hasStopBtn = !!Array.from(document.querySelectorAll('button')).find(b => /停止试听|暂停|⏹ 停止/.test(b.textContent));
      await toggleEngine(); // start live mic
      return { hasStopBtn, pausedOnMicStart: pausedCalled, isRunningNow: window.__AVB_STATE__.isRunning };
    })()`);
    if (!ux02Func06.hasStopBtn) {
      record(
        'UX-02',
        'Usability',
        '预设试听缺少暂停/停止按钮与波形播放进度条',
        'FAIL',
        'P2',
        '9.5 秒预设音频在隐藏 <audio id="quickPlayer"> 中播放，界面无暂停/停止按钮，波形图也不随播放进度高亮'
      );
    }
    if (!ux02Func06.pausedOnMicStart) {
      record(
        'FUNC-06',
        'Functional',
        '启动实时麦克风时未自动停止正在播放的试听音频',
        'FAIL',
        'P1',
        '正在试听预设音频时点击「启动实时麦克风」，quickPlayer 未调用 pause()，扬声器试听声音会直接串入麦克风形成二次变声/回声'
      );
    }

    // ---- FUNC-04: Switching engine pill while running warns instead of lying in dock ----
    const func04 = await cdp.evalJs(`(() => {
      document.querySelectorAll('.nav-item')[2].click(); // Page routing
      const beforeStarts = window.__TEST_STATE__.invokes.filter(x => x.cmd === 'start_engine').length;
      document.querySelector('.engine-pill[data-backend="onnx"]').click();
      const afterStarts = window.__TEST_STATE__.invokes.filter(x => x.cmd === 'start_engine').length;
      return {
        isRunning: window.__AVB_STATE__.isRunning,
        dockTag: document.getElementById('dockEngineTag').textContent,
        restartedEngine: afterStarts > beforeStarts,
        toastMsg: document.getElementById('toast').classList.contains('show') ? document.getElementById('toast').textContent : ''
      };
    })()`);
    if (func04.isRunning && func04.dockTag === 'ONNX' && !func04.restartedEngine) {
      record(
        'FUNC-04',
        'Functional',
        '实时运行中切换底层引擎，界面显示已切换但底层进程仍跑旧引擎',
        'FAIL',
        'P1',
        `引擎运行中从 dsp-anime 点击 ONNX 后，侧栏标签立即改为 "${func04.dockTag}"，但未重启 avb_host 也未弹提示告知需重启生效`
      );
    } else {
      record('FUNC-04', 'Functional', '实时运行中切换引擎状态诚实且有重启提示', 'PASS', 'P1', `dockTag=${func04.dockTag}, toast="${func04.toastMsg}"`);
    }

    // Stop engine, then test FUNC-07 (error banner visible on Page routing)
    const func07 = await cdp.evalJs(`(async () => {
      await toggleEngine(); // stop
      window.__TEST_STATE__.failNext.start_engine = 'ONNX model paths are unset in profile config.';
      await toggleEngine(); // attempt start while on Page routing
      const errEl = document.getElementById('liveError');
      const rect = errEl.getBoundingClientRect();
      return {
        activePage: document.querySelector('.page.active').id,
        errText: errEl.textContent,
        errVisibleWidth: rect.width,
        errVisibleHeight: rect.height
      };
    })()`);
    if (func07.activePage !== 'page-studio' && func07.errText && func07.errVisibleHeight === 0) {
      record(
        'FUNC-07',
        'Functional',
        '在路由页/训练页点击侧栏启动引擎失败时，错误提示被隐藏不可见',
        'FAIL',
        'P0',
        `当前在 ${func07.activePage}，启动报错 "${func07.errText}" 被写入已隐藏的 #page-studio #liveError（实测渲染尺寸 ${func07.errVisibleWidth}x${func07.errVisibleHeight}）`
      );
    } else {
      record('FUNC-07', 'Functional', '跨页启动失败错误提示在侧栏 Dock 常驻可见', 'PASS', 'P0', `activePage=${func07.activePage}, errBox=${Math.round(func07.errVisibleWidth)}x${Math.round(func07.errVisibleHeight)}px`);
    }

    // ---- UX-06: Error banner user-select check ----
    const ux06 = await cdp.evalJs(`(() => {
      document.querySelectorAll('.nav-item')[0].click();
      return getComputedStyle(document.getElementById('liveError')).userSelect;
    })()`);
    if (ux06 === 'none') {
      record(
        'UX-06',
        'Usability',
        '报错横幅 #liveError 无法选中复制文本',
        'WARN',
        'P3',
        `全局 * { user-select: none } 仅放行了 input/pre/textarea，导致 #liveError 计算样式 user-select=${ux06}，用户无法复制报错日志`
      );
    }

    // ---- EDGE-01a: Rapid double-click on card "▶ 试听" triggers concurrent audition ----
    const edge01 = await cdp.evalJs(`(async () => {
      window.__TEST_STATE__.delayMs.run_wav_audition = 250;
      const before = window.__TEST_STATE__.invokes.filter(x => x.cmd === 'run_wav_audition').length;
      const btns = document.querySelectorAll('.vc-try-btn');
      btns[0].click();
      btns[1].click();
      await new Promise(r => setTimeout(r, 380));
      delete window.__TEST_STATE__.delayMs.run_wav_audition;
      const after = window.__TEST_STATE__.invokes.filter(x => x.cmd === 'run_wav_audition').length;
      return { concurrentCalls: after - before };
    })()`);
    if (edge01.concurrentCalls >= 2) {
      record(
        'EDGE-01a',
        'Concurrency',
        '快速连点两张角色卡「▶ 试听」未防重入，触发并发试听竞态',
        'FAIL',
        'P1',
        `250 ms 转换期内连点两张卡触发了 ${edge01.concurrentCalls} 次并发 run_wav_audition（仅禁用了顶部 #playVcBtn，未禁用各卡片 .vc-try-btn）`
      );
    }

    // ---- EDGE-02: Rapid double-click on Benchmark button ----
    const edge02 = await cdp.evalJs(`(async () => {
      document.querySelectorAll('.nav-item')[2].click();
      window.__TEST_STATE__.delayMs.run_benchmark = 250;
      const before = window.__TEST_STATE__.invokes.filter(x => x.cmd === 'run_benchmark').length;
      const btn = document.getElementById('benchRunBtn');
      btn.click();
      const disabledMid = btn.disabled;
      btn.click();
      await new Promise(r => setTimeout(r, 350));
      delete window.__TEST_STATE__.delayMs.run_benchmark;
      const after = window.__TEST_STATE__.invokes.filter(x => x.cmd === 'run_benchmark').length;
      return { disabledMid, calls: after - before };
    })()`);
    if (edge02.calls >= 2 || !edge02.disabledMid) {
      record(
        'EDGE-02',
        'Concurrency',
        '「运行实时性能压测」按钮运行期未禁用，连点触发重复压测',
        'FAIL',
        'P2',
        `压测进行中 btn.disabled=${edge02.disabledMid}，连点触发了 ${edge02.calls} 次并发 run_benchmark`
      );
    } else {
      record('EDGE-02', 'Concurrency', '压测按钮防重入加锁有效', 'PASS', 'P2', `disabledMid=${edge02.disabledMid}, calls=${edge02.calls}`);
    }

    // ---- EDGE-04b: Runtime Promise Rejection handling on runBenchmark ----
    const excBefore = unhandledExceptions.length;
    await cdp.evalJs(`(async () => {
      window.__TEST_STATE__.rejectNext.run_benchmark = 'Sidecar avb_host binary missing';
      document.getElementById('benchRunBtn').click();
      await new Promise(r => setTimeout(r, 150));
    })()`);
    const benchTextAfterReject = await cdp.evalJs(`document.getElementById('benchOut').textContent`);
    if (unhandledExceptions.length > excBefore || benchTextAfterReject.includes('正在压测')) {
      record(
        'EDGE-04b',
        'ErrorHandling',
        'Tauri 返回 Err 时压测界面永久卡死在「正在压测...」且抛出未捕获异常',
        'FAIL',
        'P1',
        `新增未捕获异常 ${unhandledExceptions.length - excBefore} 条，控制台输出永久停留于 "${benchTextAfterReject}"`
      );
    } else {
      record('EDGE-04b', 'ErrorHandling', 'Tauri Err 被安全捕获并展示错误且恢复按钮', 'PASS', 'P1', benchTextAfterReject.replace(/\n/g, ' '));
    }

    // ---- DNA-01: Test Voice DNA Teleprompter + Profiler + Target Curator + Parallel DTW Aligner ----
    const dnaRes = await cdp.evalJs(`(async () => {
      document.querySelectorAll('.nav-item')[1].click(); // Page Voice DNA
      const prompterSegs = document.querySelectorAll('#prompterBox .prompter-seg').length;
      await analyzeVoiceSource('male_zh');
      document.querySelectorAll('.nav-item')[3].click(); // Page Adaptive Target Studio
      await runTargetCurator();
      document.getElementById('alignParallelChk').checked = true;
      await runDualAlignment();
      return {
        prompterSegs,
        classLabel: document.getElementById('dnaClassLabel').textContent,
        vtlText: document.getElementById('dnaVtl').textContent,
        cardsCount: document.querySelectorAll('#dnaVoiceGrid .dna-card').length,
        curateBadge: document.getElementById('curateRegimeBadge').textContent,
        alignBadge: document.getElementById('alignModeBadge').textContent
      };
    })()`);
    record(
      'DNA-01',
      'CoreFeature',
      '语音学提词器 + Voice DNA + 目标四档路由 + 平行 DTW 对齐全流程',
      dnaRes.prompterSegs >= 2 && dnaRes.cardsCount >= 2 && dnaRes.curateBadge.includes('Few-Shot') && dnaRes.alignBadge === 'parallel_dtw_ridge_768' ? 'PASS' : 'FAIL',
      'P0',
      `提词句=${dnaRes.prompterSegs}, 声纹="${dnaRes.classLabel}", 路由="${dnaRes.curateBadge}", 对齐="${dnaRes.alignBadge}"`
    );

    // ---- A11Y-01, A11Y-03, A11Y-04: Keyboard & ARIA audit ----
    const a11y = await cdp.evalJs(`(() => {
      document.querySelectorAll('.nav-item')[0].click();
      const cards = Array.from(document.querySelectorAll('.voice-card'));
      const focusableCards = cards.filter(c => c.tabIndex >= 0).length;
      const controls = Array.from(document.querySelectorAll('input, select'));
      const unlabeledControls = controls.filter(el => {
        if (el.getAttribute('aria-label') || el.getAttribute('aria-labelledby')) return false;
        if (el.id && document.querySelector('label[for="' + el.id + '"]')) return false;
        return true;
      }).map(el => el.id || el.type);
      const navHasAria = Array.from(document.querySelectorAll('.nav-item')).some(n => n.hasAttribute('aria-current'));
      return { totalCards: cards.length, focusableCards, totalControls: controls.length, unlabeledCount: unlabeledControls.length, unlabeledControls, navHasAria };
    })()`);
    if (a11y.focusableCards === 0) {
      record(
        'A11Y-01',
        'Accessibility',
        '角色卡片不支持键盘 Tab 聚焦与回车选择',
        'FAIL',
        'P2',
        `${a11y.totalCards} 张 .voice-card 均为普通 <div> 且无 tabindex/role/keydown，纯键盘无法切换角色`
      );
    }
    if (a11y.unlabeledCount > 0) {
      record(
        'A11Y-03',
        'Accessibility',
        '表单控件缺少 <label for> 或 aria-label 关联',
        'WARN',
        'P3',
        `${a11y.unlabeledCount}/${a11y.totalControls} 个 input/select 未通过 for/id 或 aria-label 关联语义标签（含 ${a11y.unlabeledControls.slice(0, 6).join(', ')} 等）`
      );
    } else {
      record('A11Y-03', 'Accessibility', '全部表单控件具备 <label for> / aria-label 语义绑定', 'PASS', 'P3', `${a11y.totalControls}/${a11y.totalControls} 全部关联`);
    }

    // ---- PERF-01: Idle polling audit ----
    const idlePollCount = await cdp.evalJs(`(async () => {
      const before = window.__TEST_STATE__.invokes.filter(x => x.cmd === 'get_job_status').length;
      await new Promise(r => setTimeout(r, 3300));
      const after = window.__TEST_STATE__.invokes.filter(x => x.cmd === 'get_job_status').length;
      return after - before;
    })()`);
    if (idlePollCount >= 2) {
      record(
        'PERF-01',
        'Performance',
        '空闲状态下每 1.5 秒永久空转轮询 get_job_status',
        'WARN',
        'P3',
        `无任何后台任务时，3.3 秒内仍触发了 ${idlePollCount} 次 get_job_status IPC 调用（应仅在 job.running 时轮询或改用 Tauri 事件推送）`
      );
    } else {
      record('PERF-01', 'Performance', '空闲态无多余轮询', 'PASS', 'P3', `calls=${idlePollCount}`);
    }

    // ---- PERF-02 & PERF-03: Slider debounce & 20 Hz telemetry stress ----
    const perf23 = await cdp.evalJs(`(async () => {
      await toggleEngine(); // start
      const beforeTune = window.__TEST_STATE__.invokes.filter(x => x.cmd === 'tune_engine').length;
      const sl = document.getElementById('pitchSlider');
      for (let i = 0; i < 10; i++) {
        sl.value = String(i);
        sl.dispatchEvent(new Event('input'));
      }
      await new Promise(r => setTimeout(r, 80));
      const tuneCalls = window.__TEST_STATE__.invokes.filter(x => x.cmd === 'tune_engine').length - beforeTune;
      for (let i = 0; i < 40; i++) {
        window.__TEST_STATE__.emit('telemetry', {
          running: true, bypass: false, in_dbfs: -30 + (i % 15), out_dbfs: -22 + (i % 12),
          avg_hop_ms: 0.85, rtf: 0.043, vad_active: i % 3 !== 0, last_error: ''
        });
      }
      await toggleEngine(); // stop cleanly
      return { tuneCalls, histLen: window.__AVB_STATE__.liveHistoryOut.length };
    })()`);
    record(
      'PERF-02',
      'Performance',
      '滑块高频拖动 25 ms 防抖合并与 20 Hz 遥测渲染',
      perf23.tuneCalls === 1 && perf23.histLen === 72 ? 'PASS' : 'FAIL',
      'P2',
      `10 次连续拖动合并为 ${perf23.tuneCalls} 次 tune_engine IPC；40 帧遥测后波形缓冲长度恒定为 ${perf23.histLen}`
    );

    // ---- PF-01 (G28): First-Run Hardware Preflight 3-state UX & non-blocking audition guard ----
    const pfTest = await cdp.evalJs(`(async () => {
      document.querySelectorAll('.nav-item')[0].click();
      const collapsedWhenGreen = getComputedStyle(document.getElementById('preflightBar')).display === 'none';
      const chipGreenText = document.getElementById('preflightChip').textContent.trim();

      window.__TEST_STATE__.preflightOverride = {
        ok: true, schema_version: 2, os: 'macos', overall: 'live_blocked',
        can_go_live: false, can_audition_offline: true,
        checks: [
          { id: 'audio_capture', status: 'blocked', title: '麦克风输入', detail: '未授麦克风权限', action_label: '打开系统权限设置', action_kind: 'open_os_settings' },
          { id: 'sota_models', status: 'ok', title: 'AI 推理模型', detail: '就绪' }
        ]
      };
      await runPreflightCheck(false);
      const expandedOnBlocked = getComputedStyle(document.getElementById('preflightBar')).display === 'block';
      const hasActionBtn = !!document.querySelector('#preflightList .pf-act-btn');
      const auditionStillEnabled = !document.getElementById('playVcBtn').disabled && !document.getElementById('playOrigBtn').disabled;

      // Restore green state cleanly before layout & visual screenshots
      delete window.__TEST_STATE__.preflightOverride;
      collapsePreflightPanel();
      await runPreflightCheck(false);
      const recollapsed = getComputedStyle(document.getElementById('preflightBar')).display === 'none';
      return { collapsedWhenGreen, chipGreenText, expandedOnBlocked, hasActionBtn, auditionStillEnabled, recollapsed };
    })()`);
    record(
      'PF-01',
      'Preflight/UX',
      '首启硬件环境体检三态切换与「阻塞实时不阻塞离线试听」守卫',
      pfTest.collapsedWhenGreen && pfTest.expandedOnBlocked && pfTest.hasActionBtn && pfTest.auditionStillEnabled && pfTest.recollapsed ? 'PASS' : 'FAIL',
      'P1',
      `green折叠=${pfTest.collapsedWhenGreen}("${pfTest.chipGreenText}"), blocked自动展开=${pfTest.expandedOnBlocked}, 修复按钮=${pfTest.hasActionBtn}, 离线试听可用=${pfTest.auditionStillEnabled}`
    );

    // ---- I18N-01: Trilingual (ZH / EN / RU) live switching + zero Cyrillic overflow ----
    const i18nTest = await cdp.evalJs(`(() => {
      const checkLang = (lang) => {
        window.setLanguage(lang);
        const h2 = document.querySelector('#page-studio .page-title h2')?.textContent?.trim() || '';
        const role0 = document.querySelector('.voice-card .vc-name')?.textContent?.trim() || '';
        const overflow = document.documentElement.scrollWidth > window.innerWidth + 2;
        return { lang, htmlLang: document.documentElement.lang, h2, role0, overflow };
      };
      const en = checkLang('en');
      const ru = checkLang('ru');
      const zh = checkLang('zh');
      return { en, ru, zh };
    })()`);
    const i18nOk =
      i18nTest.en.htmlLang === 'en' &&
      i18nTest.en.h2.includes('Voice Studio') &&
      !i18nTest.en.overflow &&
      i18nTest.ru.htmlLang === 'ru' &&
      i18nTest.ru.h2.includes('Студия') &&
      !i18nTest.ru.overflow &&
      i18nTest.zh.htmlLang === 'zh-CN' &&
      i18nTest.zh.h2.includes('声色工作台') &&
      !i18nTest.zh.overflow;
    record(
      'I18N-01',
      'Localization/UX',
      '软件内中文 / 英文 / 俄文三语实时切换与俄文排版零溢出',
      i18nOk ? 'PASS' : 'FAIL',
      'P1',
      `EN="${i18nTest.en.h2}"/${i18nTest.en.role0}(ovf=${i18nTest.en.overflow}) | RU="${i18nTest.ru.h2}"/${i18nTest.ru.role0}(ovf=${i18nTest.ru.overflow}) | ZH="${i18nTest.zh.h2}"(ovf=${i18nTest.zh.overflow})`
    );

    // ---- VIS-01: WCAG 2.1 Contrast Ratio Audit across all 3 pages ----
    const contrastIssues = await cdp.evalJs(`(() => {
      function parseRgba(str) {
        const m = str.match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?\\)/);
        if (!m) return [0, 0, 0, 0];
        return [+m[1], +m[2], +m[3], m[4] === undefined ? 1 : +m[4]];
      }
      function blend(fg, bg) {
        const a = fg[3];
        return [
          Math.round(fg[0] * a + bg[0] * (1 - a)),
          Math.round(fg[1] * a + bg[1] * (1 - a)),
          Math.round(fg[2] * a + bg[2] * (1 - a)),
          1
        ];
      }
      function relLum([r, g, b]) {
        const s = [r, g, b].map(v => {
          v /= 255;
          return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
        });
        return 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2];
      }
      function ratio(c1, c2) {
        const l1 = relLum(c1), l2 = relLum(c2);
        return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
      }
      function effectiveBg(el) {
        const chain = [];
        let cur = el;
        while (cur && cur.nodeType === 1) {
          const cs = getComputedStyle(cur);
          const bgImg = cs.backgroundImage;
          if (bgImg && bgImg.includes('gradient')) {
            // Sample the brightest gradient stop for worst-case white-text contrast
            const stops = [...bgImg.matchAll(/rgb\\(\\d+,\\s*\\d+,\\s*\\d+\\)/g)].map(m => parseRgba(m[0]));
            if (stops.length) return { color: stops[0], isGrad: true };
          }
          const c = parseRgba(cs.backgroundColor);
          if (c[3] > 0) chain.unshift(c);
          cur = cur.parentElement;
        }
        let acc = [8, 10, 15, 1];
        for (const c of chain) acc = blend(c, acc);
        return { color: acc, isGrad: false };
      }

      const fails = [];
      const seen = new Set();
      const navCount = document.querySelectorAll('.nav-item').length;
      for (let p = 0; p < navCount; p++) {
        document.querySelectorAll('.nav-item')[p].click();
        const pageId = document.querySelector('.page.active').id;
        for (const el of document.querySelectorAll('*')) {
          const rect = el.getBoundingClientRect();
          if (rect.width === 0 || rect.height === 0) continue;
          const directText = Array.from(el.childNodes).filter(n => n.nodeType === 3 && n.textContent.trim()).map(n => n.textContent.trim()).join(' ');
          // Skip pure emoji glyphs (rendered as full-color bitmap icons, not foreground-colored text)
          if (!directText || !/[a-zA-Z0-9\u4e00-\u9fff]/.test(directText)) continue;
          const cs = getComputedStyle(el);
          const fg = parseRgba(cs.color);
          const bg = effectiveBg(el);
          const cr = ratio(fg, bg.color);
          const fontSize = parseFloat(cs.fontSize);
          const isLarge = fontSize >= 18 || (fontSize >= 14 && parseInt(cs.fontWeight, 10) >= 700);
          const minReq = isLarge ? 3.0 : 4.5;
          if (cr < minReq) {
            const key = el.className + '|' + cs.color + '|' + bg.color.join(',');
            if (!seen.has(key)) {
              seen.add(key);
              fails.push({
                page: pageId,
                selector: el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') + (el.className ? '.' + String(el.className).trim().replace(/\\s+/g, '.') : ''),
                text: directText.slice(0, 26),
                fontSize,
                ratio: +cr.toFixed(2),
                minReq,
                fg: cs.color,
                bg: 'rgb(' + bg.color.slice(0, 3).join(',') + ')' + (bg.isGrad ? ' (grad)' : '')
              });
            }
          }
        }
      }
      document.querySelectorAll('.nav-item')[0].click();
      return fails;
    })()`);

    if (contrastIssues.length > 0) {
      record(
        'VIS-01',
        'Visual/Contrast',
        `发现 ${contrastIssues.length} 类元素未通过 WCAG 2.1 AA 对比度标准`,
        'FAIL',
        'P2',
        contrastIssues.map((x) => `${x.selector} ("${x.text}" ${x.fontSize}px: ${x.ratio}:1 < ${x.minReq}:1)`).join(' ; '),
        JSON.stringify(contrastIssues)
      );
    } else {
      record('VIS-01', 'Visual/Contrast', 'WCAG 2.1 AA 对比度全量通过', 'PASS', 'P2', '全部可见文本达标');
    }

    // ---- VIS-02, VIS-03, VIS-04, VIS-05: Multi-Viewport Layout, Overflow, Overlap & Screenshots ----
    // Seed a clean audition waveform first so screenshots represent realistic active state
    await cdp.evalJs(`(async () => {
      document.querySelectorAll('.nav-item')[0].click();
      applyRole('anime_girl', false);
      document.getElementById('liveError').style.display = 'none';
      await runQuickPresetAudition();
    })()`);

    const viewports = [
      { label: 'min_940x680', w: winDims.minWidth, h: winDims.minHeight },
      { label: 'default_1180x820', w: winDims.defWidth, h: winDims.defHeight },
      { label: 'wide_1440x900', w: 1440, h: 900 },
    ];

    const layoutReport = {};
    for (const vp of viewports) {
      await cdp.send('Emulation.setDeviceMetricsOverride', {
        width: vp.w,
        height: vp.h,
        deviceScaleFactor: 2,
        mobile: false,
      });
      await cdp.evalJs(`window.dispatchEvent(new Event('resize'))`);
      await new Promise((r) => setTimeout(r, 150));

      const metrics = await cdp.evalJs(`(() => {
        const out = { pages: {} };
        const sidebar = document.querySelector('aside.sidebar');
        const sbRect = sidebar.getBoundingClientRect();
        const dockRect = document.querySelector('.live-dock').getBoundingClientRect();
        out.sidebarOverflowY = sidebar.scrollHeight > sidebar.clientHeight;
        out.dockClippedBottom = dockRect.bottom > window.innerHeight + 1;

        const navCount = document.querySelectorAll('.nav-item').length;
        for (let p = 0; p < navCount; p++) {
          document.querySelectorAll('.nav-item')[p].click();
          const main = document.querySelector('main.content');
          const pageEl = document.querySelector('.page.active');
          const pageInfo = {
            horizOverflow: main.scrollWidth > main.clientWidth + 1,
            scrollW: main.scrollWidth,
            clientW: main.clientWidth,
            scrollH: main.scrollHeight,
            clientH: main.clientHeight,
          };
          if (pageEl.id === 'page-studio') {
            const cards = Array.from(document.querySelectorAll('.voice-card'));
            const rows = new Map();
            for (const c of cards) {
              const top = Math.round(c.getBoundingClientRect().top);
              rows.set(top, (rows.get(top) || 0) + 1);
            }
            const rowCounts = Array.from(rows.values());
            const waveRect = document.querySelector('.wave-stage').getBoundingClientRect();
            const capRect = document.querySelector('.wave-overlay-label').getBoundingClientRect();
            const canvas = document.getElementById('waveCanvas');
            const faderCard = document.querySelector('#page-studio .card').getBoundingClientRect();
            pageInfo.cardRowCounts = rowCounts;
            pageInfo.waveCaptionOverlapsCanvas =
              capRect.bottom > waveRect.top + 1 && capRect.top < waveRect.bottom - 1;
            pageInfo.waveCaptionHeight = Math.round(capRect.height);
            pageInfo.waveCaptionWidthPct = Math.round((capRect.width / waveRect.width) * 100);
            pageInfo.faderAboveFold = faderCard.top < window.innerHeight;
            pageInfo.canvasRetinaMatch = canvas.width === Math.floor(canvas.clientWidth * window.devicePixelRatio);
          }
          out.pages[pageEl.id] = pageInfo;
        }
        document.querySelectorAll('.nav-item')[0].click();
        return out;
      })()`);
      layoutReport[vp.label] = metrics;

      // Capture real visual screenshots for manual/visual inspection
      if (vp.label === 'min_940x680') {
        await cdp.evalJs(`document.querySelectorAll('.nav-item')[0].click()`);
        await cdp.screenshot(path.join(SCREENSHOT_DIR, 'audit_min_940x680_studio.png'));
        await cdp.evalJs(`document.querySelectorAll('.nav-item')[2].click()`);
        await cdp.screenshot(path.join(SCREENSHOT_DIR, 'audit_min_940x680_routing.png'));
      } else if (vp.label === 'default_1180x820') {
        await cdp.evalJs(`document.querySelectorAll('.nav-item')[0].click()`);
        await cdp.screenshot(path.join(SCREENSHOT_DIR, 'audit_default_1180x820_studio.png'));
        await cdp.evalJs(`document.querySelectorAll('.nav-item')[1].click()`);
        await cdp.screenshot(path.join(SCREENSHOT_DIR, 'audit_default_1180x820_voice_dna.png'));
        await cdp.evalJs(`document.querySelectorAll('.nav-item')[3].click()`);
        await cdp.screenshot(path.join(SCREENSHOT_DIR, 'audit_default_1180x820_train.png'));
      }
    }

    // Evaluate VIS-02 / VIS-03 / VIS-04 / VIS-05 from real measured layout metrics
    const minM = layoutReport.min_940x680;
    const defM = layoutReport.default_1180x820;
    const wideM = layoutReport.wide_1440x900;

    const anyHorizOverflow = Object.values(layoutReport).some((vp) =>
      Object.values(vp.pages).some((p) => p.horizOverflow)
    );
    record(
      'VIS-02',
      'Layout',
      '多视口（940x680 / 1180x820 / 1440x900）水平溢出与侧栏裁切检查',
      !anyHorizOverflow && !minM.dockClippedBottom ? 'PASS' : 'FAIL',
      'P1',
      `最小窗口 940x680: horizOverflow=${anyHorizOverflow}, sidebarOverflowY=${minM.sidebarOverflowY}, dockClippedBottom=${minM.dockClippedBottom}`
    );

    const orphanDesc = `940px 行分布=[${minM.pages['page-studio'].cardRowCounts}], 1180px 行分布=[${defM.pages['page-studio'].cardRowCounts}], 1440px 行分布=[${wideM.pages['page-studio'].cardRowCounts}]`;
    const hasOrphan = [minM, defM, wideM].some((m) => {
      const rc = m.pages['page-studio'].cardRowCounts;
      return rc.length > 1 && rc[rc.length - 1] < rc[0];
    });
    record(
      'VIS-03',
      'Visual/Layout',
      '12 张声色卡片网格末行均衡度与首屏折叠分析',
      hasOrphan ? 'WARN' : 'PASS',
      'P3',
      `${orphanDesc}（${hasOrphan ? '存在末行孤儿缺口' : '三视口末行零孤儿均衡'}）；默认 1180x820 调音台首屏可见=${defM.pages['page-studio'].faderAboveFold}`
    );

    const capWarn = minM.pages['page-studio'].waveCaptionOverlapsCanvas || minM.pages['page-studio'].waveCaptionHeight > 28;
    record(
      'VIS-04',
      'Visual/Layout',
      '长音频日志在波形图区域无遮挡与单行截断检测',
      capWarn ? 'FAIL' : 'PASS',
      'P2',
      `940x680 实测 .wave-overlay-label 高度 ${minM.pages['page-studio'].waveCaptionHeight}px，与波形画布重叠=${minM.pages['page-studio'].waveCaptionOverlapsCanvas}`
    );

    record(
      'VIS-05',
      'Visual/Canvas',
      'Retina (DPR=2) 波形 Canvas 物理像素匹配',
      defM.pages['page-studio'].canvasRetinaMatch ? 'PASS' : 'FAIL',
      'P2',
      `default_1180x820 canvasRetinaMatch=${defM.pages['page-studio'].canvasRetinaMatch}`
    );

    // ---- UPD-01: Signed Auto-Updater UI Banner, Trilingual Sync, Progress & Dismiss ----
    const upd01 = await cdp.evalJs(`(async () => {
      window.__TEST_STATE__.updateOverride = {
        ok: true,
        available: true,
        offline: false,
        current_version: '2.0.4',
        version: '2.0.5',
        notes: 'Signed Ed25519 in-app auto-updater & 5-vendor GPU optimizations',
        pub_date: '2026-12-29T00:00:00Z'
      };
      await window.checkForUpdate(true);
      const banner = document.getElementById('updateBanner');
      const visibleAfterCheck = getComputedStyle(banner).display !== 'none';
      const zhTitle = document.getElementById('updateBannerTitle').textContent;
      const btnHasClass = document.getElementById('checkUpdateBtn').classList.contains('has-update');
      window.setLanguage('en');
      const enTitle = document.getElementById('updateBannerTitle').textContent;
      window.setLanguage('ru');
      const ruTitle = document.getElementById('updateBannerTitle').textContent;
      window.setLanguage('zh');
      window.__TEST_STATE__.emit('update-progress', { phase: 'downloading', version: '2.0.5', downloaded: 5242880, total: 10485760, percent: 50 });
      const progWidth = document.getElementById('updateProgressFill').style.width;
      window.dismissUpdateBanner();
      const hiddenAfterDismiss = getComputedStyle(banner).display === 'none';
      window.__TEST_STATE__.updateOverride = null;
      return { visibleAfterCheck, btnHasClass, zhTitle, enTitle, ruTitle, progWidth, hiddenAfterDismiss };
    })()`);
    const updOk =
      upd01.visibleAfterCheck &&
      upd01.btnHasClass &&
      upd01.zhTitle.includes('2.0.5') &&
      upd01.enTitle.includes('2.0.5') &&
      upd01.ruTitle.includes('2.0.5') &&
      upd01.progWidth === '50%' &&
      upd01.hiddenAfterDismiss;
    record(
      'UPD-01',
      'Functional',
      '应用内签名自动更新横幅、三语同步、进度条与收起交互',
      updOk ? 'PASS' : 'FAIL',
      'P1',
      `visible=${upd01.visibleAfterCheck}, hasUpdate=${upd01.btnHasClass}, prog=${upd01.progWidth}, dismiss=${upd01.hiddenAfterDismiss}`
    );

    record(
      'PERF-04',
      'Stability',
      '运行时 console.error / pageerror 汇总',
      consoleErrors.length === 0 ? 'PASS' : 'WARN',
      'P2',
      `console.error=${consoleErrors.length}, unhandledExceptions=${unhandledExceptions.length}（含 EDGE-04b 注入的 1 次预期异常）`
    );

    // Save structured JSON report
    const reportPath = path.join(SCREENSHOT_DIR, 'ui_ux_audit_report.json');
    fs.writeFileSync(reportPath, JSON.stringify({ results, layoutReport, contrastIssues, screenshots: fs.readdirSync(SCREENSHOT_DIR) }, null, 2));

    const counts = {
      PASS: results.filter((r) => r.status === 'PASS').length,
      WARN: results.filter((r) => r.status === 'WARN').length,
      FAIL: results.filter((r) => r.status === 'FAIL').length,
    };
    console.log(`\n=== SUMMARY: PASS=${counts.PASS} | WARN=${counts.WARN} | FAIL=${counts.FAIL} ===`);
    console.log(`JSON report : ${reportPath}`);
    console.log(`Screenshots : ${SCREENSHOT_DIR}`);
  } finally {
    cdp?.close();
    chrome.kill('SIGTERM');
    await new Promise((resolve) => {
      chrome.once('exit', resolve);
      setTimeout(resolve, 800);
    });
    server.close();
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true });
    } catch {}
  }
}

main().catch((err) => {
  console.error('[SUITE FATAL]', err);
  process.exit(1);
});
