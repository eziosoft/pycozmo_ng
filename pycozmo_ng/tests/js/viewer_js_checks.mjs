/**
 * Browser-JS integrity checks for the web viewer.
 *
 * Run directly: `node pycozmo_ng/tests/js/viewer_js_checks.mjs`
 * or via the pytest wrapper (`pycozmo_ng/tests/test_viewer_js.py`), which
 * skips cleanly when Node is absent. Exit code 0 = all checks pass.
 *
 * Checks:
 * 1. Referential integrity of index.html's inline module script: every
 *    called or constructed identifier must be declared, imported, or a
 *    known browser/three.js global. `node --check` passes a script whose
 *    calls point at functions that no longer exist — this is the check
 *    that would have caught "connectWS is not defined" after the actions
 *    extraction (found in live testing on 2026-10-25).
 * 2. actions.js smoke test against a stub WebSocket: the message shape of
 *    every Browser action and the not-open send guard.
 *
 * Limitations: the static scan covers call/new positions only — a bare
 * reference (e.g. `setTimeout(gone, 100)`) is not flagged. Comments,
 * strings and template-literal text are stripped before scanning, so
 * doc-comment mentions like `tick(robotPose)` are not counted.
 */

import { readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const staticDir = path.resolve(here, '..', '..', 'web', 'static');
// Optional argv[2]: index.html path override (used by tests to prove the
// referential-integrity scan catches a broken page).
const htmlPath = process.argv[2];

const failures = [];
function check(name, ok, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures.push(name);
}

// ---------------------------------------------------------------------------
// Minimal tokenizer: strip comments and string/template *contents* so only
// real code identifiers are scanned. ${...} expressions inside templates are
// preserved (as a parenthesised group) because they contain real code.
// ---------------------------------------------------------------------------
function stripCommentsAndStrings(js) {
  let out = '';
  let i = 0;
  let mode = null; // null | 'line' | 'block' | "'" | '"' | '`' | 'tpl'
  while (i < js.length) {
    const c = js[i];
    const next = js[i + 1];
    if (mode === 'line') {
      if (c === '\n') { mode = null; out += c; }
      i += 1;
      continue;
    }
    if (mode === 'block') {
      if (c === '*' && next === '/') { mode = null; i += 2; } else { i += 1; }
      continue;
    }
    if (mode === "'" || mode === '"') {
      if (c === '\\') { i += 2; continue; }
      if (c === mode) mode = null;
      i += 1;
      continue;
    }
    if (mode === '`') {
      if (c === '\\') { i += 2; continue; }
      if (c === '`') { mode = null; i += 1; continue; }
      if (c === '$' && next === '{') { out += '('; mode = 'tpl'; i += 2; continue; }
      i += 1;
      continue;
    }
    if (mode === 'tpl') {
      if (c === '}') { out += ')'; mode = '`'; i += 1; continue; }
      out += c;
      i += 1;
      continue;
    }
    if (c === '/' && next === '/') { mode = 'line'; i += 2; continue; }
    if (c === '/' && next === '*') { mode = 'block'; i += 2; continue; }
    if (c === "'" || c === '"' || c === '`') { mode = c; i += 1; continue; }
    out += c;
    i += 1;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Check 1 — referential integrity (inline script + every static/*.js module)
// ---------------------------------------------------------------------------
function checkFileReferences(label, js) {
  const defined = new Set([
    // keywords / browser & three.js globals
    'Math', 'JSON', 'Object', 'Array', 'String', 'Number', 'Boolean', 'Promise', 'Set', 'Map',
    'WeakSet', 'WeakMap', 'Date', 'RegExp', 'Error', 'Symbol', 'Intl', 'Reflect', 'Proxy',
    'isNaN', 'parseInt', 'parseFloat', 'encodeURIComponent', 'decodeURIComponent',
    'structuredClone', 'queueMicrotask', 'performance', 'requestAnimationFrame',
    'cancelAnimationFrame', 'setInterval', 'setTimeout', 'clearTimeout', 'clearInterval',
    'fetch', 'document', 'window', 'location', 'navigator', 'history', 'localStorage',
    'sessionStorage', 'alert', 'console', 'URL', 'URLSearchParams', 'Blob', 'FileReader',
    'Image', 'CustomEvent', 'Event', 'WebSocket', 'FormData', 'getComputedStyle',
    'matchMedia', 'requestIdleCallback', 'IntersectionObserver', 'ResizeObserver',
    'undefined', 'NaN', 'Infinity', 'arguments', 'this', 'super', 'async',
    'Float32Array', 'Float64Array', 'Uint8Array', 'Uint8ClampedArray', 'Int8Array',
    'Uint16Array', 'Int16Array', 'Uint32Array', 'Int32Array', 'ArrayBuffer', 'DataView',
    'TextEncoder', 'TextDecoder',
    'if', 'while', 'for', 'switch', 'catch', 'return', 'function', 'new', 'typeof', 'void',
    'delete', 'in', 'of', 'await', 'yield', 'else', 'do', 'case', 'throw', 'break', 'continue',
  ]);
  const addIdentifier = (raw) => {
    let name = raw.trim();
    // renamed binding: `b: c` — the bound name is after the colon
    if (name.includes(':')) name = name.slice(name.lastIndexOf(':') + 1);
    else name = name.split(/\s+as\s+/).pop();
    // strip declared default values: `keyFn = ...` or `d = 1`
    name = name.split('=')[0].replace(/[{}[\]]/g, '').trim();
    if (name) defined.add(name);
  };
  for (const re of [
    /\b(?:const|let|var|function|class)\s+([A-Za-z_$][\w$]*)/g,
    // destructured object parameters: function f({ a, b }) { — the property
    // names are parameter bindings and may be called bare.
    /function\s+[A-Za-z_$][\w$]*\s*\(\s*\{([^}]*)\}/g,
    // parameter lists (plain and defaulted): collect the parameter names, so
    // e.g. `keyFn = (k) => k` followed by a call `keyFn(k)` is not flagged.
    /function\s+[A-Za-z_$][\w$]*\s*\(([^)]*)/g,
    // destructured declarations: const { a, b: c, d = 1 } = f() — the
    // bound names (c for `b: c`, d for `d = 1`) are in scope afterwards.
    /\b(?:const|let|var)\s*\{([^}]*)\}\s*=/g,
    /\b(?:const|let|var)\s*\[([^\]]*)\]\s*=/g,
    /import\s*\{([^}]*)\}\s*from/g,
    /import\s*\*\s*as\s+([A-Za-z_$][\w$]*)/g,
    /import\s+([A-Za-z_$][\w$]*)\s+from/g,
  ]) {
    for (const hit of js.matchAll(re)) {
      if (hit[1].includes(',')) {
        for (const part of hit[1].split(',')) {
          // Strip default values from parameter lists: `keyFn = (k` -> keyFn
          const token = part.split('=')[0];
          addIdentifier(token);
        }
      } else {
        addIdentifier(hit[1]);
      }
    }
  }

  // Every identifier at a call or constructor position must be defined.
  // Property calls (obj.foo()) are excluded — only bare/global names checked.
  const callRe = /(?<![\w$.])([A-Za-z_$][\w$]*)\s*\(/g;
  const unknown = new Set();
  for (const hit of js.matchAll(callRe)) {
    if (!defined.has(hit[1])) unknown.add(hit[1]);
  }
  check(
    `referential integrity: ${label} — no calls to undefined identifiers`,
    unknown.size === 0,
    unknown.size ? [...unknown].join(', ') : ''
  );
}

function checkInlineScriptReferences() {
  const html = readFileSync(htmlPath ?? path.join(staticDir, 'index.html'), 'utf8');
  const m = html.match(/<script type="module">([\s\S]*?)<\/script>/);
  if (!m) {
    check('index.html has an inline module script', false);
    return;
  }
  checkFileReferences('index.html inline script', stripCommentsAndStrings(m[1]));
}

function checkStaticModules() {
  const files = readdirSync(staticDir).filter((name) => name.endsWith('.js')).sort();
  check('static/ has js modules to scan', files.length > 0);
  for (const name of files) {
    const src = readFileSync(path.join(staticDir, name), 'utf8');
    checkFileReferences(name, stripCommentsAndStrings(src));
  }
}

// ---------------------------------------------------------------------------
// Check 2 — actions.js smoke test against a stub WebSocket
// ---------------------------------------------------------------------------
async function checkActionsModule() {
  const preset = globalThis.WebSocket;

  class FakeWS {
    static OPEN = 1;
    constructor(url) {
      this.url = url;
      this.readyState = FakeWS.OPEN;
      this.sent = [];
      FakeWS.last = this;
    }
    send(data) { this.sent.push(data); }
    close() { this.readyState = 3; }
  }
  globalThis.WebSocket = FakeWS;

  try {
    const actionsUrl = pathToFileURL(path.join(staticDir, 'actions.js')).href;
    const { createActions, MESSAGE_TYPES } = await import(actionsUrl);

    check(
      'MESSAGE_TYPES covers the 9 wire types',
      MESSAGE_TYPES.length === 9 &&
        ['control', 'navigate_to', 'navigate_cancel', 'approach_cube', 'dock',
          'camera_settings', 'say', 'test_mode', 'astar_toggle']
          .every((t) => MESSAGE_TYPES.includes(t)),
      MESSAGE_TYPES.join(',')
    );

    const actions = createActions({ url: 'ws://test' });
    actions.connect();
    check('connect() opens a socket', FakeWS.last instanceof FakeWS);
    FakeWS.last.onopen?.();

    const expectSend = (fn, expected, name) => {
      FakeWS.last.sent.length = 0;
      fn();
      const got = FakeWS.last.sent[0];
      check(name, got === JSON.stringify(expected), got ?? '(nothing sent)');
    };

    expectSend(() => actions.dock(), { type: 'dock' }, 'dock message shape');
    expectSend(() => actions.navigateTo(1.5, -2.5),
      { type: 'navigate_to', x: 1.5, z: -2.5 }, 'navigate_to message shape');
    expectSend(() => actions.cancelNavigation(),
      { type: 'navigate_cancel' }, 'navigate_cancel message shape');
    expectSend(() => actions.approachCube('cube_2'),
      { type: 'approach_cube', cube_id: 'cube_2' }, 'approach_cube message shape');
    expectSend(() => actions.say('hi'),
      { type: 'say', text: 'hi' }, 'say message shape');
    expectSend(() => actions.setTestMode(true),
      { type: 'test_mode', enabled: true }, 'test_mode message shape');
    expectSend(() => actions.setAstar(false),
      { type: 'astar_toggle', enabled: false }, 'astar_toggle message shape');
    expectSend(() => actions.setCameraSettings({ gain: 2 }),
      { type: 'camera_settings', gain: 2 }, 'camera_settings message shape');

    // setControlKeys serialises the held-key Set to a plain array.
    FakeWS.last.sent.length = 0;
    actions.setControlKeys(new Set(['w', ' ']));
    check('control message shape',
      FakeWS.last.sent[0] === JSON.stringify({ type: 'control', keys: ['w', ' '] }),
      FakeWS.last.sent[0] ?? '(nothing sent)');

    // Guard: nothing is sent while the socket is not OPEN.
    FakeWS.last.readyState = 0;
    FakeWS.last.sent.length = 0;
    actions.dock();
    check('no send when socket is not open', FakeWS.last.sent.length === 0);
  } finally {
    if (preset === undefined) delete globalThis.WebSocket;
    else globalThis.WebSocket = preset;
  }
}

await checkInlineScriptReferences();
await checkStaticModules();
await checkActionsModule();

if (failures.length > 0) {
  console.error(`\nviewer JS checks FAILED (${failures.length}): ${failures.join('; ')}`);
  process.exit(1);
}
console.log('\nviewer JS checks: all passed');
