// Remote control — keyboard driving. Keys held in `heldKeys` are pushed
// to the robot every 50 ms; the HUD highlights held keys. The dock key
// (Z) is sent as an immediate action, not a held key.

export function createRemoteControl(actions) {
  const CONTROL_KEYS = {
    w: 'drive fwd', s: 'drive rev', a: 'spin left', d: 'spin right',
    r: 'head up', f: 'head down', t: 'lift up', g: 'lift down',
    ' ': 'stop all',
  };
  const heldKeys = new Set();
  const controlKeyEls = document.querySelectorAll('.ctl-key');

  function sendControl() {
    actions.setControlKeys(heldKeys);
  }

  setInterval(sendControl, 50);

  function describeKeys(keys) {
    const names = [];
    for (const k of keys) {
      if (k === ' ') names.push('SPACE');
      else names.push(k.toUpperCase());
    }
    return names;
  }

  function updateControlHud() {
    for (const el of controlKeyEls) {
      const k = el.dataset.key;
      if (k in CONTROL_KEYS) {
        el.classList.toggle('active', heldKeys.has(k));
      }
    }
    const titleEl = document.getElementById('controls-title');
    if (titleEl) {
      titleEl.textContent =
        heldKeys.size > 0
          ? `Driving: ${describeKeys(heldKeys).join(' + ')}`
          : 'Remote control — keys register while this tab is focused';
    }
  }

  function clearHeld() {
    if (heldKeys.size === 0) return;
    heldKeys.clear();
    sendControl();
    updateControlHud();
  }

  function normalizeKey(e) {
    if (e.key === ' ') return ' ';
    if (e.key.length === 1) return e.key.toLowerCase();
    return e.key;
  }

  function onKeyDown(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const norm = normalizeKey(e);
    if (e.repeat) return;
    if (norm === 'z') { e.preventDefault(); actions.dock(); return; }
    if (!(norm in CONTROL_KEYS)) return;
    e.preventDefault();
    heldKeys.add(norm);
    sendControl();
    updateControlHud();
  }

  function onKeyUp(e) {
    const norm = normalizeKey(e);
    if (!(norm in CONTROL_KEYS)) return;
    heldKeys.delete(norm);
    sendControl();
    updateControlHud();
  }

  window.addEventListener('keydown', onKeyDown, { capture: true });
  window.addEventListener('keyup', onKeyUp, { capture: true });
  window.addEventListener('blur', clearHeld);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) clearHeld();
  });
  window.addEventListener('beforeunload', () => {
    heldKeys.clear();
    sendControl();
  });
}
