// Telemetry HUD — the right-column telemetry rows. The element lookups
// are cached once; `update` is fed the broadcast state plus the text
// values that only the page's entity syncs can produce (cube/ArUco
// counts) and the path-trail point count from the map overlays.

export function createTelemetryHud() {
  const cubesEl = document.getElementById('tel-cubes');
  const chargerEl = document.getElementById('tel-charger');
  const arucoEl = document.getElementById('tel-aruco');
  const pathEl = document.getElementById('tel-path');
  const statusEl = document.getElementById('tel-status');
  const batteryEl = document.getElementById('tel-battery');
  const speedEl = document.getElementById('tel-speed');
  const headEl = document.getElementById('tel-head');
  const attitudeEl = document.getElementById('tel-attitude');
  const liftEl = document.getElementById('tel-lift');
  const carryEl = document.getElementById('tel-carry');
  const wheelLEl = document.getElementById('tel-wheel-l');
  const wheelREl = document.getElementById('tel-wheel-r');
  const cliffEl = document.getElementById('tel-cliff');

  function update(state, extras) {
    if (extras.cubesText != null) cubesEl.textContent = extras.cubesText;
    if (extras.arucoText != null) arucoEl.textContent = extras.arucoText;

    // Charger — one static landmark; null means never fused yet (COZMO-65)
    const charger = state.charger;
    chargerEl.textContent =
      charger ? `${Math.round((charger.confidence ?? 1) * 100)}%` : '--';

    if (extras.pathCount != null) pathEl.textContent = `${extras.pathCount} pts`;

    if (!state.telemetry) return;
    const t = state.telemetry;

    if (t.on_charger || t.charging) {
      statusEl.textContent = 'CHARGING';
      statusEl.className = 'tel-value charging';
    } else {
      statusEl.textContent = 'IDLE';
      statusEl.className = 'tel-value';
    }

    const bat = t.battery_voltage;
    if (bat) {
      batteryEl.textContent = `${bat.toFixed(2)}V`;
      const pct = Math.round(((bat - 3.2) / (4.2 - 3.2)) * 100);
      if (pct < 15) batteryEl.className = 'tel-value weak';
      else if (pct < 40) batteryEl.className = 'tel-value warn';
      else batteryEl.className = 'tel-value';
    }

    const speed = Math.max(
      Math.abs(t.left_wheel_speed || 0),
      Math.abs(t.right_wheel_speed || 0)
    );
    speedEl.textContent = speed > 0.01 ? `${speed.toFixed(0)} mm/s` : '0 mm/s';

    const head = t.head_angle;
    headEl.textContent = head != null ? `${head.toFixed(1)}\u00b0` : '--\u00b0';

    const att = t.attitude;
    attitudeEl.textContent = att
      ? `R ${att.roll.toFixed(1)} P ${att.pitch.toFixed(1)} Y ${att.yaw.toFixed(1)}\u00b0`
      : '--\u00b0';

    const lift = t.lift_height;
    liftEl.textContent = lift != null ? `${lift.toFixed(1)} mm` : '-- mm';

    // Carry status — post-grab visibility heuristic (carry_state.py):
    // carrying = cube on the forks (out of frame), none = no cube,
    // unknown = lift up but no grab was witnessed.
    if (t.carry === 'carrying') {
      carryEl.textContent =
        t.carry_cube != null ? `cube ${t.carry_cube}` : 'held';
      carryEl.className = 'tel-value charging';
    } else if (t.carry === 'not_carrying') {
      carryEl.textContent = 'none';
      carryEl.className = 'tel-value';
    } else if (t.carry === 'unknown') {
      carryEl.textContent = 'unknown';
      carryEl.className = 'tel-value warn';
    } else {
      carryEl.textContent = '--';
      carryEl.className = 'tel-value';
    }

    wheelLEl.textContent = `${(t.left_wheel_speed || 0).toFixed(0)} mm/s`;
    wheelREl.textContent = `${(t.right_wheel_speed || 0).toFixed(0)} mm/s`;

    const cliff = t.cliff_data;
    if (cliff != null) {
      cliffEl.textContent = cliff;
      cliffEl.className = cliff > 200 ? 'tel-value warn' : 'tel-value';
    }
  }

  return { update };
}
