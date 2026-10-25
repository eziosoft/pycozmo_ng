// Side panels — the right-column controls that just forward one action:
// TTS (say text), Test Mode (loop cube approaches) and the A* toggle.

export function createSidePanels(actions) {
  // Test mode
  const testModeToggle = document.getElementById('test-mode-toggle');
  const testModeStatus = document.getElementById('test-mode-status');
  testModeToggle.addEventListener('change', () => {
    const enabled = testModeToggle.checked;
    testModeStatus.textContent = enabled ? 'ON' : 'OFF';
    testModeStatus.style.color = enabled ? '#4ade80' : '#888';
    actions.setTestMode(enabled);
  });

  // A* toggle
  const astarToggle = document.getElementById('astar-toggle');
  const astarStatus = document.getElementById('astar-status');
  astarToggle.addEventListener('change', () => {
    const enabled = astarToggle.checked;
    astarStatus.textContent = enabled ? 'ON' : 'OFF';
    astarStatus.style.color = enabled ? '#4ade80' : '#888';
    actions.setAstar(enabled);
  });

  // TTS
  const ttsText = document.getElementById('tts-text');
  const ttsSayBtn = document.getElementById('tts-say-btn');
  ttsSayBtn.addEventListener('click', () => {
    const text = ttsText.value.trim();
    if (text) { actions.say(text); ttsText.value = ''; }
  });
  ttsText.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { ttsSayBtn.click(); }
  });
}
