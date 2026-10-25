// Camera settings panel — all #cam-* controls, their local echo-loop
// guard and their event listeners. The server broadcasts its settings
// once per connection; `resetApplyLock` re-arms that first-broadcast
// apply (called when the socket reopens) and `apply` consumes it.

export function createCameraSettingsPanel(actions) {
  const camAutoExp = document.getElementById('cam-auto-exposure');
  const camHeadLight = document.getElementById('cam-head-light');
  const camGain = document.getElementById('cam-gain');
  const camGainVal = document.getElementById('cam-gain-val');
  const camGainRow = document.getElementById('cam-gain-row');
  const camExposure = document.getElementById('cam-exposure');
  const camExposureVal = document.getElementById('cam-exposure-val');
  const camExposureRow = document.getElementById('cam-exposure-row');
  const camGrayBtn = document.getElementById('cam-gray-btn');
  const camColorBtn = document.getElementById('cam-color-btn');
  const camResolution = document.getElementById('cam-resolution');
  const camJpegQuality = document.getElementById('cam-jpeg-quality');
  const camJpegQualityVal = document.getElementById('cam-jpeg-quality-val');

  let camSettingsApplyLock = false;  // prevent echo loops
  let camSettingsInit = false;       // only apply from first broadcast

  function sendCameraSettings() {
    const settings = {
      type: 'camera_settings',
      auto_exposure_enabled: camAutoExp.checked,
      gain: parseFloat(camGain.value),
      exposure_ms: parseInt(camExposure.value, 10),
      color: camColorBtn.classList.contains('active'),
      resolution: camResolution.value,
      jpeg_quality: parseInt(camJpegQuality.value, 10),
      head_light: camHeadLight.checked,
    };
    actions.setCameraSettings(settings);
  }

  function applyCameraSettings(s) {
    if (!s) return;
    if (camSettingsInit) return;  // only apply on first broadcast
    camSettingsInit = true;
    camSettingsApplyLock = true;
    camAutoExp.checked = !!s.auto_exposure_enabled;
    camHeadLight.checked = s.head_light !== false;
    camGain.value = s.gain ?? 0;
    camGainVal.textContent = parseFloat(camGain.value).toFixed(1);
    camExposure.value = s.exposure_ms ?? 100;
    camExposureVal.textContent = camExposure.value;
    if (s.color) {
      camColorBtn.classList.add('active');
      camGrayBtn.classList.remove('active');
    } else {
      camGrayBtn.classList.add('active');
      camColorBtn.classList.remove('active');
    }
    if (s.resolution && camResolution.querySelector(`option[value="${s.resolution}"]`)) {
      camResolution.value = s.resolution;
    }
    camJpegQuality.value = s.jpeg_quality ?? 70;
    camJpegQualityVal.textContent = camJpegQuality.value;
    updateCamAutoState();
    camSettingsApplyLock = false;
  }

  function updateCamAutoState() {
    const auto = camAutoExp.checked;
    camGain.disabled = auto;
    camExposure.disabled = auto;
    camGainRow.style.opacity = auto ? '0.5' : '1';
    camExposureRow.style.opacity = auto ? '0.5' : '1';
  }

  function resetApplyLock() {
    camSettingsInit = false;
  }

  camAutoExp.addEventListener('change', () => { updateCamAutoState(); sendCameraSettings(); });
  camHeadLight.addEventListener('change', sendCameraSettings);
  camGain.addEventListener('input', () => { camGainVal.textContent = parseFloat(camGain.value).toFixed(1); });
  camGain.addEventListener('change', sendCameraSettings);
  camExposure.addEventListener('input', () => { camExposureVal.textContent = camExposure.value; });
  camExposure.addEventListener('change', sendCameraSettings);
  camGrayBtn.addEventListener('click', () => {
    camGrayBtn.classList.add('active');
    camColorBtn.classList.remove('active');
    sendCameraSettings();
  });
  camColorBtn.addEventListener('click', () => {
    camColorBtn.classList.add('active');
    camGrayBtn.classList.remove('active');
    sendCameraSettings();
  });
  camResolution.addEventListener('change', sendCameraSettings);
  camJpegQuality.addEventListener('input', () => { camJpegQualityVal.textContent = camJpegQuality.value; });
  camJpegQuality.addEventListener('change', sendCameraSettings);

  return { apply: applyCameraSettings, resetApplyLock };
}
