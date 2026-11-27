## Cube-Detection False-Positive Suppression (COZMO-55 / marker verification)

### What changed

The detector (`CozmoCubeDetector`) gained two independent suppression
mechanisms ported from `libcozmoEngine.so`:

1. **Template-alignment ladder** (`template_alignments`, default `(0.04, 0.10, 0.18)`).
   A printed cube marker produces two different contours (the full frame and
   the inner white field) depending on lighting/blur; scoring only a single
   crop made the matcher miss half of them. The ladder scores each crop and
   keeps the best row across all of them.

2. **Bright/dark probe verification** (`MarkerVerifier`, in
   `vision/cube_detector/marker_verification.py`). The engine's
   `VisionMarker::ComputeBrightDarkValues` samples a 12-point dark ring on
   the border at 1.25 % inset and a 12-point bright ring on the 0.15/0.50/0.85
   grid; a real printed face always has `bright >= 1.01 * dark`. Our
   default (`contrast=1.3`, `min_span=20`) rejects the flat tiles, photo
   frames, and atlas scraps that reach the matcher by accident.

3. **Margin / ambiguity gate** (`margin=0.05`). A patch whose best score is
   within 0.05 of the best score of a *different cube* is ambiguous: the
   runner-up is another cube face (same print family), so the difference
   measures real discrimination, not template-match noise. Without this gate,
   ambiguous quads become phantom cubes in the world map.

4. **Synthetic harness** (`tests/cube_scene_fixtures.py` +
   `tests/test_synthetic_measure.py`). The harness renders frames from the web
   viewer's real `cube{1,2,3}.jpg` atlases; the measurement compares three
   configurations (`legacy` single-crop / `new+margin` / `new+probe+margin`)
   on 3 true-cube scenes (known pose, blur, noise) and 20 distractor frames
   (wall, tiles, frames, atlas scraps, noise). It proves the gates suppress
   false positives: `new+margin` produces 4 false-positive detections on the
   distractor set, `new+probe+margin` produces 0.

### Key constants (from reverse-engineering)

- Probe inset (`DARK_PROBES`): 0.0125 on the border ring
- Bright grid (`BRIGHT_PROBES`): 0.15 / 0.50 / 0.85
- `contrast`: default 1.3 (engine: 1.01; real templates measure ~2.6)
- `min_span`: default 20 grey levels (prevents ratio noise near black)
- `CUBE_MATCH_MARGIN`: 0.05 (lead required over the best other cube)
- `PATCH_SIZE`: 32
- `TEMPLATE_SOURCE_SIZE`: 64 (load-time normalisation, twice the patch)

### Files added / changed

New files:
- `pycozmo_ng/vision/cube_detector/marker_verification.py`
- `pycozmo_ng/vision/cube_detector/marker_match.py`
- `pycozmo_ng/tests/cube_scene_fixtures.py`
- `pycozmo_ng/tests/test_synthetic_measure.py`

Modified:
- `pycozmo_ng/vision/cube_detector/cube_detector.py` (alignment ladder,
  `_aligned_variants`, `_build_match_matrix`, `_score_patch`, `verifier`
  and `margin` arguments)
- `pycozmo_ng/vision/cube_detector/detection_pipeline.py`
  (`load_marker_templates` loads full-extent sources)
- `pycozmo_ng/vision/charger_detector/charger_template.py`
  (`load_charger_template` loads 64x64 source)
- `pycozmo_ng/vision/charger_detector/charger_detector.py` (passes
  `markers_per_object=1`)
- `pycozmo_ng/vision/charger_detector/__init__.py` (drops obsolete
  `TEMPLATE_CROP_FRACTION`)
- `pycozmo_ng/tests/test_cube_detector.py` (updated fixtures to match new
  64x64 templates)
- `pycozmo_ng/tests/test_charger_detector.py` (updated shape assertions)

### Not implemented (optional from the priority list)

- Hollow-centre component filter (`InvalidateFilledCenterComponents`)
- Solid/sparse component filter (`InvalidateSolidOrSparseComponents`)
- Two-polarity passes (`Parameters+0x7c` mode 0/1/2)
- Per-ID nearest-neighbour library (`GetNearestNeighborLibrary`)

These are documented but left for a separate change; the four gates above
(addressed the main false-positive source) are the required work.
