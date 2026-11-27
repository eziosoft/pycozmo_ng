"""Bright/dark probe verification for cube-marker candidates.

Port of the Cozmo engine's marker validity test
(``VisionMarker::ComputeBrightDarkValues``): every printed marker is a black
frame around a white field, so a real marker always shows a *bright* interior
ring and a *dark* border ring at the same relative positions. Sampling those
two rings and requiring the interior to be measurably brighter rejects the
quads that reach the template matcher by accident — a photo frame, a floor
tile, a dark rectangle — without any of them having to score below the
matcher's noise floor.

Probe geometry is Anki's, unchanged: the twelve dark probes sit on the border
ring at 1.25 % inset (they land on the black frame), the twelve bright probes
on the 0.15 / 0.50 / 0.85 grid (they land on the white field). Coordinates are
fractions of the marker's full extent — the same extent ``_extract_patch``
warps to 32x32 — so they transfer directly.

The engine compares the probe values as a ratio (the marker's own binarisation
threshold is the mid-point of the two). We keep the ratio and add an absolute
floor: a marker seen in near-darkness keeps its ratio but carries no usable
information, and a ratio computed from two values around 15 is noise.
"""

from dataclasses import dataclass

import numpy as np

#: Grid lines used by both probe sets (Anki Q15 counts divided by 32768).
GRID_LINES = (0.15, 0.50, 0.85)

#: Inset of the dark border probes: the black frame's inner half.
BORDER_INSET = 0.0125
_BORDER_FAR = 1.0 - BORDER_INSET

#: The twelve dark probes: three on each border edge, at 1.25 % inset
#: (``ThresholdDarkProbe_X/Y`` in the engine tables).
DARK_PROBES = (
    *((column, BORDER_INSET) for column in GRID_LINES),
    *((BORDER_INSET, row) for row in GRID_LINES),
    *((_BORDER_FAR, row) for row in GRID_LINES),
    *((column, _BORDER_FAR) for column in GRID_LINES),
)

#: The twelve bright probes (``threshold_bright_x/y`` in Q15, /32768): the
#: interior 0.15/0.50/0.85 ring, which lands on the white field inside the
#: black frame. (An earlier version used the 0.0125 border inset here, which
#: put every "bright" probe on the dark frame and made the test always fail.)
BRIGHT_PROBES = (
    (GRID_LINES[0], GRID_LINES[0]),
    (GRID_LINES[1], GRID_LINES[0]),
    (GRID_LINES[2], GRID_LINES[0]),
    (GRID_LINES[0], GRID_LINES[0]),
    (GRID_LINES[2], GRID_LINES[0]),
    (GRID_LINES[0], GRID_LINES[1]),
    (GRID_LINES[2], GRID_LINES[1]),
    (GRID_LINES[0], GRID_LINES[2]),
    (GRID_LINES[2], GRID_LINES[2]),
    (GRID_LINES[0], GRID_LINES[2]),
    (GRID_LINES[1], GRID_LINES[2]),
    (GRID_LINES[2], GRID_LINES[2]),
)


@dataclass(frozen=True)
class ProbeResult:
    """Bright/dark measurement of one candidate patch.

    :param dark: Worst (brightest) dark-probe sample — the frame at its
        lightest.
    :param bright: Worst (darkest) bright-probe sample — the field at its
        darkest. Both are worst-case by design: the test must hold everywhere,
        not on average.
    """

    dark: float
    bright: float
    ok: bool

    @property
    def ratio(self) -> float:
        """Bright/dark ratio (inf when the dark side reads as zero)."""
        if self.dark <= 1e-6:
            return float("inf")
        return self.bright / self.dark

    @property
    def threshold(self) -> float:
        """Mid-point of the two rings — the marker's own binarisation level."""
        return 0.5 * (self.bright + self.dark)


class MarkerVerifier:
    """Accepts a candidate patch only when it shows a bright field inside a
    dark border, at every one of Anki's probe positions.

    :param contrast: Minimum bright/dark ratio per probe pair (the engine's
        own gate is 1.01; printed markers measure ~2.6, so the default leaves
        room for motion blur and dim light without admitting flat patches).
    :param min_span: Minimum bright-dark difference in grey levels. Guards
        against ratios computed in the sensor's noise floor.
    :param tap_radius: Half-size of the box averaged around each probe centre.
        The engine's five taps are sub-pixel at 32x32; a small box is the
        equivalent that also suppresses single-pixel noise.
    """

    def __init__(self, contrast: float = 1.3, min_span: float = 20.0, tap_radius: int = 1):
        self.contrast = float(contrast)
        self.min_span = float(min_span)
        self.tap_radius = int(tap_radius)
        self._index_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _indices(self, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Probe centres in pixel coordinates for a ``size`` x ``size`` patch.

        Both probe sets are keyed by the marker's own extent, which the patch
        covers edge to edge: fraction ``f`` maps to ``f * (size - 1)``.
        """
        cached = self._index_cache.get(size)
        if cached is not None:
            return cached
        scale = size - 1
        dark = np.asarray(DARK_PROBES, dtype=np.float64) * scale
        bright = np.asarray(BRIGHT_PROBES, dtype=np.float64) * scale
        coords = np.concatenate([dark, bright]).round().astype(np.int64)
        coords = np.clip(coords, 0, size - 1)
        result = (coords[: len(dark)], coords[len(dark) :], np.asarray(size, dtype=np.int64))
        self._index_cache[size] = result
        return result

    def _sample(self, patch: np.ndarray, coords: np.ndarray) -> np.ndarray:
        """Mean of a small box around each probe centre."""
        radius = self.tap_radius
        values = np.empty(len(coords), dtype=np.float64)
        height, width = patch.shape[:2]
        for i, (y, x) in enumerate(coords):
            y0, y1 = max(0, y - radius), min(height, y + radius + 1)
            x0, x1 = max(0, x - radius), min(width, x + radius + 1)
            values[i] = float(patch[y0:y1, x0:x1].mean())
        return values

    def verify(self, patch: np.ndarray) -> ProbeResult:
        """Measure a candidate patch against the bright/dark criterion.

        :param patch: The warped marker patch (square, raw intensities).
        """
        size = int(patch.shape[0])
        dark_coords, bright_coords, _ = self._indices(size)
        dark = float(np.max(self._sample(patch, dark_coords)))
        bright = float(np.min(self._sample(patch, bright_coords)))
        ok = bool(bright - dark >= self.min_span and bright >= self.contrast * dark)
        return ProbeResult(dark=dark, bright=bright, ok=ok)


__all__ = [
    "BORDER_INSET",
    "BRIGHT_PROBES",
    "DARK_PROBES",
    "GRID_LINES",
    "MarkerVerifier",
    "ProbeResult",
]
