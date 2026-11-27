"""Charger marker template loading (COZMO-65).

The charger marker is a printed battery drawing in a black rounded rectangle
(23 x 15 mm). Its photo lives in ``marker/charger.png`` and is normalised with
the same protocol as the cube face templates — the marker's full printed
extent, resized — so the two families' match scores stay comparable. That
comparability is what lets each detector reject the other's marker (see
``reject_markers``); the alignment crops are applied by
``CozmoCubeDetector.template_alignments``, identically for both families.
"""

import os

import cv2
import numpy as np

from pycozmo_ng.vision.cube_detector.cube_detector import TEMPLATE_SOURCE_SIZE


def load_charger_template(path: str | None = None) -> np.ndarray:
    """Load the charger marker photo as a matching template.

    The marker's full printed extent is resized to
    ``TEMPLATE_SOURCE_SIZE`` square (the source photo is 92x70, so the
    resize is anisotropic — the patch grid it is compared against is square
    too, by the same warp).

    Args:
        path: Template image path. Defaults to ``marker/charger.png``.

    Returns:
        ``TEMPLATE_SOURCE_SIZE`` square uint8 grayscale template.

    Raises:
        FileNotFoundError: The template image is missing or unreadable.
    """
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "marker", "charger.png")

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Charger marker template not found: {path}")

    return cv2.resize(img, (TEMPLATE_SOURCE_SIZE, TEMPLATE_SOURCE_SIZE), interpolation=cv2.INTER_AREA)


__all__ = ["load_charger_template"]
