"""Frame-differencing and suspect-region detection."""

from __future__ import annotations

import cv2
import numpy as np

from firer_profiler.config import (
    CONTOUR_PERIM_MAX,
    CONTOUR_PERIM_MIN,
    SUSPECT_PATCH_SIZE,
    SUSPECT_INPUT_SIZE,
)


def compute_frame_diff(frame_before: np.ndarray, frame_after: np.ndarray) -> np.ndarray:
    """Return a binary mask highlighting pixels that changed between two frames.

    Steps:
    1. Convert both frames to grayscale.
    2. Subtract and Otsu-threshold.
    3. Apply morphological opening to reduce noise.
    """
    gray_a = cv2.cvtColor(frame_before, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(frame_after, cv2.COLOR_BGR2GRAY)
    diff = cv2.subtract(gray_a, gray_b)
    _, thresh = cv2.threshold(
        diff, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    kernel = np.ones((2, 2), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    return opening


def find_suspect_regions(
    diff_mask: np.ndarray,
    source_frame: np.ndarray,
    perim_min: float = CONTOUR_PERIM_MIN,
    perim_max: float = CONTOUR_PERIM_MAX,
    patch_size: int = SUSPECT_PATCH_SIZE,
    input_size: tuple = SUSPECT_INPUT_SIZE,
) -> tuple[np.ndarray, list[tuple]]:
    """Extract suspect image patches and their locations from *diff_mask*.

    Parameters
    ----------
    diff_mask:
        Binary frame-difference mask (output of :func:`compute_frame_diff`).
    source_frame:
        The frame from which patches are cropped (typically the *after* frame).
    perim_min / perim_max:
        Arc-length range used to filter contours.
    patch_size:
        Half-size (in pixels) of the square patch centred on each candidate.
    input_size:
        ``(width, height)`` to which each patch is resized before inference.

    Returns
    -------
    patches : np.ndarray
        Float32 array of shape ``(N, H, W, 3)`` ready for model input.
    locations : list[tuple]
        ``[(cx, cy, radius), ...]`` for each accepted candidate.
    """
    contours, _ = cv2.findContours(
        diff_mask.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    patches: list[np.ndarray] = []
    locations: list[tuple] = []

    h, w = source_frame.shape[:2]

    for cnt in contours:
        perim = cv2.arcLength(cnt, True)
        if not (perim_min <= perim <= perim_max):
            continue

        (cx, cy), rad = cv2.minEnclosingCircle(cnt)
        cx_i, cy_i = int(cx), int(cy)

        # Boundary-safe crop
        y1 = max(cy_i - patch_size, 0)
        y2 = min(cy_i + patch_size, h)
        x1 = max(cx_i - patch_size, 0)
        x2 = min(cx_i + patch_size, w)
        patch = source_frame[y1:y2, x1:x2]

        if patch.size == 0:
            continue

        patch = cv2.resize(patch, input_size)
        patches.append(patch.astype("float32"))
        locations.append((cx, cy, int(rad)))

    if patches:
        return np.stack(patches, axis=0), locations
    return np.empty((0, input_size[1], input_size[0], 3), dtype="float32"), []
