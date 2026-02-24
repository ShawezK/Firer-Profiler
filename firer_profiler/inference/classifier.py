"""Bullet-hole classification using the loaded NN model."""

from __future__ import annotations

import cv2
import numpy as np

from firer_profiler.config import CLASSIFICATION_THRESHOLD


def preprocess_patches(
    patches: np.ndarray,
    preprocessor=None,
    input_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Resize and preprocess *patches* for model inference.

    Parameters
    ----------
    patches:
        Float32 array of shape ``(N, H, W, 3)``.
    preprocessor:
        Keras ``preprocess_input`` function for the chosen backbone.
        Defaults to simple ``[0, 255] → [0, 1]`` normalisation when *None*.
    input_size:
        ``(width, height)`` target; when *None* the patches are used as-is.
    """
    if input_size is not None:
        resized = np.stack(
            [cv2.resize(p, input_size) for p in patches], axis=0
        ).astype("float32")
    else:
        resized = patches.astype("float32")

    if preprocessor is not None:
        return preprocessor(resized)
    return resized / 255.0


def classify_suspects(
    model,
    patches: np.ndarray,
    locations: list[tuple],
    frame: np.ndarray,
    threshold: float = CLASSIFICATION_THRESHOLD,
) -> tuple[np.ndarray, int]:
    """Run inference and annotate confirmed hits on *frame*.

    Parameters
    ----------
    model:
        Loaded Keras model (output of :func:`~firer_profiler.inference.models.load_model`).
    patches:
        Raw float32 patches produced by
        :func:`~firer_profiler.cv_ops.detection.find_suspect_regions`.
    locations:
        ``[(cx, cy, radius), …]`` list aligned with *patches*.
    frame:
        The reference frame on which hit markers are drawn (modified in-place).
    threshold:
        Confidence score above which a candidate is accepted as a bullet hit.

    Returns
    -------
    annotated_frame : np.ndarray
        Copy of *frame* with circles and counts drawn on confirmed hits.
    bullet_count : int
        Number of confirmed hits.
    """
    if len(patches) == 0:
        return frame.copy(), 0

    # Retrieve backbone-specific pre-processing if available
    preprocessor = getattr(model, "_bhc_preprocessor", None)
    input_size = getattr(model, "_bhc_input_size", None)

    processed = preprocess_patches(patches, preprocessor=preprocessor, input_size=input_size)
    scores = model.predict(processed, verbose=0)

    annotated = frame.copy()
    bullet_count = 0

    for idx, score in enumerate(scores):
        conf = float(score[0]) if score.ndim > 0 else float(score)
        if conf >= threshold:
            bullet_count += 1
            cx, cy, radius = locations[idx]
            center = (int(cx), int(cy))
            cv2.circle(annotated, center, max(radius, 5), (0, 0, 255), 2)
            cv2.putText(
                annotated,
                str(bullet_count),
                (center[0] - 10, center[1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
            )

    return annotated, bullet_count
