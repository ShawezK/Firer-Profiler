"""Background-removal utilities using edge-based masking."""

import cv2
import numpy as np

from firer_profiler.config import (
    BG_BLUR,
    BG_CANNY_HIGH,
    BG_CANNY_LOW,
    BG_DILATE_ITER,
    BG_ERODE_ITER,
)


def remove_background(
    image: np.ndarray,
    blur: int = BG_BLUR,
    canny_low: int = BG_CANNY_LOW,
    canny_high: int = BG_CANNY_HIGH,
    dilate_iter: int = BG_DILATE_ITER,
    erode_iter: int = BG_ERODE_ITER,
) -> np.ndarray:
    """Return *image* with its background masked to black.

    The algorithm:
    1. Detect edges with Canny.
    2. Fill the convex hulls of all contours to build a foreground mask.
    3. Smooth, dilate, and erode the mask.
    4. Blend the image with a black background using the mask.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, canny_low, canny_high)
    edges = cv2.dilate(edges, None)
    edges = cv2.erode(edges, None)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    mask = np.zeros(edges.shape, dtype=np.uint8)
    for c in contours:
        cv2.fillConvexPoly(mask, c, 255)

    mask = cv2.dilate(mask, None, iterations=dilate_iter)
    mask = cv2.erode(mask, None, iterations=erode_iter)
    mask = cv2.GaussianBlur(mask, (blur, blur), 0)

    mask_3ch = np.dstack([mask] * 3).astype("float32") / 255.0
    img_f = image.astype("float32") / 255.0
    masked = (mask_3ch * img_f).clip(0.0, 1.0)
    return (masked * 255).astype("uint8")
