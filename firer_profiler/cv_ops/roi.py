"""ROI (Region-of-Interest) selection utilities."""

import cv2
import numpy as np

from firer_profiler.config import DEFAULT_ROI


def select_roi(frame: np.ndarray, manual: bool = False):
    """Return the ROI tuple ``(x, y, w, h)`` for *frame*.

    Parameters
    ----------
    frame:
        A BGR image from which the ROI is selected.
    manual:
        If *True*, display an interactive window so the operator can drag a
        rectangle.  If *False*, the pre-calibrated :data:`DEFAULT_ROI` is
        returned immediately.

    Returns
    -------
    tuple[int, int, int, int]
        ``(x, y, width, height)`` of the selected region.
    """
    if manual:
        cv2.namedWindow("Select ROI", cv2.WINDOW_NORMAL)
        roi = cv2.selectROI("Select ROI", frame, fromCenter=False)
        cv2.destroyAllWindows()
        return tuple(int(v) for v in roi)
    return DEFAULT_ROI


def crop_roi(frame: np.ndarray, roi) -> np.ndarray:
    """Return the sub-image defined by *roi* ``(x, y, w, h)``."""
    x, y, w, h = roi
    return frame[y : y + h, x : x + w]
