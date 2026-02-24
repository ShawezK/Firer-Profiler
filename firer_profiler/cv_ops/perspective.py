"""Perspective-correction utilities."""

from __future__ import annotations

import cv2
import numpy as np

from firer_profiler.config import DEFAULT_PERSPECTIVE_MATRIX


# Module-level state used by the interactive callback
_pts: list = [(0, 0)] * 4
_point_index: int = 0
_img: np.ndarray | None = None


def get_transform_matrix(image: np.ndarray) -> np.ndarray:
    """Interactively select four corner points and return the perspective matrix.

    The operator double-clicks four corners in order:
    *top-left → top-right → bottom-left → bottom-right*.
    """
    global _pts, _point_index, _img

    rows, cols, _ = image.shape
    aspect = (rows + 100, cols)
    _pts = [(0, 0)] * 4
    _point_index = 0
    _img = image.copy()

    pts2 = np.float32(
        [
            [0, 0],
            [aspect[1], 0],
            [0, aspect[0]],
            [aspect[1], aspect[0]],
        ]
    )

    def _mouse_cb(event, x, y, flags, param):  # noqa: ANN001
        global _pts, _img, _point_index
        if event == cv2.EVENT_LBUTTONDBLCLK:
            cv2.circle(_img, (x, y), 0, (0, 0, 255), 5)
            _pts[_point_index] = (x, y)
            _point_index += 1

    cv2.namedWindow("Select 4 Pts for Perspective Correction", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Select 4 Pts for Perspective Correction", _mouse_cb)

    print(
        "Please double-click 4 corners in order: "
        "top-left, top-right, bottom-left, bottom-right.  "
        "Press ESC to abort."
    )

    while True:
        cv2.imshow("Select 4 Pts for Perspective Correction", _img)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyAllWindows()
            raise RuntimeError("Perspective selection aborted by user.")
        if _point_index == 4:
            break

    pts1 = np.float32([[p[0], p[1]] for p in _pts])
    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    cv2.destroyAllWindows()
    return matrix


def apply_perspective(
    image: np.ndarray,
    matrix: np.ndarray | None = None,
    extra_height: int = 100,
) -> np.ndarray:
    """Warp *image* using *matrix*.

    Parameters
    ----------
    image:
        Input BGR frame (already cropped to the ROI).
    matrix:
        3 × 3 perspective transform.  Defaults to
        :data:`DEFAULT_PERSPECTIVE_MATRIX`.
    extra_height:
        Pixels added to the output height to reveal the foot of the target.
    """
    if matrix is None:
        matrix = DEFAULT_PERSPECTIVE_MATRIX
    h, w = image.shape[:2]
    return cv2.warpPerspective(image, matrix, (w, h + extra_height))
