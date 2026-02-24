"""Computer-vision operations sub-package."""

from .roi import select_roi
from .perspective import get_transform_matrix, apply_perspective
from .background import remove_background
from .detection import compute_frame_diff, find_suspect_regions

__all__ = [
    "select_roi",
    "get_transform_matrix",
    "apply_perspective",
    "remove_background",
    "compute_frame_diff",
    "find_suspect_regions",
]
