"""Default configuration constants for Firer-Profiler."""

# ---------------------------------------------------------------------------
# Video capture
# ---------------------------------------------------------------------------
DEFAULT_FPS = 5

# ---------------------------------------------------------------------------
# Region-of-interest (pre-calibrated, used when ROI selection is skipped)
# ---------------------------------------------------------------------------
DEFAULT_ROI = (243, 63, 166, 427)  # (x, y, width, height)

# ---------------------------------------------------------------------------
# Perspective-correction matrix (pre-calibrated)
# ---------------------------------------------------------------------------
import numpy as np  # noqa: E402

DEFAULT_PERSPECTIVE_MATRIX = np.array(
    [
        [1.53120954e00, 1.33314263e-01, -6.66418958e01],
        [-8.00778334e-02, 1.74569677e00, -7.03083377e00],
        [2.39691647e-06, 8.25811659e-04, 1.00000000e00],
    ],
    dtype=float,
)

# ---------------------------------------------------------------------------
# Background removal
# ---------------------------------------------------------------------------
BG_BLUR = 21
BG_CANNY_LOW = 10
BG_CANNY_HIGH = 150
BG_DILATE_ITER = 10
BG_ERODE_ITER = 10

# ---------------------------------------------------------------------------
# Contour-based suspect detection
# ---------------------------------------------------------------------------
SUSPECT_PATCH_SIZE = 10          # half-size of the patch cropped around each center
SUSPECT_INPUT_SIZE = (32, 32)    # resize target for the NN input
CONTOUR_PERIM_MIN = 15           # minimum arc-length to consider a contour
CONTOUR_PERIM_MAX = 30           # maximum arc-length to consider a contour

# ---------------------------------------------------------------------------
# Classification threshold
# ---------------------------------------------------------------------------
CLASSIFICATION_THRESHOLD = 0.80  # confidence above which a detection is a hit

# ---------------------------------------------------------------------------
# Supported NN model keys  (kept in sync with inference/models.py)
# ---------------------------------------------------------------------------
SUPPORTED_MODEL_KEYS = ["resnet50", "mobilenet", "efficientnet", "custom"]
