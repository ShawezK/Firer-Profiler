"""End-to-end firer-profiler pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from firer_profiler import cv_ops, inference
from firer_profiler.config import DEFAULT_FPS

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Runtime configuration for :class:`FirerProfilerPipeline`."""

    # Video source
    source: str | int = 0            # path to file or RTSP URL; 0 = webcam

    # CV operations
    manual_roi: bool = False
    roi: Optional[tuple] = None      # pre-set (x, y, w, h) or None → DEFAULT
    manual_perspective: bool = False
    perspective_matrix: Optional[np.ndarray] = None
    remove_bg: bool = False

    # Inference
    model_type: str = "resnet50"
    model_path: Optional[str] = None
    threshold: float = 0.80

    # Output
    show_display: bool = True
    save_stream: bool = False
    out_path: Optional[str] = None

    # Misc
    target_fps: int = DEFAULT_FPS
    frame_buffer: list = field(default_factory=list)


class FirerProfilerPipeline:
    """Orchestrates video capture, CV operations, and NN inference.

    Usage example::

        cfg = PipelineConfig(source="video.mp4", model_type="resnet50")
        pipeline = FirerProfilerPipeline(cfg)
        pipeline.run()
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.cfg = config
        self._model = None
        self._roi: tuple | None = None
        self._perspective: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """Load (or build) the NN model chosen in the configuration."""
        logger.info(
            "Loading model: type=%s  path=%s",
            self.cfg.model_type,
            self.cfg.model_path,
        )
        self._model = inference.load_model(self.cfg.model_type, self.cfg.model_path)

    def run(self) -> None:
        """Execute the full capture → CV → inference pipeline."""
        if self._model is None:
            self.load_model()

        cap = cv2.VideoCapture(self.cfg.source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.cfg.source}")

        cap.set(cv2.CAP_PROP_FPS, self.cfg.target_fps)
        logger.info("Video source opened.  FPS = %s", cap.get(cv2.CAP_PROP_FPS))

        ret, first_frame = cap.read()
        if not ret:
            raise RuntimeError("Failed to read the first frame.")

        # --- ROI ---
        self._roi = cv_ops.select_roi(first_frame, manual=self.cfg.manual_roi)
        if self.cfg.roi is not None:
            self._roi = self.cfg.roi

        cropped = cv_ops.roi.crop_roi(first_frame, self._roi)

        # --- Perspective ---
        if self.cfg.manual_perspective:
            self._perspective = cv_ops.get_transform_matrix(cropped)
        else:
            self._perspective = self.cfg.perspective_matrix  # may be None → default

        self.cfg.frame_buffer.clear()
        logger.info("Starting capture loop …")

        while True:
            ret, frame = cap.read()
            if not ret:
                logger.info("Stream ended.")
                break

            cropped_frame = cv_ops.roi.crop_roi(frame, self._roi)
            warped = cv_ops.apply_perspective(cropped_frame, self._perspective)

            display_frame = (
                cv_ops.remove_background(warped) if self.cfg.remove_bg else warped
            )

            self.cfg.frame_buffer.append(warped)

            if self.cfg.show_display:
                cv2.namedWindow("Firer Profiler – Live", cv2.WINDOW_NORMAL)
                cv2.imshow("Firer Profiler – Live", display_frame)
                if cv2.waitKey(10) & 0xFF == 27:
                    logger.info("ESC pressed – stopping capture.")
                    break

        cap.release()
        cv2.destroyAllWindows()

        self._analyse()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _analyse(self) -> tuple[np.ndarray | None, int]:
        """Run frame-diff + inference on the collected frame buffer."""
        buf = self.cfg.frame_buffer
        if len(buf) < 2:
            logger.warning("Not enough frames collected for analysis.")
            return None, 0

        frame_before = buf[0]
        frame_after = buf[-2]

        diff_mask = cv_ops.compute_frame_diff(frame_before, frame_after)

        patches, locations = cv_ops.find_suspect_regions(diff_mask, frame_after)

        if len(patches) == 0:
            logger.info("No suspect regions detected.")
            return frame_after.copy(), 0

        annotated, count = inference.classify_suspects(
            self._model,
            patches,
            locations,
            frame_after,
            threshold=self.cfg.threshold,
        )

        logger.info("Bullet hits detected: %d", count)

        if self.cfg.show_display:
            cv2.namedWindow("Result", cv2.WINDOW_NORMAL)
            cv2.imshow("Result", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        if self.cfg.save_stream and self.cfg.out_path:
            np.save(self.cfg.out_path, np.array(buf))
            logger.info("Stream saved to: %s", self.cfg.out_path)

        return annotated, count
