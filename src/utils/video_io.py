"""Video reading/writing utilities and fast HSV histogram scene-cut detection."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Tuple

import cv2
import numpy as np


def compute_global_hsv_hist(frame_bgr: np.ndarray, resize_wh: Tuple[int, int] = (160, 90)) -> np.ndarray:
    """Compute normalized 2D H-S histogram for instant broadcast cut detection."""
    small = cv2.resize(frame_bgr, resize_wh, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    return hist


def compare_hsv_corr(hist_a: np.ndarray | None, hist_b: np.ndarray | None) -> float:
    """Return Pearson correlation in [-1, 1] between two HSV histograms."""
    if hist_a is None or hist_b is None:
        return 1.0
    return float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))


class VideoReader:
    """Clean OpenCV video reader preserving exact FPS, frame count, and (W, H)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Video not found: {self.path}")
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video: {self.path}")
        fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.fps = fps if (np.isfinite(fps) and fps > 1.0) else 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def size_wh(self) -> Tuple[int, int]:
        return (self.width, self.height)

    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        idx = 0
        while True:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                break
            yield idx, frame
            idx += 1

    def read_frame_at(self, frame_idx: int) -> np.ndarray | None:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def create_video_writer(
    output_path: str | Path,
    fps: float,
    size_wh: Tuple[int, int],
) -> cv2.VideoWriter:
    """Create MP4 VideoWriter with codec fallback."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    for fourcc_name in ("mp4v", "avc1", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        writer = cv2.VideoWriter(str(out), fourcc, float(fps), (int(size_wh[0]), int(size_wh[1])))
        if writer.isOpened():
            return writer
    raise RuntimeError(f"Could not open VideoWriter for {out}")
