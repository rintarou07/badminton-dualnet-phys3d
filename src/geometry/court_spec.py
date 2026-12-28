"""BWF standard court specification, 11 keypoints, Court-ROI cropping, and H3D-Adaptive Half-Court Masks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

from src.utils.heatmap_ops import heatmap_to_image_uv

# Official BWF dimensions (meters)
COURT_WIDTH_M: float = 6.10
COURT_LENGTH_M: float = 13.40
NET_Y_M: float = 6.70
CENTER_X_M: float = 3.05
SINGLES_INSET_M: float = 0.46
SHORT_SERVICE_NEAR_Y_M: float = 4.72
SHORT_SERVICE_FAR_Y_M: float = 8.68
DOUBLES_LONG_SERVICE_INSET_M: float = 0.76
NET_POST_HEIGHT_M: float = 1.550
NET_CENTER_HEIGHT_M: float = 1.524
NET_BOTTOM_HEIGHT_M: float = 0.790

KEYPOINT_NAMES: List[str] = [
    "near_left_corner",     # 0
    "near_right_corner",    # 1
    "near_service_left",    # 2
    "near_service_right",   # 3
    "far_service_left",     # 4
    "far_service_right",    # 5
    "far_left_corner",      # 6
    "far_right_corner",     # 7
    "net_top_left",         # 8
    "net_top_center",       # 9
    "net_top_right",        # 10
]

COURT_KEYPOINTS_3D: np.ndarray = np.array(
    [
        [0.00, 0.00, 0.000],   # 0
        [6.10, 0.00, 0.000],   # 1
        [0.00, 4.72, 0.000],   # 2
        [6.10, 4.72, 0.000],   # 3
        [0.00, 8.68, 0.000],   # 4
        [6.10, 8.68, 0.000],   # 5
        [0.00, 13.40, 0.000],  # 6
        [6.10, 13.40, 0.000],  # 7
        [0.00, 6.70, 1.550],   # 8
        [3.05, 6.70, 1.524],   # 9
        [6.10, 6.70, 1.550],   # 10
    ],
    dtype=np.float32,
)
COURT_KPT_3D: np.ndarray = COURT_KEYPOINTS_3D

GROUND_KEYPOINTS_XY: np.ndarray = COURT_KEYPOINTS_3D[:8, :2].copy()
OUTER_CORNERS_XY: np.ndarray = np.array(
    [[0.00, 0.00], [6.10, 0.00], [6.10, 13.40], [0.00, 13.40]],
    dtype=np.float32,
)

NET_BASES_XY: np.ndarray = np.array(
    [[0.00, 6.70], [3.05, 6.70], [6.10, 6.70]],
    dtype=np.float32,
)
NET_TOP_HEIGHTS_M: np.ndarray = np.array([1.550, 1.524, 1.550], dtype=np.float32)

COURT_FLIP_PERM: List[int] = [1, 0, 3, 2, 5, 4, 7, 6, 10, 9, 8]
COURT_FLIP_PAIRS: List[Tuple[int, int]] = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 10)]

COURT_FLOOR_LINES_2D: List[Tuple[Tuple[float, float], Tuple[float, float]]] = [
    ((0.00, 0.00), (6.10, 0.00)),
    ((0.00, 13.40), (6.10, 13.40)),
    ((0.00, 0.00), (0.00, 13.40)),
    ((6.10, 0.00), (6.10, 13.40)),
    ((0.46, 0.00), (0.46, 13.40)),
    ((5.64, 0.00), (5.64, 13.40)),
    ((0.00, 4.72), (6.10, 4.72)),
    ((0.00, 8.68), (6.10, 8.68)),
    ((0.00, 0.76), (6.10, 0.76)),
    ((0.00, 12.64), (6.10, 12.64)),
    ((3.05, 0.00), (3.05, 4.72)),
    ((3.05, 8.68), (3.05, 13.40)),
    ((0.00, 6.70), (6.10, 6.70)),
]


def project_points_homography(
    H: np.ndarray,
    pts_xy: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply 3x3 Homography H to (N, 2) points with projective horizon guard w > 1e-4."""
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    hom = np.hstack([pts, ones])
    proj = hom @ np.asarray(H, dtype=np.float64).T
    w = proj[:, 2]
    valid = w > 1e-4
    safe_w = np.where(valid, w, 1.0)[:, None]
    out = (proj[:, :2] / safe_w).astype(np.float32)
    return out, valid


@dataclass
class CourtROI:
    """Landscape Court-ROI bounding box in full-frame image pixels."""

    x1: float
    y1: float
    x2: float
    y2: float
    dst_w: int = 384
    dst_h: int = 288

    @property
    def box_width(self) -> float:
        return max(self.x2 - self.x1, 1.0)

    @property
    def box_height(self) -> float:
        return max(self.y2 - self.y1, 1.0)

    def full_to_roi_uv(self, uv_full: np.ndarray) -> np.ndarray:
        pts = np.asarray(uv_full, dtype=np.float32)
        sx = float(self.dst_w) / self.box_width
        sy = float(self.dst_h) / self.box_height
        out = np.empty_like(pts, dtype=np.float32)
        out[..., 0] = (pts[..., 0] - float(self.x1)) * sx
        out[..., 1] = (pts[..., 1] - float(self.y1)) * sy
        return out

    def roi_to_full_uv(self, uv_roi: np.ndarray) -> np.ndarray:
        pts = np.asarray(uv_roi, dtype=np.float32)
        sx = self.box_width / float(self.dst_w)
        sy = self.box_height / float(self.dst_h)
        out = np.empty_like(pts, dtype=np.float32)
        out[..., 0] = pts[..., 0] * sx + float(self.x1)
        out[..., 1] = pts[..., 1] * sy + float(self.y1)
        return out


def compute_court_roi(
    ground_pts_uv: np.ndarray | None = None,
    H_court_to_img: np.ndarray | None = None,
    margin_left: float = 0.15,
    margin_right: float = 0.15,
    margin_bottom: float = 0.15,
    margin_top: float = 0.30,
    dst_wh: Tuple[int, int] = (384, 288),
    jitter_rng: np.random.Generator | None = None,
    jitter_frac: float = 0.0,
) -> CourtROI:
    """Compute landscape Court-ROI (W=384, H=288) with +15% L/R/bottom and +30% top margins."""
    if H_court_to_img is not None:
        corners_uv, _ = project_points_homography(H_court_to_img, GROUND_KEYPOINTS_XY)
    elif ground_pts_uv is not None:
        corners_uv = np.asarray(ground_pts_uv, dtype=np.float32)
    else:
        raise ValueError("Either ground_pts_uv or H_court_to_img must be provided.")

    valid_mask = np.isfinite(corners_uv).all(axis=1)
    pts = corners_uv[valid_mask]
    u_min, v_min = float(pts[:, 0].min()), float(pts[:, 1].min())
    u_max, v_max = float(pts[:, 0].max()), float(pts[:, 1].max())

    bw = max(u_max - u_min, 16.0)
    bh = max(v_max - v_min, 16.0)

    ml, mr, mb, mt = margin_left, margin_right, margin_bottom, margin_top
    if jitter_rng is not None and jitter_frac > 0.0:
        j = jitter_rng.uniform(-jitter_frac, jitter_frac, size=4)
        ml = max(0.03, ml + float(j[0]))
        mr = max(0.03, mr + float(j[1]))
        mb = max(0.03, mb + float(j[2]))
        mt = max(0.10, mt + float(j[3]))

    return CourtROI(
        x1=u_min - ml * bw,
        y1=v_min - mt * bh,
        x2=u_max + mr * bw,
        y2=v_max + mb * bh,
        dst_w=int(dst_wh[0]),
        dst_h=int(dst_wh[1]),
    )


def compute_court_roi_box(
    floor_kpts_xy: np.ndarray,
    img_w: int = 1280,
    img_h: int = 720,
    dst_wh: Tuple[int, int] = (384, 288),
) -> CourtROI:
    """Convenience wrapper computing CourtROI from 8 floor keypoints."""
    _ = (img_w, img_h)
    return compute_court_roi(ground_pts_uv=floor_kpts_xy, dst_wh=dst_wh)


def crop_court_roi(
    img: np.ndarray,
    roi: CourtROI,
    pad_value: Tuple[int, int, int] = (24, 24, 24),
) -> np.ndarray:
    """Crop and resize Court-ROI to (W=384, H=288) using exact affine warp with border fill."""
    sx = float(roi.dst_w) / roi.box_width
    sy = float(roi.dst_h) / roi.box_height
    M = np.array([[sx, 0.0, -roi.x1 * sx], [0.0, sy, -roi.y1 * sy]], dtype=np.float32)
    return cv2.warpAffine(
        img,
        M,
        (roi.dst_w, roi.dst_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=pad_value,
    )


def build_half_court_masks(
    H_img_to_court: np.ndarray,
    roi: CourtROI,
    roi_w_or_hm_wh: Any = (96, 72),
    roi_h: Optional[int] = None,
    hm_w: Optional[int] = None,
    hm_h: Optional[int] = None,
    h3d: Any = None,
    foot_cfg: Optional[dict] = None,
    *,
    hm_wh: Optional[Tuple[int, int]] = None,
    near_foot_max_y_m: float = 9.50,
    far_foot_min_y_m: float = 6.40,
) -> np.ndarray:
    """Section 4.2: Build H3D-Adaptive Half-Court Masks of shape (4, H_hm, W_hm).

    Can be unpacked directly as `nf_mask, nh_mask, ff_mask, fh_mask = build_half_court_masks(...)`
    OR indexed as a `(4, 72, 96)` tensor!
    """
    if hm_wh is not None:
        w_hm, h_hm = int(hm_wh[0]), int(hm_wh[1])
    elif hm_w is not None and hm_h is not None:
        w_hm, h_hm = int(hm_w), int(hm_h)
    elif isinstance(roi_w_or_hm_wh, (tuple, list)):
        w_hm, h_hm = int(roi_w_or_hm_wh[0]), int(roi_w_or_hm_wh[1])
    else:
        w_hm, h_hm = 96, 72

    if foot_cfg:
        near_foot_max_y_m = float(foot_cfg.get("near_foot_max_y_m", near_foot_max_y_m))
        far_foot_min_y_m = float(foot_cfg.get("far_foot_min_y_m", far_foot_min_y_m))

    # H3D-Adaptive dynamic ceiling for Near_Foot (Z_max=1.2m) & Near_Hip (Z_max=2.2m) at Net Y=6.70m
    y_mask_near_foot = max(near_foot_max_y_m, 10.50)
    y_mask_near_hip = 13.50
    if h3d is not None:
        tier = getattr(h3d, "tier", 3)
        c_xy = getattr(h3d, "C_xy", None)
        hc = getattr(h3d, "h_c", None)
        s_vec = getattr(h3d, "s_vec", None)
        if tier == 1 and c_xy is not None and hc is not None:
            cy = float(c_xy[1])
            hc_f = float(hc)
            yf_proj = cy + (hc_f / max(hc_f - 1.2, 0.5)) * (NET_Y_M - cy)
            yh_proj = cy + (hc_f / max(hc_f - 2.2, 0.5)) * (NET_Y_M - cy)
            y_mask_near_foot = float(np.clip(yf_proj, 9.20, 10.60))
            y_mask_near_hip = float(np.clip(yh_proj, 12.00, 14.00))
        elif tier == 2 and s_vec is not None:
            sy = float(s_vec[1])
            y_mask_near_foot = float(np.clip(NET_Y_M + 1.2 * sy, 9.20, 10.60))
            y_mask_near_hip = float(np.clip(NET_Y_M + 2.2 * sy, 12.00, 14.00))

    us = np.arange(w_hm, dtype=np.float32)
    vs = np.arange(h_hm, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    pts_hm = np.stack([uu.ravel(), vv.ravel()], axis=1)

    dst_w = int(roi_w_or_hm_wh) if isinstance(roi_w_or_hm_wh, int) else roi.dst_w
    dst_h = int(roi_h) if roi_h is not None else roi.dst_h
    pts_roi = heatmap_to_image_uv(pts_hm, (w_hm, h_hm), (dst_w, dst_h))
    pts_full = roi.roi_to_full_uv(pts_roi)
    pts_court, valid_depth = project_points_homography(H_img_to_court, pts_full)

    xc = pts_court[:, 0].reshape(h_hm, w_hm)
    yc = pts_court[:, 1].reshape(h_hm, w_hm)
    vd = valid_depth.reshape(h_hm, w_hm)

    x_ok = (xc >= -3.0) & (xc <= COURT_WIDTH_M + 3.0) & vd
    near_foot = (x_ok & (yc >= -4.0) & (yc <= y_mask_near_foot)).astype(np.float32)
    far_foot = (x_ok & (yc >= far_foot_min_y_m) & (yc <= 19.5)).astype(np.float32)
    near_hip_relaxed = (x_ok & (yc >= -3.0) & (yc <= y_mask_near_hip)).astype(np.float32)
    far_hip_relaxed = (x_ok & (yc >= 6.70) & (yc <= 24.0)).astype(np.float32)

    if near_foot.sum() < 10:
        near_foot[:] = 1.0
    if far_foot.sum() < 10:
        far_foot[:] = 1.0

    return np.stack([near_foot, near_hip_relaxed, far_foot, far_hip_relaxed], axis=0)


def build_hip_above_foot_mask(
    foot_uv_hm: Tuple[float, float],
    hm_wh: Tuple[int, int] = (96, 72),
    is_near: bool = True,
) -> np.ndarray:
    """Build local spatial prior mask for Hip given detected Foot on (W=96, H=72) heatmap."""
    w_hm, h_hm = int(hm_wh[0]), int(hm_wh[1])
    u_f, v_f = float(foot_uv_hm[0]), float(foot_uv_hm[1])
    est_body_h = 24.0 if is_near else 15.0
    half_w = max(0.38 * est_body_h, 6.0)
    v_min = max(0.0, v_f - 1.35 * est_body_h)
    v_max = min(float(h_hm - 1), v_f - 1.0)

    us = np.arange(w_hm, dtype=np.float32)[None, :]
    vs = np.arange(h_hm, dtype=np.float32)[:, None]
    mask = ((vs >= v_min) & (vs <= max(v_max, v_min + 2.0)) & (np.abs(us - u_f) <= half_w)).astype(
        np.float32
    )
    if mask.sum() < 4:
        mask = (vs <= v_f).astype(np.float32)
    return mask
