"""Tầng 1 Geometry: Broadcast Cut Filter, Flash-Immune Shot Segmenter, White-Mask Line Snapping, & 3-Tier H3D."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.geometry.court_spec import (
    COURT_FLOOR_LINES_2D,
    GROUND_KEYPOINTS_XY,
    NET_BASES_XY,
    NET_TOP_HEIGHTS_M,
    project_points_homography,
)
from src.utils.video_io import compare_hsv_corr, compute_global_hsv_hist


@dataclass
class FrameHomographyResult:
    """Per-frame court validation and 2D RANSAC Homography output."""

    is_valid: bool
    H_court_to_img: Optional[np.ndarray] = None
    H_img_to_court: Optional[np.ndarray] = None
    num_confident_ground: int = 0
    num_inliers: int = 0
    reproj_error_norm_px: float = 999.0
    inlier_mask_8: Optional[np.ndarray] = None


def estimate_frame_homography(
    keypoints_uv_full: np.ndarray,
    confidences: np.ndarray,
    img_wh: Tuple[int, int],
    norm_wh: Tuple[int, int] = (512, 288),
    tau_court: float = 0.35,
    min_ground_points: int = 6,
    ransac_thresh_px: float = 4.0,
    max_reproj_err_px: float = 5.0,
) -> FrameHomographyResult:
    """Validate frame against Broadcast Cut Filter and estimate RANSAC 2D Homography."""
    kps = np.asarray(keypoints_uv_full, dtype=np.float64)
    confs = np.asarray(confidences, dtype=np.float64)

    ground_uv = kps[:8]
    ground_conf = confs[:8]
    valid_idx = np.where((ground_conf >= tau_court) & np.isfinite(ground_uv).all(axis=1))[0]
    n_conf = int(len(valid_idx))
    if n_conf < min_ground_points:
        return FrameHomographyResult(is_valid=False, num_confident_ground=n_conf)

    sx = float(norm_wh[0]) / float(img_wh[0])
    sy = float(norm_wh[1]) / float(img_wh[1])
    S_to_full = np.array(
        [[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )

    src_xy = GROUND_KEYPOINTS_XY[valid_idx].astype(np.float64)
    dst_norm = ground_uv[valid_idx] * np.array([[sx, sy]], dtype=np.float64)

    H_norm, mask = cv2.findHomography(
        src_xy, dst_norm, method=cv2.RANSAC, ransacReprojThreshold=float(ransac_thresh_px)
    )
    if H_norm is None or mask is None:
        return FrameHomographyResult(is_valid=False, num_confident_ground=n_conf)

    inliers_sub = mask.ravel().astype(bool)
    n_inliers = int(inliers_sub.sum())
    if n_inliers < min_ground_points:
        return FrameHomographyResult(
            is_valid=False, num_confident_ground=n_conf, num_inliers=n_inliers
        )

    proj_norm, depth_ok = project_points_homography(H_norm, src_xy[inliers_sub])
    if not np.all(depth_ok):
        return FrameHomographyResult(is_valid=False, num_confident_ground=n_conf)

    errs = np.linalg.norm(proj_norm - dst_norm[inliers_sub], axis=1)
    mean_err = float(np.mean(errs))
    if not np.isfinite(mean_err) or mean_err >= max_reproj_err_px:
        return FrameHomographyResult(
            is_valid=False,
            num_confident_ground=n_conf,
            num_inliers=n_inliers,
            reproj_error_norm_px=mean_err,
        )

    H_full = S_to_full @ H_norm
    if abs(np.linalg.det(H_full)) < 1e-10:
        return FrameHomographyResult(is_valid=False, num_confident_ground=n_conf)
    H_inv = np.linalg.inv(H_full)

    full_inliers = np.zeros((8,), dtype=bool)
    full_inliers[valid_idx[inliers_sub]] = True

    return FrameHomographyResult(
        is_valid=True,
        H_court_to_img=H_full.astype(np.float64),
        H_img_to_court=H_inv.astype(np.float64),
        num_confident_ground=n_conf,
        num_inliers=n_inliers,
        reproj_error_norm_px=mean_err,
        inlier_mask_8=full_inliers,
    )


def validate_single_frame_court(
    kpts_11: np.ndarray,
    confs_11: np.ndarray,
    img_w: int,
    img_h: int,
    court_cfg: Optional[dict] = None,
) -> FrameHomographyResult:
    c = court_cfg or {}
    return estimate_frame_homography(
        kpts_11,
        confs_11,
        img_wh=(int(img_w), int(img_h)),
        norm_wh=tuple(c.get("input_size_wh", [512, 288])),
        tau_court=float(c.get("tau_court", 0.35)),
        min_ground_points=int(c.get("min_ground_points", 6)),
        ransac_thresh_px=float(c.get("ransac_thresh_px", 4.0)),
        max_reproj_err_px=float(c.get("max_reproj_err_px", 5.0)),
    )


def _intersect_2d_lines(line_a: np.ndarray, line_b: np.ndarray) -> Optional[np.ndarray]:
    vx1, vy1, x1, y1 = [float(v) for v in np.asarray(line_a).ravel()]
    vx2, vy2, x2, y2 = [float(v) for v in np.asarray(line_b).ravel()]
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-6:
        return None
    dx, dy = x2 - x1, y2 - y1
    t = (dx * (-vy2) - dy * (-vx2)) / det
    return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float64)


def guarded_line_snapping(
    median_bg_bgr: np.ndarray,
    kps_uv_median: np.ndarray,
    confs_median: np.ndarray,
    H_init: np.ndarray,
    norm_wh: Tuple[int, int] = (512, 288),
    search_half_width_px: int = 24,
    max_corner_shift_1080p_px: float = 34.0,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Section 4.1.3: Guarded Temporal-Median Line Snapping using White Top-Hat + HLS White-Paint Mask."""
    h_img, w_img = median_bg_bgr.shape[:2]
    scale_1080 = float(w_img) / 1920.0
    max_shift_px = max(float(max_corner_shift_1080p_px) * scale_1080, 6.0)
    half_w = max(int(round(search_half_width_px * max(scale_1080, 0.5))), 8)

    # Combine White Top-Hat with HLS high-lightness, low-saturation white paint response (no raw Canny!)
    gray = cv2.cvtColor(median_bg_bgr, cv2.COLOR_BGR2GRAY)
    ksize = max(int(round(15 * max(scale_1080, 0.5))) | 1, 7)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel).astype(np.float32)

    hls = cv2.cvtColor(median_bg_bgr, cv2.COLOR_BGR2HLS)
    lightness = hls[:, :, 1].astype(np.float32)
    saturation = hls[:, :, 2].astype(np.float32)
    white_gate = ((lightness >= 120.0) & (saturation <= 145.0)).astype(np.float32)
    line_response = tophat * (0.35 + 0.65 * white_gate)

    # 6 key court lines: Left outer sideline, Right outer sideline, Near baseline,
    # Near short service line, Far short service line, Far baseline
    line_specs = [
        (np.full(40, 0.00), np.linspace(0.45, 12.95, 40)),
        (np.full(40, 6.10), np.linspace(0.45, 12.95, 40)),
        (np.linspace(0.35, 5.75, 40), np.full(40, 0.00)),
        (np.linspace(0.35, 5.75, 40), np.full(40, 4.72)),
        (np.linspace(0.35, 5.75, 40), np.full(40, 8.68)),
        (np.linspace(0.35, 5.75, 40), np.full(40, 13.40)),
    ]

    # 12-line global BWF alignment score + outside-carpet negative guard (eliminates inner tramline lock!)
    # Outside guard lines sit 0.46m outside the 4 outer doubles edges (pure dark carpet when properly locked!)
    outside_guards = [
        ((-0.46, 0.50), (-0.46, 12.90)),
        ((6.56, 0.50), (6.56, 12.90)),
        ((0.40, -0.60), (5.70, -0.60)),
        ((0.40, 14.00), (5.70, 14.00)),
    ]

    def _score_12_bwf_lines(H_mat: np.ndarray) -> Tuple[float, float]:
        pos_vals: List[float] = []
        for (ax, ay), (bx, by) in COURT_FLOOR_LINES_2D:
            ts = np.linspace(0.06, 0.94, 24, dtype=np.float32)
            pts_c = np.stack([ax + ts * (bx - ax), ay + ts * (by - ay)], axis=1)
            pts_img, ok = project_points_homography(H_mat, pts_c)
            if not np.all(ok):
                continue
            in_b = (
                (pts_img[:, 0] >= 1)
                & (pts_img[:, 0] < w_img - 1)
                & (pts_img[:, 1] >= 1)
                & (pts_img[:, 1] < h_img - 1)
            )
            if not np.any(in_b):
                continue
            xi = np.round(pts_img[in_b, 0]).astype(int)
            yi = np.round(pts_img[in_b, 1]).astype(int)
            pos_vals.extend(np.minimum(line_response[yi, xi], 90.0).tolist())

        neg_vals: List[float] = []
        for (ax, ay), (bx, by) in outside_guards:
            ts = np.linspace(0.08, 0.92, 18, dtype=np.float32)
            pts_c = np.stack([ax + ts * (bx - ax), ay + ts * (by - ay)], axis=1)
            pts_img, ok = project_points_homography(H_mat, pts_c)
            if not np.all(ok):
                continue
            in_b = (
                (pts_img[:, 0] >= 1)
                & (pts_img[:, 0] < w_img - 1)
                & (pts_img[:, 1] >= 1)
                & (pts_img[:, 1] < h_img - 1)
            )
            if not np.any(in_b):
                continue
            xi = np.round(pts_img[in_b, 0]).astype(int)
            yi = np.round(pts_img[in_b, 1]).astype(int)
            neg_vals.extend(np.minimum(line_response[yi, xi], 90.0).tolist())

        mean_pos = float(np.mean(pos_vals)) if pos_vals else 0.0
        mean_neg = float(np.mean(neg_vals)) if neg_vals else 0.0
        return mean_pos - 0.85 * mean_neg, mean_pos

    # Check whether H_init is accidentally shifted onto inner singles/doubles tramlines and generate hypotheses
    hypotheses: List[np.ndarray] = [H_init.copy()]
    # Scale-out hypotheses in court space (if CourtNet locked slightly inside outer tramlines):
    # maps inner singles/long-service rectangle [dx..6.10-dx, dy..13.40-dy] -> outer [0..6.10, 0..13.40]
    for dx_in, dy_in in ((0.46, 0.0), (0.0, 0.76), (0.46, 0.76)):
        src_c = np.array([[0.0, 0.0], [6.10, 0.0], [6.10, 13.40], [0.0, 13.40]], dtype=np.float64)
        # If H_init maps [0..6.10] onto inner lines, then outer lines sit at [-dx_in..6.10+dx_in]
        ext_c = np.array(
            [[-dx_in, -dy_in], [6.10 + dx_in, -dy_in], [6.10 + dx_in, 13.40 + dy_in], [-dx_in, 13.40 + dy_in]],
            dtype=np.float32,
        )
        uv_ext, ok_e = project_points_homography(H_init, ext_c)
        if np.all(ok_e):
            H_ext, _ = cv2.findHomography(src_c, uv_ext.astype(np.float64), method=0)
            if H_ext is not None:
                hypotheses.append(H_ext)

    # Pick starting hypothesis with highest 12-line BWF alignment score!
    best_h0 = H_init.copy()
    best_sc0, _ = _score_12_bwf_lines(best_h0)
    for H_hyp in hypotheses[1:]:
        sc_h, mp_h = _score_12_bwf_lines(H_hyp)
        if sc_h > best_sc0 + 4.0 and mp_h >= 12.0:
            best_sc0 = sc_h
            best_h0 = H_hyp

    # Two-pass coarse-to-fine white-line fitting on the 6 primary BWF lines
    H_curr = best_h0.copy()
    snapped_8 = None
    for pass_hw in (half_w, max(6, half_w // 3)):
        fitted_lines: List[Optional[np.ndarray]] = []
        offsets = np.arange(-pass_hw, pass_hw + 1, dtype=np.float32)
        ok_all = True

        for xs_c, ys_c in line_specs:
            pts_c = np.stack([xs_c, ys_c], axis=1)
            pts_img, ok = project_points_homography(H_curr, pts_c)
            if not np.all(ok):
                ok_all = False
                break

            tangent = pts_img[-1] - pts_img[0]
            t_norm = float(np.linalg.norm(tangent))
            if t_norm < 1e-3:
                ok_all = False
                break
            normal = np.array([-tangent[1] / t_norm, tangent[0] / t_norm], dtype=np.float32)

            dist_prior = np.exp(-0.5 * (offsets / max(float(pass_hw) * 0.75, 4.0)) ** 2)
            peak_pts: List[np.ndarray] = []
            for p in pts_img:
                probe = p[None, :] + offsets[:, None] * normal[None, :]
                xi = np.clip(np.round(probe[:, 0]).astype(int), 0, w_img - 1)
                yi = np.clip(np.round(probe[:, 1]).astype(int), 0, h_img - 1)
                raw_v = line_response[yi, xi]
                best_idx = int(np.argmax(raw_v * (0.65 + 0.35 * dist_prior)))
                if float(raw_v[best_idx]) >= 10.0:
                    peak_pts.append(probe[best_idx])

            if len(peak_pts) < 12:
                ok_all = False
                break

            arr_pts = np.asarray(peak_pts, dtype=np.float32).reshape(-1, 1, 2)
            line_fit = cv2.fitLine(arr_pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
            fitted_lines.append(line_fit)

        if not ok_all:
            return kps_uv_median.copy(), H_init.copy(), False

        pairs = [(0, 2), (1, 2), (0, 3), (1, 3), (0, 4), (1, 4), (0, 5), (1, 5)]
        cand_8 = np.zeros((8, 2), dtype=np.float64)
        for idx, (la, lb) in enumerate(pairs):
            pt = _intersect_2d_lines(fitted_lines[la], fitted_lines[lb])
            if pt is None or not np.isfinite(pt).all():
                return kps_uv_median.copy(), H_init.copy(), False
            cand_8[idx] = pt

        H_cand, _ = cv2.findHomography(GROUND_KEYPOINTS_XY.astype(np.float64), cand_8, method=0)
        if H_cand is None or abs(np.linalg.det(H_cand)) < 1e-10:
            return kps_uv_median.copy(), H_init.copy(), False
        H_curr = H_cand
        snapped_8 = cand_8

    assert snapped_8 is not None
    raw_8 = np.asarray(kps_uv_median[:8], dtype=np.float64)
    conf_mask = np.asarray(confs_median[:8]) >= 0.35
    if conf_mask.sum() < 6:
        return kps_uv_median.copy(), H_init.copy(), False

    shifts = np.linalg.norm(snapped_8[conf_mask] - raw_8[conf_mask], axis=1)
    if float(np.max(shifts)) > max_shift_px:
        return kps_uv_median.copy(), H_init.copy(), False

    sx = float(norm_wh[0]) / float(w_img)
    sy = float(norm_wh[1]) / float(h_img)
    scale_vec = np.array([[sx, sy]], dtype=np.float64)

    H_snap = H_curr
    proj_raw, _ = project_points_homography(H_init, GROUND_KEYPOINTS_XY[conf_mask])
    err_raw = float(np.mean(np.linalg.norm((proj_raw - raw_8[conf_mask]) * scale_vec, axis=1)))

    proj_snap, _ = project_points_homography(H_snap, GROUND_KEYPOINTS_XY)
    err_snap = float(np.mean(np.linalg.norm((proj_snap - snapped_8) * scale_vec, axis=1)))

    # Guard: snapped lines must remain projectively consistent AND boost 12-line BWF alignment score!
    sc_init, _ = _score_12_bwf_lines(H_init)
    sc_snap, mp_snap = _score_12_bwf_lines(H_snap)
    geom_ok = err_snap <= max(err_raw + 0.8, 2.2)
    paint_improved = (sc_snap > sc_init + 2.0) and (mp_snap >= 12.0)
    if not (geom_ok and (err_snap < err_raw or paint_improved)):
        return kps_uv_median.copy(), H_init.copy(), False

    out_kps = np.asarray(kps_uv_median, dtype=np.float64).copy()
    out_kps[:8] = snapped_8
    return out_kps.astype(np.float32), H_snap.astype(np.float64), True


@dataclass
class H3DCalibration:
    """3-Tier Homography-Anchored 3D Geometry (H3D-Pro v2) calibration object."""

    tier: int  # 1, 2, or 3
    H_court_to_img: np.ndarray
    H_img_to_court: np.ndarray
    C_xy: Optional[np.ndarray] = None
    h_c: Optional[float] = None
    s_vec: Optional[np.ndarray] = None
    convergence_deg: float = 0.0
    hc_candidates: Dict[str, float] = field(default_factory=dict)
    snapped_lines: bool = False
    floor_kpts_xy: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.floor_kpts_xy is None:
            pts, _ = project_points_homography(self.H_court_to_img, GROUND_KEYPOINTS_XY)
            self.floor_kpts_xy = pts

    def image_to_ground(self, uv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        orig_shape = np.asarray(uv).shape
        pts, valid = project_points_homography(self.H_img_to_court, np.asarray(uv).reshape(-1, 2))
        return pts.reshape(orig_shape), valid

    def img_to_floor(self, uv: np.ndarray) -> np.ndarray:
        arr = np.asarray(uv, dtype=np.float32)
        pts, _ = project_points_homography(self.H_img_to_court, arr.reshape(-1, 2))
        return pts[0] if arr.ndim == 1 else pts

    def rectify_ground_at_z(self, p_tilde: np.ndarray, z_m: float | np.ndarray) -> np.ndarray:
        pt = np.asarray(p_tilde, dtype=np.float64)
        z = np.asarray(z_m, dtype=np.float64)
        if self.tier == 1 and self.C_xy is not None and self.h_c is not None:
            c_xy = self.C_xy.astype(np.float64)
            factor = 1.0 - np.clip(z / float(self.h_c), -0.5, 0.92)
            if factor.ndim > 0 and pt.ndim == 2:
                factor = factor[:, None]
            return (c_xy + factor * (pt - c_xy)).astype(np.float32)
        if self.tier == 2 and self.s_vec is not None:
            sv = self.s_vec.astype(np.float64)
            if z.ndim > 0 and pt.ndim == 2:
                return (pt - z[:, None] * sv[None, :]).astype(np.float32)
            return (pt - z * sv).astype(np.float32)
        return pt.astype(np.float32)

    def backproject_floor_at_z(self, p_tilde: np.ndarray, z_m: float | np.ndarray) -> np.ndarray:
        return self.rectify_ground_at_z(p_tilde, z_m)

    def project_3d_to_image(self, xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pts3 = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        xy = pts3[:, :2]
        z = pts3[:, 2]

        if self.tier == 1 and self.C_xy is not None and self.h_c is not None:
            hc = float(self.h_c)
            denom = np.maximum(hc - z, 0.25)
            scale = (hc / denom)[:, None]
            c_xy = self.C_xy.astype(np.float64)[None, :]
            p_floor = c_xy + scale * (xy - c_xy)
        elif self.tier == 2 and self.s_vec is not None:
            p_floor = xy + z[:, None] * self.s_vec.astype(np.float64)[None, :]
        else:
            p_floor = xy

        return project_points_homography(self.H_court_to_img, p_floor)

    def project_3d_to_img(self, xyz: np.ndarray) -> np.ndarray:
        arr = np.asarray(xyz, dtype=np.float32)
        uv, _ = self.project_3d_to_image(arr.reshape(-1, 3))
        return uv[0] if arr.ndim == 1 else uv

    def local_vertical_px_per_meter_z(self, xy_ground: np.ndarray) -> float:
        """Section 4.3.2 Line 231: Local vertical pixels per 1.0m height at floor position xy_ground."""
        xy = np.asarray(xy_ground, dtype=np.float32).reshape(-1, 2)
        n = len(xy)
        p0 = np.hstack([xy, np.zeros((n, 1), dtype=np.float32)])
        p1 = np.hstack([xy, np.ones((n, 1), dtype=np.float32)])
        uv0, ok0 = self.project_3d_to_image(p0)
        uv1, ok1 = self.project_3d_to_image(p1)
        if not (ok0[0] and ok1[0]):
            return 35.0
        dv = float(uv0[0, 1] - uv1[0, 1])
        return max(dv, 5.0)

    def local_vertical_px_per_meter_batch(self, xy_ground: np.ndarray) -> np.ndarray:
        """Vectorized px_per_meter(p_tilde(t)) for an entire trajectory segment (N, 2)."""
        xy = np.asarray(xy_ground, dtype=np.float32).reshape(-1, 2)
        n = len(xy)
        p0 = np.hstack([xy, np.zeros((n, 1), dtype=np.float32)])
        p1 = np.hstack([xy, np.ones((n, 1), dtype=np.float32)])
        uv0, ok0 = self.project_3d_to_image(p0)
        uv1, ok1 = self.project_3d_to_image(p1)
        dv = np.where(ok0 & ok1, uv0[:, 1] - uv1[:, 1], 35.0)
        return np.maximum(dv, 5.0).astype(np.float32)


def calibrate_h3d(
    H_court_to_img: np.ndarray,
    keypoints_11_uv: np.ndarray,
    confidences_11: np.ndarray,
    tau_net: float = 0.30,
    omega_post: float = 1.0,
    omega_center: float = 0.15,
    min_net_proj_y_m: float = 6.75,
    cx_bounds: Tuple[float, float] = (-3.0, 9.0),
    cy_bounds: Tuple[float, float] = (-60.0, -3.0),
    hc_bounds: Tuple[float, float] = (2.5, 35.0),
    max_hc_lr_rel_diff: float = 0.20,
    min_convergence_deg: float = 3.0,
    snapped_lines: bool = False,
) -> H3DCalibration:
    """Section 4.1.4: Calibrate 3-Tier H3D from Homography H and 3 Net-Top keypoints (8, 9, 10)."""
    H = np.asarray(H_court_to_img, dtype=np.float64)
    H_inv = np.linalg.inv(H)
    floor_kpts = np.asarray(keypoints_11_uv[:8], dtype=np.float32).copy()

    net_uv = np.asarray(keypoints_11_uv[8:11], dtype=np.float64)
    net_conf = np.asarray(confidences_11[8:11], dtype=np.float64)
    T_tilde, depth_ok = project_points_homography(H_inv, net_uv)

    labels = ["L", "M", "R"]
    valid_ids: List[int] = []
    for i in range(3):
        if (
            net_conf[i] >= tau_net
            and depth_ok[i]
            and np.isfinite(T_tilde[i]).all()
            and float(T_tilde[i, 1]) > min_net_proj_y_m
        ):
            valid_ids.append(i)

    if len(valid_ids) < 2:
        return H3DCalibration(
            tier=3,
            H_court_to_img=H,
            H_img_to_court=H_inv,
            snapped_lines=snapped_lines,
            floor_kpts_xy=floor_kpts,
        )

    both_posts_valid = (0 in valid_ids) and (2 in valid_ids)
    weights = {
        0: float(omega_post),
        1: float(omega_center if both_posts_valid else omega_post),
        2: float(omega_post),
    }

    rows_A: List[np.ndarray] = []
    rows_b: List[float] = []
    ray_dirs: Dict[int, np.ndarray] = {}

    for i in valid_ids:
        B_i = NET_BASES_XY[i].astype(np.float64)
        v_i = T_tilde[i].astype(np.float64) - B_i
        v_len = float(np.linalg.norm(v_i))
        if v_len < 1e-4:
            continue
        ray_dirs[i] = v_i / v_len
        n_hat = np.array([-v_i[1] / v_len, v_i[0] / v_len], dtype=np.float64)
        sw = float(np.sqrt(weights[i]))
        rows_A.append(sw * n_hat)
        rows_b.append(sw * float(np.dot(n_hat, B_i)))

    if len(rows_A) >= 2:
        A_mat = np.stack(rows_A, axis=0)
        b_vec = np.array(rows_b, dtype=np.float64)
        sol, _, rank, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
        if rank == 2 and np.isfinite(sol).all():
            cx, cy = float(sol[0]), float(sol[1])
            C_xy = np.array([cx, cy], dtype=np.float64)

            hc_map: Dict[str, float] = {}
            for i in valid_ids:
                B_i = NET_BASES_XY[i].astype(np.float64)
                T_i = T_tilde[i].astype(np.float64)
                H_i = float(NET_TOP_HEIGHTS_M[i])
                if float(np.dot(T_i - B_i, B_i - C_xy)) <= 0.0:
                    continue
                if i == 1:
                    dy_net = float(T_i[1] - 6.70)
                    if dy_net > 1e-4 and (6.70 - cy) > 0:
                        hc_map[labels[i]] = H_i * (1.0 + (6.70 - cy) / dy_net)
                else:
                    d_i = float(np.linalg.norm(B_i - C_xy))
                    delta_d_i = float(np.linalg.norm(T_i - B_i))
                    if delta_d_i > 1e-4:
                        hc_map[labels[i]] = H_i * (1.0 + d_i / delta_d_i)

            if len(hc_map) >= 2:
                hc_med = float(np.median(list(hc_map.values())))
                bounds_ok = (
                    cx_bounds[0] <= cx <= cx_bounds[1]
                    and cy_bounds[0] <= cy <= cy_bounds[1]
                    and hc_bounds[0] <= hc_med <= hc_bounds[1]
                )

                lr_ok = True
                conv_deg = 0.0
                if both_posts_valid and ("L" in hc_map) and ("R" in hc_map):
                    hc_l, hc_r = hc_map["L"], hc_map["R"]
                    rel_diff = abs(hc_l - hc_r) / max(hc_l, hc_r, 1e-6)
                    cos_ang = float(np.clip(np.dot(ray_dirs[0], ray_dirs[2]), -1.0, 1.0))
                    conv_deg = float(np.degrees(np.arccos(cos_ang)))
                    lr_ok = (rel_diff < max_hc_lr_rel_diff) and (conv_deg >= min_convergence_deg)
                elif len(ray_dirs) >= 2:
                    ks = sorted(ray_dirs.keys())
                    cos_ang = float(np.clip(np.dot(ray_dirs[ks[0]], ray_dirs[ks[-1]]), -1.0, 1.0))
                    conv_deg = float(np.degrees(np.arccos(cos_ang)))
                    lr_ok = conv_deg >= (0.5 * min_convergence_deg)

                if bounds_ok and lr_ok:
                    return H3DCalibration(
                        tier=1,
                        H_court_to_img=H,
                        H_img_to_court=H_inv,
                        C_xy=C_xy.astype(np.float32),
                        h_c=hc_med,
                        convergence_deg=conv_deg,
                        hc_candidates=hc_map,
                        snapped_lines=snapped_lines,
                        floor_kpts_xy=floor_kpts,
                    )

    # Tier 2 Fallback: Telephoto-Limit Parallel Parallax Vector s_vec
    s_per_pt = {
        i: (T_tilde[i].astype(np.float64) - NET_BASES_XY[i].astype(np.float64))
        / float(NET_TOP_HEIGHTS_M[i])
        for i in valid_ids
    }
    if both_posts_valid:
        sx = 0.5 * (s_per_pt[0][0] + s_per_pt[2][0])
    else:
        w_sum_x = sum(weights[i] for i in valid_ids)
        sx = sum(weights[i] * s_per_pt[i][0] for i in valid_ids) / max(w_sum_x, 1e-6)

    sy = sum(s_per_pt[i][1] for i in valid_ids) / float(len(valid_ids))
    s_vec = np.array([sx, sy], dtype=np.float32)

    if float(np.linalg.norm(s_vec)) < 1e-4:
        return H3DCalibration(
            tier=3,
            H_court_to_img=H,
            H_img_to_court=H_inv,
            snapped_lines=snapped_lines,
            floor_kpts_xy=floor_kpts,
        )

    return H3DCalibration(
        tier=2,
        H_court_to_img=H,
        H_img_to_court=H_inv,
        s_vec=s_vec,
        snapped_lines=snapped_lines,
        floor_kpts_xy=floor_kpts,
    )


def calibrate_h3d_from_median(
    kpts_11: np.ndarray,
    confs_11: np.ndarray,
    img_w: int,
    img_h: int,
    court_cfg: Optional[dict] = None,
) -> Optional[H3DCalibration]:
    """One-step Homography RANSAC + 3-Tier H3D Calibration from median 11 keypoints."""
    hom = validate_single_frame_court(kpts_11, confs_11, img_w, img_h, court_cfg)
    if not hom.is_valid or hom.H_court_to_img is None:
        return None
    c = court_cfg or {}
    return calibrate_h3d(
        hom.H_court_to_img,
        kpts_11,
        confs_11,
        tau_net=float(c.get("tau_net", 0.30)),
    )


def segment_static_shots(
    valid_flags: List[bool] | np.ndarray,
    kpts_list: List[np.ndarray],
    hsv_hists: List[Optional[np.ndarray]],
    img_w: int,
    img_h: int,
    court_cfg: Optional[dict] = None,
) -> List[Tuple[int, int]]:
    """Section 4.1.2: Batch static shot segmentation with Flash-Immune HSV cut detection.

    Condition 3 requires BOTH corr(t, t-1) < 0.70 AND corr(t+1, t-1) < 0.70 so a 1-frame
    camera flash in the arena never splits a static shot!
    """
    c = court_cfg or {}
    inv_reset = int(c.get("invalid_streak_reset", 5))
    shift_thresh = float(c.get("corner_shift_px", 15.0))
    shift_reset = int(c.get("shift_streak_reset", 5))
    hsv_thresh = float(c.get("hsv_corr_cut_thresh", 0.70))

    sx = 512.0 / float(img_w)
    sy = 288.0 / float(img_h)
    scale = np.array([[sx, sy]], dtype=np.float32)

    n = len(valid_flags)
    shots: List[Tuple[int, int]] = []
    cur_start: Optional[int] = None
    cur_end: int = -1
    cur_kps: List[np.ndarray] = []
    anchor_hist: Optional[np.ndarray] = None
    inv_streak = 0
    shift_streak = 0

    for t in range(n):
        # Condition 3: Persistent HSV scene cut compared against clean shot anchor_hist (flash-immune!)
        is_hsv_cut = False
        if cur_start is not None and anchor_hist is not None and hsv_hists[t] is not None:
            c_curr = compare_hsv_corr(anchor_hist, hsv_hists[t])
            if c_curr < hsv_thresh:
                if t + 1 < n and hsv_hists[t + 1] is not None:
                    c_next = compare_hsv_corr(anchor_hist, hsv_hists[t + 1])
                    is_hsv_cut = c_next < hsv_thresh
                else:
                    is_hsv_cut = True
            else:
                anchor_hist = hsv_hists[t]

        if is_hsv_cut and cur_start is not None:
            shots.append((cur_start, cur_end))
            cur_start = None
            cur_kps = []
            anchor_hist = None
            inv_streak = 0
            shift_streak = 0

        if not bool(valid_flags[t]):
            inv_streak += 1
            if inv_streak >= inv_reset and cur_start is not None:
                shots.append((cur_start, cur_end))
                cur_start = None
                cur_kps = []
                anchor_hist = None
                shift_streak = 0
            continue

        inv_streak = 0
        kp = np.asarray(kpts_list[t], dtype=np.float32)

        if cur_start is None:
            cur_start = t
            cur_end = t
            cur_kps = [kp]
            anchor_hist = hsv_hists[t]
            shift_streak = 0
            continue

        if len(cur_kps) >= 3:
            med8 = np.median(np.stack(cur_kps, axis=0)[:, :8, :], axis=0)
            diff = float(np.median(np.linalg.norm((kp[:8] - med8) * scale, axis=1)))
            if diff > shift_thresh:
                shift_streak += 1
                if shift_streak >= shift_reset:
                    shots.append((cur_start, t - shift_reset))
                    cur_start = t - shift_reset + 1
                    cur_kps = cur_kps[-(shift_reset - 1) :] + [kp]
                    cur_end = t
                    shift_streak = 0
                    continue
            else:
                shift_streak = 0

        cur_kps.append(kp)
        cur_end = t

    if cur_start is not None:
        shots.append((cur_start, cur_end))

    return shots


class ShotTracker:
    """Section 4.1.2: Streaming Shot Grouping with Flash-Immune 1-Frame Pending Cut Verification."""

    def __init__(
        self,
        img_wh: Tuple[int, int],
        norm_wh: Tuple[int, int] = (512, 288),
        tau_court: float = 0.35,
        tau_net: float = 0.30,
        invalid_streak_reset: int = 5,
        corner_shift_px: float = 15.0,
        shift_streak_reset: int = 5,
        hsv_corr_cut_thresh: float = 0.70,
        max_bg_samples: int = 30,
    ) -> None:
        self.img_wh = img_wh
        self.norm_wh = norm_wh
        self.tau_court = tau_court
        self.tau_net = tau_net
        self.invalid_streak_reset = invalid_streak_reset
        self.corner_shift_px = corner_shift_px
        self.shift_streak_reset = shift_streak_reset
        self.hsv_corr_cut_thresh = hsv_corr_cut_thresh
        self.max_bg_samples = max_bg_samples

        self.shot_id: int = 0
        self.invalid_streak: int = 0
        self.shift_streak: int = 0
        self.anchor_hsv_hist: Optional[np.ndarray] = None
        self.pending_hsv_cut: bool = False
        self.kps_buffer: List[np.ndarray] = []
        self.conf_buffer: List[np.ndarray] = []
        self.bg_frames: List[np.ndarray] = []
        self.frame_counter_in_shot: int = 0
        self._cached_med: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.completed_shots: Dict[int, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}

    def _reset_shot(self) -> None:
        if len(self.kps_buffer) > 0:
            self.completed_shots[self.shot_id] = (
                *self.get_shot_median_keypoints(),
                self.get_temporal_median_background(),
            )
            self.shot_id += 1
        self.invalid_streak = 0
        self.shift_streak = 0
        self.pending_hsv_cut = False
        self.kps_buffer = []
        self.conf_buffer = []
        self.bg_frames = []
        self.frame_counter_in_shot = 0
        self._cached_med = None

    def update(
        self,
        frame_bgr: Optional[np.ndarray],
        kps_11_uv: np.ndarray,
        confs_11: np.ndarray,
        hom_res: FrameHomographyResult,
    ) -> Tuple[int, bool]:
        started_new = False
        curr_hist = compute_global_hsv_hist(frame_bgr) if frame_bgr is not None else None

        # Flash-immune HSV cut check: require BOTH frame t and frame t+1 to diverge from t-1!
        if self.anchor_hsv_hist is not None and curr_hist is not None and len(self.kps_buffer) > 0:
            corr = compare_hsv_corr(self.anchor_hsv_hist, curr_hist)
            if corr < self.hsv_corr_cut_thresh:
                if self.pending_hsv_cut:
                    self._reset_shot()
                    started_new = True
                    self.anchor_hsv_hist = curr_hist
                else:
                    self.pending_hsv_cut = True
            else:
                self.pending_hsv_cut = False
                self.anchor_hsv_hist = curr_hist
        elif curr_hist is not None:
            self.anchor_hsv_hist = curr_hist

        if not hom_res.is_valid:
            self.invalid_streak += 1
            if self.invalid_streak >= self.invalid_streak_reset and len(self.kps_buffer) > 0:
                self._reset_shot()
                started_new = True
            return self.shot_id, started_new

        self.invalid_streak = 0

        if len(self.kps_buffer) >= 3:
            if self._cached_med is None or len(self.kps_buffer) <= 30 or (len(self.kps_buffer) % 30 == 0):
                self._cached_med = self.get_shot_median_keypoints()
            med_kps, med_confs = self._cached_med
            vis = (confs_11[:8] >= self.tau_court) & (med_confs[:8] >= self.tau_court)
            if vis.sum() >= 4:
                sx = float(self.norm_wh[0]) / float(self.img_wh[0])
                sy = float(self.norm_wh[1]) / float(self.img_wh[1])
                scale = np.array([[sx, sy]], dtype=np.float32)
                diffs = np.linalg.norm((kps_11_uv[:8][vis] - med_kps[:8][vis]) * scale, axis=1)
                if float(np.median(diffs)) > self.corner_shift_px:
                    self.shift_streak += 1
                    if self.shift_streak >= self.shift_streak_reset:
                        self._reset_shot()
                        started_new = True
                else:
                    self.shift_streak = 0

        self.kps_buffer.append(np.asarray(kps_11_uv, dtype=np.float32).copy())
        self.conf_buffer.append(np.asarray(confs_11, dtype=np.float32).copy())
        self.frame_counter_in_shot += 1

        if frame_bgr is not None and len(self.bg_frames) < self.max_bg_samples:
            if self.frame_counter_in_shot == 1 or self.frame_counter_in_shot % 12 == 0:
                self.bg_frames.append(frame_bgr.copy())

        return self.shot_id, started_new

    def get_shot_median_keypoints(self) -> Tuple[np.ndarray, np.ndarray]:
        kps_arr = np.stack(self.kps_buffer, axis=0)
        conf_arr = np.stack(self.conf_buffer, axis=0)
        out_kps = np.zeros((11, 2), dtype=np.float32)
        out_conf = np.zeros((11,), dtype=np.float32)

        for k in range(11):
            thresh = self.tau_court if k < 8 else self.tau_net
            good = conf_arr[:, k] >= thresh
            if good.sum() > 0:
                out_kps[k] = np.median(kps_arr[good, k, :], axis=0)
                out_conf[k] = float(np.median(conf_arr[good, k]))
            else:
                out_kps[k] = np.median(kps_arr[:, k, :], axis=0)
                out_conf[k] = float(np.median(conf_arr[:, k]))

        return out_kps, out_conf

    def get_temporal_median_background(self) -> Optional[np.ndarray]:
        if len(self.bg_frames) < 5:
            return None
        return np.median(np.stack(self.bg_frames, axis=0), axis=0).astype(np.uint8)
