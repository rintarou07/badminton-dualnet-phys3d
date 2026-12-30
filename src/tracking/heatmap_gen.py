"""Tầng 4: Active-Play vs Dead-Time classification, 2D Gaussian KDE Heatmap, & Court Renderer."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from scipy.signal import savgol_filter

from src.geometry.court_spec import COURT_FLOOR_LINES_2D, COURT_LENGTH_M, COURT_WIDTH_M, NET_Y_M


def _speed_from_xy_or_speed(arr: np.ndarray, fps: float) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 1:
        return np.nan_to_num(a, nan=0.0)
    # (T, 2) position series -> compute instantaneous speed via Savitzky-Golay deriv=1
    T = len(a)
    clean = np.nan_to_num(a, nan=0.0)
    w = max(int(round(0.25 * fps)) | 1, 5)
    if T >= w:
        vx = savgol_filter(clean[:, 0], window_length=w, polyorder=2, deriv=1, delta=1.0 / fps)
        vy = savgol_filter(clean[:, 1], window_length=w, polyorder=2, deriv=1, delta=1.0 / fps)
        spd = np.hypot(vx, vy).astype(np.float32)
    else:
        diffs = np.diff(clean, axis=0, prepend=clean[:1]) * float(fps)
        spd = np.linalg.norm(diffs, axis=1).astype(np.float32)
    spd[~np.isfinite(a).all(axis=1)] = 0.0
    return spd


def classify_active_play(
    near_speed_or_xy: np.ndarray,
    far_speed_or_xy: np.ndarray,
    is_valid_frame: np.ndarray,
    fps: float = 30.0,
    active_cfg: Optional[dict] = None,
    *,
    speed_each_thresh: float = 0.80,
    speed_avg_thresh: float = 1.20,
    min_dead_duration_sec: float = 3.0,
) -> np.ndarray:
    """Section 4.3.4: Flag DEAD_TIME only when BOTH players move slowly for >= 3.0s continuously."""
    if active_cfg is not None:
        speed_each_thresh = float(active_cfg.get("speed_each_mps", speed_each_thresh))
        speed_avg_thresh = float(active_cfg.get("speed_avg_mps", speed_avg_thresh))
        min_dead_duration_sec = float(active_cfg.get("min_dead_duration_sec", min_dead_duration_sec))

    T = len(is_valid_frame)
    ns = _speed_from_xy_or_speed(near_speed_or_xy, fps)
    fs = _speed_from_xy_or_speed(far_speed_or_xy, fps)

    both_slow = ((ns < speed_each_thresh) & (fs < speed_each_thresh)) | (
        0.5 * (ns + fs) < speed_avg_thresh
    )
    slow_candidate = np.asarray(is_valid_frame, dtype=bool) & both_slow

    min_frames = max(int(round(min_dead_duration_sec * fps)), 15)
    is_dead = np.zeros((T,), dtype=bool)

    i = 0
    while i < T:
        if not slow_candidate[i]:
            i += 1
            continue
        j = i
        while j < T and slow_candidate[j]:
            j += 1
        if (j - i) >= min_frames:
            is_dead[i:j] = True
        i = j

    return np.asarray(is_valid_frame, dtype=bool) & (~is_dead)


def court_xy_to_canvas_uv(
    xy_m: np.ndarray,
    cm_per_px: float = 1.0,
    margin_px: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(xy_m, dtype=np.float32).reshape(-1, 2)
    scale = 100.0 / float(cm_per_px)
    u = float(margin_px) + pts[:, 0] * scale
    v = float(margin_px) + (COURT_LENGTH_M - pts[:, 1]) * scale
    valid = np.isfinite(u) & np.isfinite(v)
    return np.stack([u, v], axis=1), valid


class CourtKDEHeatmap:
    """Real-time O(1) incremental 2D Gaussian KDE accumulator & BWF court renderer."""

    def __init__(
        self,
        hm_cfg: Optional[dict] = None,
        *,
        cm_per_px: float = 1.0,
        margin_px: int = 100,
        kde_sigma_cm: float = 20.0,
        colormap: int = cv2.COLORMAP_TURBO,
        clip_to_court: bool = True,
        min_peak_frames: float = 0.0,
        gamma: float = 0.68,
    ) -> None:
        if isinstance(hm_cfg, dict):
            cm_per_px = float(hm_cfg.get("cm_per_px", hm_cfg.get("grid_cm_per_px", cm_per_px)))
            margin_px = int(hm_cfg.get("margin_px", hm_cfg.get("canvas_margin_px", margin_px)))
            kde_sigma_cm = float(hm_cfg.get("kde_sigma_cm", kde_sigma_cm))
            clip_to_court = bool(hm_cfg.get("clip_to_court", clip_to_court))
            min_peak_frames = float(hm_cfg.get("min_peak_frames", min_peak_frames))
            gamma = float(hm_cfg.get("gamma", gamma))

        self.cm_per_px = float(cm_per_px)
        self.margin_px = int(margin_px)
        self.scale = 100.0 / self.cm_per_px
        self.court_w_px = int(round(COURT_WIDTH_M * self.scale))    # 610
        self.court_h_px = int(round(COURT_LENGTH_M * self.scale))   # 1340
        self.canvas_w = self.court_w_px + 2 * self.margin_px        # 810
        self.canvas_h = self.court_h_px + 2 * self.margin_px        # 1540
        self.kde_sigma_cm = float(kde_sigma_cm)
        self.sigma_px = float(kde_sigma_cm) / self.cm_per_px        # 20.0
        self.colormap = colormap
        self.clip_to_court = bool(clip_to_court)
        self.min_peak_frames = max(float(min_peak_frames), 0.0)
        self.gamma = float(gamma)

        # Strict interior mask matching outer white BWF court lines [0..6.10m] x [0..13.40m]
        self._court_mask = np.zeros((self.canvas_h, self.canvas_w), dtype=bool)
        x0, y0 = self.margin_px, self.margin_px
        x1, y1 = x0 + self.court_w_px, y0 + self.court_h_px
        self._court_mask[y0 : y1 + 1, x0 : x1 + 1] = True

        self.hist = np.zeros((self.canvas_h, self.canvas_w), dtype=np.float32)
        self.total_samples: int = 0
        self._cached_key: Optional[Tuple[int, bool]] = None
        self._cached_density: Optional[np.ndarray] = None
        self._base_court_bgr = self._render_base_court()

    def reset(self) -> None:
        self.hist.fill(0.0)
        self.total_samples = 0
        self._cached_key = None
        self._cached_density = None

    def add_points(self, xy_m: np.ndarray, weights: np.ndarray | None = None) -> None:
        pts = np.asarray(xy_m, dtype=np.float32).reshape(-1, 2)
        uv, valid = court_xy_to_canvas_uv(pts, self.cm_per_px, self.margin_px)
        if self.clip_to_court:
            valid = (
                valid
                & (pts[:, 0] >= 0.0)
                & (pts[:, 0] <= COURT_WIDTH_M)
                & (pts[:, 1] >= 0.0)
                & (pts[:, 1] <= COURT_LENGTH_M)
            )
        if not np.any(valid):
            return
        ui = np.round(uv[valid, 0]).astype(np.int32)
        vi = np.round(uv[valid, 1]).astype(np.int32)
        in_bounds = (ui >= 0) & (ui < self.canvas_w) & (vi >= 0) & (vi < self.canvas_h)
        if self.clip_to_court:
            x0, y0 = self.margin_px, self.margin_px
            x1, y1 = x0 + self.court_w_px, y0 + self.court_h_px
            in_bounds = in_bounds & (ui >= x0) & (ui <= x1) & (vi >= y0) & (vi <= y1)
        ui = ui[in_bounds]
        vi = vi[in_bounds]
        if len(ui) == 0:
            return
        if weights is not None:
            w = np.asarray(weights, dtype=np.float32).ravel()[valid][in_bounds]
            np.add.at(self.hist, (vi, ui), w)
        else:
            np.add.at(self.hist, (vi, ui), 1.0)
        self.total_samples += int(len(ui))
        self._cached_key = None

    def compute_density(self, sqrt_norm: bool = True) -> np.ndarray:
        if self.total_samples == 0 or float(self.hist.max()) <= 0.0:
            return np.zeros((self.canvas_h, self.canvas_w), dtype=np.float32)
        cache_k = (self.total_samples, bool(sqrt_norm))
        if self._cached_key == cache_k and self._cached_density is not None:
            return self._cached_density
        if self.sigma_px >= 12.0:
            small_w, small_h = max(self.canvas_w // 2, 1), max(self.canvas_h // 2, 1)
            hist_s = cv2.resize(self.hist, (small_w, small_h), interpolation=cv2.INTER_AREA)
            kde_s = cv2.GaussianBlur(
                hist_s, ksize=(0, 0), sigmaX=self.sigma_px * 0.5, sigmaY=self.sigma_px * 0.5
            )
            kde = cv2.resize(kde_s, (self.canvas_w, self.canvas_h), interpolation=cv2.INTER_LINEAR)
        else:
            kde = cv2.GaussianBlur(
                self.hist, ksize=(0, 0), sigmaX=self.sigma_px, sigmaY=self.sigma_px
            )
        if self.clip_to_court:
            kde[~self._court_mask] = 0.0
        i_max = float(kde.max())
        if i_max <= 1e-12:
            return np.zeros_like(kde)
        # Prevent early / newly-visited spots from instantly flashing red before accumulating real dwell time
        min_peak_density = self.min_peak_frames / (2.0 * np.pi * (self.sigma_px ** 2))
        denom = max(i_max, min_peak_density)
        norm = np.clip(kde / denom, 0.0, 1.0)
        out = np.power(norm, self.gamma) if sqrt_norm else norm
        self._cached_key = cache_k
        self._cached_density = out
        return out

    def _render_base_court(self) -> np.ndarray:
        canvas = np.full((self.canvas_h, self.canvas_w, 3), (24, 28, 36), dtype=np.uint8)
        x0, y0 = self.margin_px, self.margin_px
        x1, y1 = x0 + self.court_w_px, y0 + self.court_h_px
        cv2.rectangle(canvas, (x0 - 45, y0 - 45), (x1 + 45, y1 + 45), (34, 58, 44), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (54, 108, 72), -1)

        for p_a, p_b in COURT_FLOOR_LINES_2D:
            if abs(p_a[1] - NET_Y_M) < 1e-3 and abs(p_b[1] - NET_Y_M) < 1e-3:
                continue
            uv, _ = court_xy_to_canvas_uv(
                np.array([p_a, p_b], dtype=np.float32), self.cm_per_px, self.margin_px
            )
            pt1 = (int(round(uv[0, 0])), int(round(uv[0, 1])))
            pt2 = (int(round(uv[1, 0])), int(round(uv[1, 1])))
            cv2.line(canvas, pt1, pt2, (235, 240, 235), thickness=4, lineType=cv2.LINE_AA)
        return canvas

    def render_bgr(
        self,
        live_points: Dict[str, Tuple[np.ndarray, bool]] | None = None,
        sqrt_norm: bool = True,
        out_wh: Optional[Tuple[int, int]] = None,
        trails: Dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        img = self._base_court_bgr.copy()
        density = self.compute_density(sqrt_norm=sqrt_norm)

        if float(density.max()) > 0.0:
            heat_u8 = np.clip(density * 236.0, 0, 236).astype(np.uint8)
            color_map = cv2.applyColorMap(heat_u8, self.colormap)
            alpha = np.clip(density * 0.88, 0.0, 0.88)[..., None].astype(np.float32)
            mask_active = density > 0.035
            if self.clip_to_court:
                mask_active = mask_active & self._court_mask
            blended = (
                (1.0 - alpha) * img.astype(np.float32) + alpha * color_map.astype(np.float32)
            ).astype(np.uint8)
            img[mask_active] = blended[mask_active]

        for p_a, p_b in COURT_FLOOR_LINES_2D:
            uv, _ = court_xy_to_canvas_uv(
                np.array([p_a, p_b], dtype=np.float32), self.cm_per_px, self.margin_px
            )
            pt1 = (int(round(uv[0, 0])), int(round(uv[0, 1])))
            pt2 = (int(round(uv[1, 0])), int(round(uv[1, 1])))
            if abs(p_a[1] - NET_Y_M) < 1e-3 and abs(p_b[1] - NET_Y_M) < 1e-3:
                for s in np.linspace(0.0, 1.0, 25)[:-1]:
                    xa = int(round(pt1[0] + s * (pt2[0] - pt1[0])))
                    xb = int(round(pt1[0] + (s + 0.028) * (pt2[0] - pt1[0])))
                    cv2.line(img, (xa, pt1[1]), (xb, pt2[1]), (120, 245, 255), 5, cv2.LINE_AA)
                cv2.circle(img, pt1, 8, (80, 220, 255), -1, cv2.LINE_AA)
                cv2.circle(img, pt2, 8, (80, 220, 255), -1, cv2.LINE_AA)
            else:
                cv2.line(img, pt1, pt2, (245, 248, 245), thickness=3, lineType=cv2.LINE_AA)

        if trails:
            trail_colors = {
                "P1": (245, 255, 245),   # crisp bright white-mint
                "P2": (255, 238, 175),   # crisp warm light gold
            }
            for label, seq in trails.items():
                if seq is None or len(seq) < 2:
                    continue
                uv, ok = court_xy_to_canvas_uv(seq, self.cm_per_px, self.margin_px)
                col = trail_colors.get(label, (245, 245, 245))
                n_pts = len(uv)
                for i in range(n_pts - 1):
                    if not (ok[i] and ok[i + 1]):
                        continue
                    p1 = (
                        int(np.clip(round(uv[i, 0]), 4, self.canvas_w - 4)),
                        int(np.clip(round(uv[i, 1]), 4, self.canvas_h - 4)),
                    )
                    p2 = (
                        int(np.clip(round(uv[i + 1, 0]), 4, self.canvas_w - 4)),
                        int(np.clip(round(uv[i + 1, 1]), 4, self.canvas_h - 4)),
                    )
                    frac = float(i + 1) / float(n_pts - 1)
                    thick = max(2, int(round(2.0 + 3.5 * frac)))
                    cv2.line(img, p1, p2, (20, 26, 32), thick + 3, cv2.LINE_AA)
                    cv2.line(img, p1, p2, col, thick, cv2.LINE_AA)

        if live_points:
            palette = {
                "P1": ((110, 255, 130), (20, 90, 30)),
                "P2": ((255, 210, 80), (90, 60, 15)),
            }
            for label, (xy, jumping) in live_points.items():
                if xy is None or not np.isfinite(xy).all():
                    continue
                uv, ok = court_xy_to_canvas_uv(xy, self.cm_per_px, self.margin_px)
                if not ok[0]:
                    continue
                cx = int(np.clip(round(uv[0, 0]), 8, self.canvas_w - 8))
                cy = int(np.clip(round(uv[0, 1]), 8, self.canvas_h - 8))
                fg, bg = palette.get(label, ((255, 255, 255), (40, 40, 40)))
                radius = 20 if jumping else 14
                if jumping:
                    cv2.circle(img, (cx, cy), radius + 9, (60, 220, 255), 3, cv2.LINE_AA)
                cv2.circle(img, (cx, cy), radius, bg, -1, cv2.LINE_AA)
                cv2.circle(img, (cx, cy), radius, fg, 3, cv2.LINE_AA)
                cv2.putText(
                    img, label, (cx - 11, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA
                )

        if out_wh is not None:
            img = cv2.resize(img, (int(out_wh[0]), int(out_wh[1])), interpolation=cv2.INTER_AREA)
        return img


CourtHeatmapAccumulator = CourtKDEHeatmap


def heatmap_cosine_similarity(density_a: np.ndarray, density_b: np.ndarray) -> float:
    a = np.asarray(density_a, dtype=np.float64).ravel()
    b = np.asarray(density_b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_zone_occupancy(xy_m: np.ndarray, is_near_half: bool) -> Dict[str, float]:
    pts = np.asarray(xy_m, dtype=np.float32).reshape(-1, 2)
    valid = np.isfinite(pts).all(axis=1)
    if not np.any(valid):
        return {"front_pct": 0.0, "mid_pct": 0.0, "rear_pct": 0.0}
    ys = pts[valid, 1]
    dist_from_net = (NET_Y_M - ys) if is_near_half else (ys - NET_Y_M)
    dist_from_net = np.maximum(dist_from_net, 0.0)
    n = float(len(dist_from_net))
    return {
        "front_pct": float(np.sum(dist_from_net < 2.10)) / n * 100.0,
        "mid_pct": float(np.sum((dist_from_net >= 2.10) & (dist_from_net < 4.50))) / n * 100.0,
        "rear_pct": float(np.sum(dist_from_net >= 4.50)) / n * 100.0,
    }
