"""Gaussian heatmap generation, Positive-Weighted MSE loss, and Safe Local 5x5 decoding.

All spatial dimensions follow the global (W, H) convention for sizes and (u, v) = (x, y)
for 2D point coordinates. Tensor storage follows standard PyTorch/NumPy (..., H, W).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def image_to_heatmap_uv(
    uv_img: np.ndarray,
    img_wh: Tuple[int, int],
    hm_wh: Tuple[int, int],
) -> np.ndarray:
    """Convert pixel-center aligned image coordinates (u, v) to heatmap coordinates."""
    pts = np.asarray(uv_img, dtype=np.float32)
    w_img, h_img = float(img_wh[0]), float(img_wh[1])
    w_hm, h_hm = float(hm_wh[0]), float(hm_wh[1])
    scale = np.array([w_hm / w_img, h_hm / h_img], dtype=np.float32)
    return (pts + 0.5) * scale - 0.5


def heatmap_to_image_uv(
    uv_hm: np.ndarray,
    hm_wh: Tuple[int, int],
    img_wh: Tuple[int, int],
) -> np.ndarray:
    """Exact inverse of image_to_heatmap_uv (flip-equivariant, zero half-pixel bias)."""
    pts = np.asarray(uv_hm, dtype=np.float32)
    w_hm, h_hm = float(hm_wh[0]), float(hm_wh[1])
    w_img, h_img = float(img_wh[0]), float(img_wh[1])
    scale = np.array([w_img / w_hm, h_img / h_hm], dtype=np.float32)
    return (pts + 0.5) * scale - 0.5


def generate_gaussian_heatmaps(
    hm_wh_or_pts,
    points_or_valid=None,
    visibilities: np.ndarray | None = None,
    sigma: float = 2.5,
    *,
    hm_w: Optional[int] = None,
    hm_h: Optional[int] = None,
    src_w: Optional[int] = None,
    src_h: Optional[int] = None,
) -> np.ndarray:
    """Generate (K, H, W) float32 Gaussian target heatmaps in [0, 1].

    Supports both:
      1) `generate_gaussian_heatmaps((W_hm, H_hm), points_uv_hm, visibilities=vis, sigma=2.5)`
      2) `generate_gaussian_heatmaps(gt_xy_src, valid, hm_w=128, hm_h=72, src_w=512, src_h=288, sigma=2.5)`
    """
    if hm_w is not None and hm_h is not None:
        w_hm, h_hm = int(hm_w), int(hm_h)
        pts_src = np.asarray(hm_wh_or_pts, dtype=np.float32)
        if src_w is not None and src_h is not None:
            pts = image_to_heatmap_uv(pts_src, (int(src_w), int(src_h)), (w_hm, h_hm))
        else:
            pts = pts_src
        vis_arg = points_or_valid
    else:
        w_hm, h_hm = int(hm_wh_or_pts[0]), int(hm_wh_or_pts[1])
        pts = np.asarray(points_or_valid, dtype=np.float32)
        vis_arg = visibilities

    k = pts.shape[0]
    heatmaps = np.zeros((k, h_hm, w_hm), dtype=np.float32)
    vis = np.ones((k,), dtype=bool) if vis_arg is None else (np.asarray(vis_arg) > 0)

    xs = np.arange(w_hm, dtype=np.float32)[None, :]
    ys = np.arange(h_hm, dtype=np.float32)[:, None]
    denom = 2.0 * float(sigma) * float(sigma)

    for idx in range(k):
        if not vis[idx]:
            continue
        u, v = float(pts[idx, 0]), float(pts[idx, 1])
        if not (np.isfinite(u) and np.isfinite(v)):
            continue
        if u < -3.0 * sigma or u > w_hm - 1 + 3.0 * sigma:
            continue
        if v < -3.0 * sigma or v > h_hm - 1 + 3.0 * sigma:
            continue
        g = np.exp(-((xs - u) ** 2 + (ys - v) ** 2) / denom)
        g[g < 1e-4] = 0.0
        heatmaps[idx] = g

    return heatmaps


class PositiveWeightedMSELoss(nn.Module):
    """Positive-Weighted MSE Loss preventing zero-collapse on sparse keypoint heatmaps."""

    def __init__(
        self,
        pos_weight_alpha: float = 25.0,
        neg_false_peak_weight: float = 4.0,
        pos_thresh: float = 0.05,
        false_peak_thresh: float = 0.20,
        pos_alpha: Optional[float] = None,
        no_court_fp_alpha: Optional[float] = None,
    ) -> None:
        super().__init__()
        if pos_alpha is not None:
            pos_weight_alpha = float(pos_alpha)
        if no_court_fp_alpha is not None:
            neg_false_peak_weight = float(no_court_fp_alpha)
        self.pos_weight_alpha = float(pos_weight_alpha)
        self.neg_false_peak_weight = float(neg_false_peak_weight)
        self.pos_thresh = float(pos_thresh)
        self.false_peak_thresh = float(false_peak_thresh)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        channel_mask: torch.Tensor | None = None,
        is_no_court: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pos_weights = 1.0 + self.pos_weight_alpha * (target > self.pos_thresh).to(pred.dtype)

        if is_no_court is not None:
            nc = is_no_court.view(-1, 1, 1, 1).to(torch.bool)
            neg_weights = 1.0 + self.neg_false_peak_weight * (
                pred > self.false_peak_thresh
            ).to(pred.dtype)
            weights = torch.where(nc, neg_weights, pos_weights)
        else:
            ch_has_peak = target.amax(dim=(-2, -1), keepdim=True) > self.pos_thresh
            neg_weights = 1.0 + self.neg_false_peak_weight * (
                pred > self.false_peak_thresh
            ).to(pred.dtype)
            weights = torch.where(ch_has_peak, pos_weights, neg_weights)

        sq_err = weights * (pred - target) ** 2

        if channel_mask is not None:
            cm = channel_mask.to(pred.dtype).unsqueeze(-1).unsqueeze(-1)
            sq_err = sq_err * cm
            denom = (cm.sum() * pred.shape[-2] * pred.shape[-1]).clamp_min(1.0)
            return sq_err.sum() / denom

        return sq_err.mean()


def decode_heatmap_single_channel(
    hm: np.ndarray,
    spatial_mask: np.ndarray | None = None,
    use_subpixel: bool = True,
) -> Tuple[float, float, float]:
    """Decode one (H, W) heatmap using Safe Local 5x5 Weighted Average (non-negative weights)."""
    arr = np.asarray(hm, dtype=np.float32)
    if spatial_mask is not None:
        arr = np.where(np.asarray(spatial_mask) > 0, arr, 0.0)

    h, w = arr.shape
    flat_idx = int(np.argmax(arr))
    j_star, i_star = divmod(flat_idx, w)
    c_max = float(arr[j_star, i_star])

    if c_max <= 1e-7 or not use_subpixel:
        return float(i_star), float(j_star), max(c_max, 0.0)

    j0, j1 = max(0, j_star - 2), min(h, j_star + 3)
    i0, i1 = max(0, i_star - 2), min(w, i_star + 3)
    patch = np.maximum(arr[j0:j1, i0:i1], 0.0)

    # First check clean 3x3 DARK log-quadratic refinement if all 4 axial neighbors are strictly positive;
    # otherwise fall back to sharpened Safe Local 5x5 Weighted Average (both strictly clamped to 5x5).
    if 1 <= j_star <= h - 2 and 1 <= i_star <= w - 2:
        nb = arr[j_star - 1 : j_star + 2, i_star - 1 : i_star + 2]
        if float(nb.min()) > 0.05 * c_max:
            ln = np.log(np.maximum(nb, 1e-7))
            dxx = float(ln[1, 2] - 2.0 * ln[1, 1] + ln[1, 0])
            dyy = float(ln[2, 1] - 2.0 * ln[1, 1] + ln[0, 1])
            dx = float(0.5 * (ln[1, 2] - ln[1, 0]))
            dy = float(0.5 * (ln[2, 1] - ln[0, 1]))
            du = float(np.clip(-dx / dxx, -0.75, 0.75)) if dxx < -1e-5 else 0.0
            dv = float(np.clip(-dy / dyy, -0.75, 0.75)) if dyy < -1e-5 else 0.0
            return float(i_star) + du, float(j_star) + dv, c_max

    weights = np.maximum(patch - 0.25 * c_max, 0.0) ** 2
    w_sum = float(weights.sum())
    if w_sum <= 1e-8 or not np.isfinite(w_sum):
        return float(i_star), float(j_star), c_max

    is_grid = np.arange(i0, i1, dtype=np.float32)[None, :]
    js_grid = np.arange(j0, j1, dtype=np.float32)[:, None]
    u_sub = float((weights * is_grid).sum() / w_sum)
    v_sub = float((weights * js_grid).sum() / w_sum)
    return u_sub, v_sub, c_max


def decode_heatmaps_local5x5(
    heatmaps: np.ndarray | torch.Tensor,
    spatial_masks: np.ndarray | None = None,
    use_subpixel: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode (K, H, W) heatmaps into heatmap-space sub-pixel (u, v) and peak confidences."""
    if isinstance(heatmaps, torch.Tensor):
        hm_np = heatmaps.detach().cpu().float().numpy()
    else:
        hm_np = np.asarray(heatmaps, dtype=np.float32)

    k = hm_np.shape[0]
    coords = np.zeros((k, 2), dtype=np.float32)
    confs = np.zeros((k,), dtype=np.float32)

    for c in range(k):
        mask_c = spatial_masks[c] if spatial_masks is not None else None
        u, v, conf = decode_heatmap_single_channel(
            hm_np[c], spatial_mask=mask_c, use_subpixel=use_subpixel
        )
        coords[c, 0] = u
        coords[c, 1] = v
        confs[c] = conf

    return coords, confs


def decode_heatmaps_safe_5x5(
    heatmaps: np.ndarray | torch.Tensor,
    src_w: int,
    src_h: int,
    conf_thresh: float = 0.35,
    spatial_masks: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode (K, H_hm, W_hm) heatmaps directly into (src_w, src_h) coordinates + validity mask."""
    if isinstance(heatmaps, torch.Tensor):
        h_hm, w_hm = int(heatmaps.shape[-2]), int(heatmaps.shape[-1])
    else:
        h_hm, w_hm = int(heatmaps.shape[-2]), int(heatmaps.shape[-1])
    uv_hm, confs = decode_heatmaps_local5x5(heatmaps, spatial_masks=spatial_masks, use_subpixel=True)
    uv_src = heatmap_to_image_uv(uv_hm, (w_hm, h_hm), (int(src_w), int(src_h)))
    ok = (confs >= float(conf_thresh)) & np.isfinite(uv_src).all(axis=1)
    return uv_src, confs, ok
