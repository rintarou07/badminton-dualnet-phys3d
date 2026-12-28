"""Comprehensive unit & physics verification tests for H3D-Pro v2."""
from __future__ import annotations

import cv2
import numpy as np
import torch

from src.geometry.court_spec import COURT_KPT_3D, build_half_court_masks, compute_court_roi_box
from src.geometry.h3d_calibrator import (
    calibrate_h3d_from_median,
    segment_static_shots,
    validate_single_frame_court,
)
from src.geometry.jump_rectifier import rectify_shot_player_trajectory
from src.models.court_net import CourtNet
from src.models.foot_net import FootNet
from src.tracking.heatmap_gen import CourtHeatmapAccumulator, classify_active_play
from src.tracking.jersey_reid import JerseyReIDTracker, compute_jersey_hist
from src.utils.config import load_config
from src.utils.heatmap_ops import (
    PositiveWeightedMSELoss,
    decode_heatmaps_safe_5x5,
    generate_gaussian_heatmaps,
)


def _make_synthetic_pinhole(
    cam_pos: np.ndarray,
    look_at: np.ndarray = np.array([3.05, 6.70, 0.0]),
    img_w: int = 1280,
    img_h: int = 720,
    focal: float = 1600.0,
):
    """Build exact 3D->2D pinhole projection matrix P = K [R | t] looking at court."""
    z_axis = look_at - cam_pos
    z_axis = z_axis / np.linalg.norm(z_axis)
    world_up = np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(z_axis, world_up)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)  # points downward in image
    R = np.stack([x_axis, y_axis, z_axis], axis=0)
    t = -R @ cam_pos
    K = np.array([[focal, 0.0, img_w / 2.0], [0.0, focal, img_h / 2.0], [0.0, 0.0, 1.0]])

    def project(pts_3d: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(pts_3d).astype(np.float64)
        cam = (R @ arr.T).T + t[None, :]
        uv = (K @ cam.T).T
        return (uv[:, :2] / uv[:, 2:3]).astype(np.float32)

    return project


def test_models_cuda_shapes_and_loss():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    court_net = CourtNet(num_keypoints=11, pretrained=False).to(device)
    foot_net = FootNet(num_keypoints=4, pretrained=False).to(device)
    loss_fn = PositiveWeightedMSELoss(pos_alpha=25.0, no_court_fp_alpha=4.0)

    x_c = torch.randn(2, 3, 288, 512, device=device)
    y_c = court_net(x_c)
    assert y_c.shape == (2, 11, 72, 128)
    assert float(y_c.detach().min()) >= 0.0 and float(y_c.detach().max()) <= 1.0
    loss_c = loss_fn(y_c, torch.zeros_like(y_c), is_no_court=torch.tensor([False, True], device=device))
    loss_c.backward()
    assert torch.isfinite(loss_c)

    x_f = torch.randn(2, 3, 288, 384, device=device)
    y_f = foot_net(x_f)
    assert y_f.shape == (2, 4, 72, 96)
    assert float(y_f.detach().min()) >= 0.0 and float(y_f.detach().max()) <= 1.0
    loss_f = loss_fn(y_f, torch.zeros_like(y_f))
    loss_f.backward()
    assert torch.isfinite(loss_f)


def test_safe_local_5x5_subpixel_and_negative_safety():
    gt_xy = np.array([[123.4, 77.8], [312.7, 211.2]], dtype=np.float32)
    valid = np.array([True, True])
    hms = generate_gaussian_heatmaps(gt_xy, valid, hm_w=128, hm_h=72, src_w=512, src_h=288, sigma=2.5)
    pred_xy, confs, ok = decode_heatmaps_safe_5x5(hms, src_w=512, src_h=288, conf_thresh=0.35)
    assert np.all(ok)
    assert float(np.max(np.linalg.norm(pred_xy - gt_xy, axis=1))) < 0.25

    # Even if corrupted with negative values, centroid must stay safely bounded & finite
    corrupted = hms.copy()
    corrupted[:, :20, :20] = -0.5
    pred2, _, ok2 = decode_heatmaps_safe_5x5(corrupted, src_w=512, src_h=288, conf_thresh=0.35)
    assert np.all(ok2) and np.all(np.isfinite(pred2))


def test_h3d_exact_recovery_aperture_and_tiers():
    cfg = load_config()
    c_cfg = cfg["court_net"]

    # 1. Standard broadcast camera -> Exact Tier 1 recovery
    cam_true = np.array([3.10, -18.0, 8.50])
    proj = _make_synthetic_pinhole(cam_true, img_w=1280, img_h=720, focal=1500.0)
    kpts_11 = proj(COURT_KPT_3D)
    confs_11 = np.ones(11, dtype=np.float32) * 0.95

    h3d = calibrate_h3d_from_median(kpts_11, confs_11, 1280, 720, c_cfg)
    assert h3d is not None and h3d.tier == 1
    assert np.linalg.norm(h3d.C_xy - cam_true[:2]) < 0.05
    assert abs(h3d.h_c - cam_true[2]) < 0.05

    # Verify exact 3D forward <-> inverse roundtrip
    pt_3d = np.array([2.50, 5.80, 0.75])
    uv = h3d.project_3d_to_img(pt_3d)
    p_tilde = h3d.img_to_floor(uv)
    p_back = h3d.backproject_floor_at_z(p_tilde, 0.75)
    assert np.linalg.norm(p_back - pt_3d[:2]) < 0.02

    # 2. Aperture Problem test: slide net_top_center horizontally +10 px along tape
    kpts_ap = kpts_11.copy()
    kpts_ap[9, 0] += 10.0
    h3d_ap = calibrate_h3d_from_median(kpts_ap, confs_11, 1280, 720, c_cfg)
    assert h3d_ap is not None and h3d_ap.tier == 1
    assert np.linalg.norm(h3d_ap.C_xy - cam_true[:2]) < 0.35
    assert abs(h3d_ap.h_c - cam_true[2]) < 0.25

    # 3. Deep Telephoto Camera -> Automatic Tier 2 fallback (s_vec)
    cam_tele = np.array([3.05, -140.0, 45.0])
    proj_tele = _make_synthetic_pinhole(cam_tele, img_w=1280, img_h=720, focal=11000.0)
    kpts_tele = proj_tele(COURT_KPT_3D)
    h3d_t2 = calibrate_h3d_from_median(kpts_tele, confs_11, 1280, 720, c_cfg)
    assert h3d_t2 is not None and h3d_t2.tier == 2 and h3d_t2.s_vec is not None
    uv_t2 = proj_tele(np.array([[3.05, 6.0, 0.60]]))[0]
    p_back_t2 = h3d_t2.backproject_floor_at_z(h3d_t2.img_to_floor(uv_t2), 0.60)
    assert np.linalg.norm(p_back_t2 - np.array([3.05, 6.0])) < 0.06

    # 4. Missing net tops -> Clean Tier 3 fallback
    confs_no_net = confs_11.copy()
    confs_no_net[8:] = 0.0
    h3d_t3 = calibrate_h3d_from_median(kpts_11, confs_no_net, 1280, 720, c_cfg)
    assert h3d_t3 is not None and h3d_t3.tier == 3

    # 5. H3D-Adaptive Half-Court Mask test on low-angle camera (hc=5.5m)
    cam_low = np.array([3.05, -15.0, 5.50])
    proj_low = _make_synthetic_pinhole(cam_low, img_w=1280, img_h=720, focal=1300.0)
    h3d_low = calibrate_h3d_from_median(proj_low(COURT_KPT_3D), confs_11, 1280, 720, c_cfg)
    assert h3d_low is not None and h3d_low.tier == 1
    rb = compute_court_roi_box(h3d_low.floor_kpts_xy, 1280, 720)
    m4 = build_half_court_masks(h3d_low.H_img_to_court, rb, 384, 288, 96, 72, h3d_low, cfg["foot_net"])
    assert m4.shape == (4, 72, 96) and m4[0].sum() > 0 and m4[2].sum() > 0


def test_jump_physics_backward_smash_lunge_veto_and_tuck_exemption():
    cfg = load_config()
    fps = 30.0
    cam_true = np.array([3.05, -18.0, 7.50])
    proj = _make_synthetic_pinhole(cam_true, img_w=1280, img_h=720, focal=1500.0)
    kpts_11 = proj(COURT_KPT_3D)
    h3d = calibrate_h3d_from_median(kpts_11, np.ones(11, dtype=np.float32), 1280, 720, cfg["court_net"])
    assert h3d is not None and h3d.tier == 1

    n = 180  # 6 seconds at 30 FPS
    t = np.arange(n) / fps

    # --- Case A: Backward Jump Smash (running -2.0 m/s while jumping dt=0.50s, Hmax=0.31m) ---
    t0, t1 = 2.0, 2.5
    z_f = np.where((t >= t0) & (t <= t1), 0.5 * 9.81 * (t - t0) * (t1 - t), 0.0)
    x_true = np.full(n, 3.05)
    y_true = np.clip(5.2 - 1.5 * (t - 2.0), 1.5, 5.5)
    foot_3d = np.stack([x_true, y_true, z_f], axis=1)
    hip_3d = np.stack([x_true, y_true, z_f + 0.90], axis=1)
    foot_uv = proj(foot_3d)
    hip_uv = proj(hip_3d)

    res = rectify_shot_player_trajectory(
        "near", foot_uv, np.ones(n, dtype=bool), hip_uv, np.ones(n, dtype=bool),
        h3d, fps, cfg["jump_rectifier"], cfg["foot_net"], mode="h3d_pro",
    )
    assert len(res["jumps"]) == 1, f"Expected 1 backward jump smash, got {len(res['jumps'])}"
    ev = res["jumps"][0]
    assert 8.0 <= ev.g_eff <= 11.5 and ev.r2 > 0.90
    mid_err = float(np.linalg.norm(res["p_rect"][int(2.25 * fps)] - np.array([x_true[int(2.25 * fps)], y_true[int(2.25 * fps)]])))
    assert mid_err < 0.08, f"Rectified ground error too high: {mid_err:.3f}m"

    # --- Case B: Net-Crossing Jump Smash (near player jumps at Y=6.2m -> apparent crosses Y=6.70m) ---
    z_net = np.where((t >= 2.0) & (t <= 2.55), 0.5 * 9.81 * (t - 2.0) * (2.55 - t), 0.0)
    y_net = np.full(n, 6.20)
    f_uv_net = proj(np.stack([x_true, y_net, z_net], axis=1))
    h_uv_net = proj(np.stack([x_true, y_net, z_net + 0.90], axis=1))
    res_net = rectify_shot_player_trajectory(
        "near", f_uv_net, np.ones(n, dtype=bool), h_uv_net, np.ones(n, dtype=bool),
        h3d, fps, cfg["jump_rectifier"], cfg["foot_net"], mode="h3d_pro",
    )
    assert float(np.nanmax(res_net["p_raw"][:, 1])) > 6.70  # Raw 2D DID violate net!
    assert float(np.nanmax(res_net["p_rect"][:, 1])) <= 6.65  # H3D-Pro fixed 100%!

    # --- Case C: Deep Net Lunge & Retreat (Z=0, Y: 4.5 -> 6.1 -> 4.5, hip drops 0.90 -> 0.52m) ---
    lunge_env = np.where((t >= 2.0) & (t <= 2.5), np.sin(np.pi * (t - 2.0) / 0.5), 0.0)
    y_lunge = 4.5 + 1.4 * lunge_env
    z_hip_lunge = 0.90 - 0.38 * lunge_env
    f_uv_l = proj(np.stack([x_true, y_lunge, np.zeros(n)], axis=1))
    h_uv_l = proj(np.stack([x_true, y_lunge, z_hip_lunge], axis=1))
    res_l = rectify_shot_player_trajectory(
        "near", f_uv_l, np.ones(n, dtype=bool), h_uv_l, np.ones(n, dtype=bool),
        h3d, fps, cfg["jump_rectifier"], cfg["foot_net"], mode="h3d_pro",
    )
    assert len(res_l["jumps"]) == 0, f"Lunge false positive was NOT vetoed: {res_l['jumps']}"

    # --- Case D: Extreme Knee-Tuck Jump Smash (hip rises +0.42m, tucked foot rises +0.68m -> gamma > 0.55) ---
    z_hip_tuck = 0.90 + np.where((t >= 2.0) & (t <= 2.55), 0.5 * 9.81 * (t - 2.0) * (2.55 - t), 0.0)
    z_foot_tuck = np.where((t >= 2.0) & (t <= 2.55), 0.5 * 13.0 * (t - 2.0) * (2.55 - t), 0.0)
    f_uv_tk = proj(np.stack([x_true, np.full(n, 4.5), z_foot_tuck], axis=1))
    h_uv_tk = proj(np.stack([x_true, np.full(n, 4.5), z_hip_tuck], axis=1))
    res_tk = rectify_shot_player_trajectory(
        "near", f_uv_tk, np.ones(n, dtype=bool), h_uv_tk, np.ones(n, dtype=bool),
        h3d, fps, cfg["jump_rectifier"], cfg["foot_net"], mode="h3d_pro",
    )
    assert len(res_tk["jumps"]) == 1, "Extreme knee-tuck jump should be EXEMPTED by gamma >= 0.55!"

    # --- Case E: Tier 3 Pure 2D Fallback never crashes with NoneType ---
    confs_t3 = np.ones(11, dtype=np.float32)
    confs_t3[8:] = 0.0
    h3d_t3 = calibrate_h3d_from_median(kpts_11, confs_t3, 1280, 720, cfg["court_net"])
    res_t3 = rectify_shot_player_trajectory(
        "near", f_uv_net, np.ones(n, dtype=bool), h_uv_net, np.ones(n, dtype=bool),
        h3d_t3, fps, cfg["jump_rectifier"], cfg["foot_net"], mode="h3d_pro",
    )
    assert float(np.nanmax(res_t3["p_rect"][:, 1])) <= 6.65


def test_shot_segmenter_flash_immunity_and_reid_safety():
    cfg = load_config()
    # Build 20 static frames with a 1-frame bright flash at frame 10 -> must stay 1 shot!
    base_h = np.zeros((24, 24), dtype=np.float32)
    base_h[5, 10] = 1.0
    flash_h = np.zeros((24, 24), dtype=np.float32)
    flash_h[0, 0] = 1.0
    hists = [base_h] * 20
    hists[10] = flash_h
    k11 = np.zeros((11, 2), dtype=np.float32)
    shots = segment_static_shots([True] * 20, [k11] * 20, hists, 1280, 720, cfg["court_net"])
    assert len(shots) == 1, f"1-frame flash falsely split shot into {len(shots)}!"

    # Now make a persistent scene cut starting at frame 10 -> must split into 2 shots!
    hists_cut = [base_h] * 10 + [flash_h] * 10
    shots_cut = segment_static_shots([True] * 20, [k11] * 20, hists_cut, 1280, 720, cfg["court_net"])
    assert len(shots_cut) == 2

    # 3-layer Re-ID safety lock: identical white jerseys -> auto-swap disabled!
    white = np.full((32, 32, 3), 240, dtype=np.uint8)
    red = np.full((32, 32, 3), (20, 20, 220), dtype=np.uint8)
    blue = np.full((32, 32, 3), (220, 40, 20), dtype=np.uint8)

    reid_same = JerseyReIDTracker(cfg["reid"])
    st = reid_same.fit_reference([compute_jersey_hist(white)] * 10, [compute_jersey_hist(white)] * 10)
    assert (not reid_same.enabled) and "SIMILAR_JERSEY" in st

    reid_diff = JerseyReIDTracker(cfg["reid"])
    reid_diff.fit_reference([compute_jersey_hist(red)] * 10, [compute_jersey_hist(blue)] * 10)
    assert reid_diff.enabled
    swapped, _ = reid_diff.check_swap_consensus([compute_jersey_hist(blue)] * 10, [compute_jersey_hist(red)] * 10)
    assert swapped is True


def test_heatmap_and_active_play():
    cfg = load_config()
    acc = CourtHeatmapAccumulator(cfg["heatmap"])
    pts = np.array([[3.05, 3.0], [0.05, 13.35], [-0.40, 14.10], [6.50, -0.50]], dtype=np.float32)
    acc.add_points(pts)
    dens = acc.compute_density()
    assert float(dens[~acc._court_mask].max()) == 0.0, "Heatmap must never bleed outside the white court boundary!"
    assert float(dens[acc._court_mask].max()) > 0.99
    img = acc.render_bgr(out_wh=(405, 770))
    assert img.shape == (770, 405, 3)

    # Active-play >= 3.0s dead-time test
    fps = 30.0
    n = 150
    p_near = np.tile(np.array([3.05, 3.0], dtype=np.float32), (n, 1))
    p_far = np.tile(np.array([3.05, 10.0], dtype=np.float32), (n, 1))
    active = classify_active_play(p_near, p_far, np.ones(n, dtype=bool), fps, cfg["active_play"])
    assert not np.any(active)  # 5s stationary -> all Dead-Time
