"""Comprehensive Unit & GPU Integration Tests for H3D-Pro v2 Architecture."""

from __future__ import annotations

import numpy as np
import torch

from src.demo.dual_window_ui import LiveTelemetry, compose_dual_window_frame, draw_ar_3d_overlay
from src.geometry.court_spec import (
    COURT_FLIP_PERM,
    COURT_KEYPOINTS_3D,
    build_half_court_masks,
    compute_court_roi,
    crop_court_roi,
)
from src.geometry.h3d_calibrator import calibrate_h3d, estimate_frame_homography
from src.geometry.jump_rectifier import rectify_player_trajectory
from src.models.court_net import CourtNet
from src.models.foot_net import FootNet
from src.tracking.heatmap_gen import CourtKDEHeatmap, classify_active_play
from src.utils.heatmap_ops import (
    PositiveWeightedMSELoss,
    decode_heatmaps_local5x5,
    generate_gaussian_heatmaps,
    heatmap_to_image_uv,
    image_to_heatmap_uv,
)


def _make_synthetic_pinhole_projection(
    C_world: np.ndarray,
    look_at: np.ndarray,
    focal_px: float = 1400.0,
    img_wh=(1280, 720),
):
    """Build exact synthetic pinhole camera matrix P = K [R | t] to test H3D closed-form recovery."""
    forward = look_at - C_world
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    cam_down = np.cross(forward, right)  # image +v points downward

    R = np.stack([right, cam_down, forward], axis=0)
    t = -R @ C_world
    cx, cy = img_wh[0] * 0.5, img_wh[1] * 0.5
    K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    P = K @ np.hstack([R, t[:, None]])

    def project(pts_3d: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_3d, dtype=np.float64).reshape(-1, 3)
        hom = np.hstack([pts, np.ones((len(pts), 1))])
        uvw = hom @ P.T
        return (uvw[:, :2] / uvw[:, 2:3]).astype(np.float32)

    return project


def test_flip_equivariant_heatmap_encoding_and_decoding():
    img_wh = (512, 288)
    hm_wh = (128, 72)
    pt_orig = np.array([[173.4, 98.7]], dtype=np.float32)
    pt_hm = image_to_heatmap_uv(pt_orig, img_wh, hm_wh)
    pt_roundtrip = heatmap_to_image_uv(pt_hm, hm_wh, img_wh)
    assert np.allclose(pt_orig, pt_roundtrip, atol=1e-4)

    hm = generate_gaussian_heatmaps(hm_wh, pt_hm, sigma=2.5)
    dec_hm, conf = decode_heatmaps_local5x5(hm)
    dec_img = heatmap_to_image_uv(dec_hm, hm_wh, img_wh)
    assert conf[0] > 0.92
    assert np.linalg.norm(dec_img[0] - pt_orig[0]) < 0.25  # Sub-pixel precision < 0.25 px!

    # Verify COURT_FLIP_PERM is an involution (applying twice restores identity)
    perm = np.array(COURT_FLIP_PERM)
    assert np.array_equal(perm[perm], np.arange(11))


def test_h3d_tier1_exact_camera_recovery_and_tier2_telephoto():
    # Broadcast camera behind near baseline at C = (3.05m, -11.5m, 9.2m)
    C_true = np.array([3.05, -11.50, 9.20], dtype=np.float64)
    proj = _make_synthetic_pinhole_projection(C_true, np.array([3.05, 6.70, 0.50]), focal_px=1350.0)
    kps_11_uv = proj(COURT_KEYPOINTS_3D)
    confs = np.ones((11,), dtype=np.float32) * 0.95

    # Inject 4-pixel horizontal aperture slide on net_top_center (#9) -> Tier 1 must stay accurate!
    kps_perturbed = kps_11_uv.copy()
    kps_perturbed[9, 0] += 4.0

    hom = estimate_frame_homography(kps_perturbed, confs, img_wh=(1280, 720))
    assert hom.is_valid
    calib = calibrate_h3d(hom.H_court_to_img, kps_perturbed, confs)
    assert calib.tier == 1
    assert abs(float(calib.h_c) - 9.20) < 0.15
    assert np.linalg.norm(calib.C_xy - C_true[:2]) < 0.35

    # Verify 3D forward & inverse projection consistency on a jumping player at (2.1m, 5.8m, Z=0.68m)
    p3d = np.array([[2.10, 5.80, 0.68]], dtype=np.float32)
    uv_true = proj(p3d)
    uv_h3d, ok = calib.project_3d_to_image(p3d)
    assert ok[0] and np.linalg.norm(uv_h3d[0] - uv_true[0]) < 1.5

    p_tilde, _ = calib.image_to_ground(uv_true)
    # Without H3D, raw 2D falsely crosses the net (Y_tilde > 6.70m)!
    assert float(p_tilde[0, 1]) > 6.70
    p_rect = calib.rectify_ground_at_z(p_tilde, 0.68)
    assert np.linalg.norm(p_rect[0] - p3d[0, :2]) < 0.03  # < 3 cm error!

    # Extreme telephoto camera at 95m distance -> must cleanly drop to Tier 2 without exploding!
    C_tele = np.array([3.05, -85.0, 42.0], dtype=np.float64)
    proj_tele = _make_synthetic_pinhole_projection(C_tele, np.array([3.05, 6.70, 0.5]), focal_px=8500.0)
    kps_tele = proj_tele(COURT_KEYPOINTS_3D)
    hom_tele = estimate_frame_homography(kps_tele, confs, img_wh=(1280, 720))
    calib_tele = calibrate_h3d(hom_tele.H_court_to_img, kps_tele, confs)
    assert calib_tele.tier == 2


def test_backward_jump_smash_spotting_and_hip_rise_veto():
    fps = 30.0
    T = 180
    C_true = np.array([3.05, -11.0, 9.0], dtype=np.float64)
    proj = _make_synthetic_pinhole_projection(C_true, np.array([3.05, 6.70, 0.5]), focal_px=1350.0)
    kps_11 = proj(COURT_KEYPOINTS_3D)
    confs_11 = np.ones((11,), dtype=np.float32)
    hom = estimate_frame_homography(kps_11, confs_11, (1280, 720))
    calib = calibrate_h3d(hom.H_court_to_img, kps_11, confs_11)

    # Simulate Near player running BACKWARD (-2.6 m/s) during frames [40..54] while jumping (g=9.81)
    # AND performing a fast forward NET LUNGE + HIP DROP during frames [110..124]
    true_xy = np.zeros((T, 2), dtype=np.float32)
    true_z_foot = np.zeros((T,), dtype=np.float32)
    true_z_hip = np.full((T,), 0.92, dtype=np.float32)

    # Event 1 [40..54]: Continuous backward running jump smash!
    t0, t1 = 40, 54
    dur = (t1 - t0) / fps
    for t in range(T):
        dt = np.clip((t - t0) / fps, 0.0, dur)
        true_xy[t] = [2.80, 4.60 - 2.2 * dt]
    for t in range(t0, t1 + 1):
        dt = (t - t0) / fps
        z = 0.5 * 9.81 * dt * (dur - dt)
        true_z_foot[t] = z
        true_z_hip[t] = 0.92 + z

    # Event 2 [110..124]: Fast lunge deceleration with fake foot parallax bump BUT hip DROPS (-0.38m)!
    l0, l1 = 110, 124
    ldur = (l1 - l0) / fps
    for t in range(l0, l1 + 1):
        dt = (t - l0) / fps
        fake_bump = 0.5 * 8.8 * dt * (ldur - dt)
        true_xy[t] = [3.40, 5.10 + 1.4 * fake_bump]  # On ground, foot lunges & rebounds
        true_z_foot[t] = 0.0
        true_z_hip[t] = 0.92 - 0.38 * np.sin(np.pi * dt / ldur)  # Deep hip drop during lunge!

    foot_3d = np.column_stack([true_xy, true_z_foot])
    hip_3d = np.column_stack([true_xy, true_z_hip])
    foot_uv = proj(foot_3d)
    hip_uv = proj(hip_3d)

    res = rectify_player_trajectory(
        player="near",
        is_valid_frame=np.ones((T,), dtype=bool),
        shot_ids=np.zeros((T,), dtype=np.int32),
        calibrations_by_shot={0: calib},
        foot_uv=foot_uv,
        foot_conf=np.ones((T,), dtype=np.float32) * 0.9,
        hip_uv=hip_uv,
        hip_conf=np.ones((T,), dtype=np.float32) * 0.9,
        fps=fps,
        mode="h3d_pro_v2",
    )

    # Exactly 1 jump confirmed (the backward jump smash around frame 47); lunge at 117 VETOED!
    assert len(res.jumps) == 1
    jmp = res.jumps[0]
    assert abs(jmp.t_peak - 47) <= 2
    # Ground error during the jump reduced from >0.40m (raw 2D) to <0.05m!
    raw_jump_err = np.max(np.linalg.norm(res.raw_xy[t0 : t1 + 1] - true_xy[t0 : t1 + 1], axis=1))
    rect_jump_err = np.max(np.linalg.norm(res.rectified_xy[t0 : t1 + 1] - true_xy[t0 : t1 + 1], axis=1))
    assert raw_jump_err > 0.35
    assert rect_jump_err < 0.05


def test_models_cuda_fp16_and_dual_window_render():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cn = CourtNet(11, pretrained_backbone=False, use_coordconv=True).to(device)
    fn = FootNet(4, pretrained_backbone=False, use_coordconv=True).to(device)
    loss_fn = PositiveWeightedMSELoss()

    xc = torch.randn(2, 3, 288, 512, device=device)
    xf = torch.randn(2, 3, 288, 384, device=device)
    tc = torch.zeros(2, 11, 72, 128, device=device)
    tf = torch.zeros(2, 4, 72, 96, device=device)
    tc[:, 0, 20, 30] = 1.0
    tf[:, 0, 40, 45] = 1.0

    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        yc = cn(xc)
        yf = fn(xf)
        loss = loss_fn(yc, tc) + loss_fn(yf, tf)

    loss.backward()
    assert yc.shape == (2, 11, 72, 128)
    assert yf.shape == (2, 4, 72, 96)
    assert float(yc.detach().min()) >= 0.0 and float(yc.detach().max()) <= 1.0
    assert float(yf.detach().min()) >= 0.0 and float(yf.detach().max()) <= 1.0

    # Test Court-ROI, Half-Court Masks, KDE Heatmap, Active-Play filter, & Dual-Window 3D AR UI
    C_true = np.array([3.05, -11.0, 9.0], dtype=np.float64)
    proj = _make_synthetic_pinhole_projection(C_true, np.array([3.05, 6.70, 0.5]))
    kps_11 = proj(COURT_KEYPOINTS_3D)
    hom = estimate_frame_homography(kps_11, np.ones((11,), dtype=np.float32), (1280, 720))
    calib = calibrate_h3d(hom.H_court_to_img, kps_11, np.ones((11,), dtype=np.float32))
    roi = compute_court_roi(H_court_to_img=calib.H_court_to_img)
    dummy_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    roi_crop = crop_court_roi(dummy_img, roi)
    assert roi_crop.shape == (288, 384, 3)

    masks = build_half_court_masks(calib.H_img_to_court, roi)
    assert masks[0].shape == (72, 96)

    kde = CourtKDEHeatmap()
    kde.add_points(np.array([[3.05, 2.50], [2.10, 10.40]], dtype=np.float32))
    hm_bgr = kde.render_bgr(live_points={"P1": (np.array([3.05, 2.50]), True)})
    assert hm_bgr.shape == (1540, 810, 3)

    ar_bgr = draw_ar_3d_overlay(
        dummy_img,
        calib,
        True,
        np.array([3.05, 7.10]),
        np.array([3.05, 6.20]),
        0.58,
        True,
        np.array([3.05, 11.2]),
        np.array([3.05, 11.2]),
        0.0,
        False,
    )
    dual = compose_dual_window_frame(
        ar_bgr,
        hm_bgr,
        LiveTelemetry(120.0, 108.0, 84.0, 215.4, 198.2, 3.2, 2.7, 5, 3, 0.64),
    )
    assert dual.shape == (1080, 1920, 3)

    active = classify_active_play(
        np.array([0.2] * 120 + [3.5] * 60, dtype=np.float32),
        np.array([0.3] * 120 + [2.8] * 60, dtype=np.float32),
        np.ones((180,), dtype=bool),
        fps=30.0,
    )
    assert not active[50] and active[150]
