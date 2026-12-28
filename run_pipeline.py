"""End-to-End 4-Tier Pipeline Runner & Interactive Web/Video Demo Generator.

Executes all 4 tiers of H3D-Pro v2 on a 10-minute match video:
  - Tier 1: CourtNet FP16 + Broadcast Cut Filter + Shot-Level Median + Guarded Line Snapping + 3-Tier H3D
  - Tier 2: Landscape Court-ROI (384x288) + FootNet 4-Channel FP16 + Half-Court & Hip Masks + Safe 5x5
  - Tier 3: Savitzky-Golay Detrending + Gravity Parabola + Hip-Rise Veto + Newton/H3D Rectification + Re-ID
  - Tier 4: 2D Gaussian KDE Heatmaps (Active-Rally & Full 10-Min & Raw-2D) + <2-min Dual-Window 3D AR MP4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm
import yaml

from src.demo.dual_window_ui import export_demo_video
from src.geometry.court_spec import (
    CourtROI,
    NET_Y_M,
    build_half_court_masks,
    build_hip_above_foot_mask,
    compute_court_roi,
    crop_court_roi,
)
from src.geometry.h3d_calibrator import (
    H3DCalibration,
    ShotTracker,
    calibrate_h3d,
    estimate_frame_homography,
    guarded_line_snapping,
)
from src.geometry.jump_rectifier import rectify_player_trajectory
from src.models.court_net import CourtNet
from src.models.foot_net import FootNet
from src.tracking.heatmap_gen import (
    CourtKDEHeatmap,
    classify_active_play,
    compute_zone_occupancy,
    heatmap_cosine_similarity,
)
from src.tracking.jersey_reid import H3DJerseyReID, rotate_court_180
from src.utils.heatmap_ops import decode_heatmap_single_channel, decode_heatmaps_local5x5, heatmap_to_image_uv
from src.utils.video_io import VideoReader

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _load_saved_calibrations(calib_json_path: Path) -> Dict[int, H3DCalibration]:
    raw = json.loads(calib_json_path.read_text(encoding="utf-8"))
    calibs: Dict[int, H3DCalibration] = {}
    for k, v in raw.items():
        calibs[int(k)] = H3DCalibration(
            tier=int(v["tier"]),
            H_court_to_img=np.asarray(v["H_court_to_img"], dtype=np.float64),
            H_img_to_court=np.asarray(v["H_img_to_court"], dtype=np.float64),
            C_xy=np.asarray(v["C_xy"], dtype=np.float64) if v.get("C_xy") is not None else None,
            h_c=float(v["h_c"]) if v.get("h_c") is not None else None,
            s_vec=np.asarray(v["s_vec"], dtype=np.float64) if v.get("s_vec") is not None else None,
            snapped_lines=bool(v.get("snapped_lines", False)),
        )
    return calibs


def run_full_pipeline(
    video_path: Path,
    court_ckpt_path: Path,
    foot_ckpt_path: Path,
    out_dir: Path,
    cfg: dict,
    export_mp4: bool = False,
    max_frames: Optional[int] = None,
    demo_duration_sec: float = 105.0,
    active_only_heatmap: bool = True,
    from_tracks: bool = False,
) -> dict:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_start = time.perf_counter()

    if from_tracks:
        tracks_p = out_dir / "tracks.npz"
        calibs_p = out_dir / "shot_calibrations.json"
        if not tracks_p.exists() or not calibs_p.exists():
            raise FileNotFoundError(f"--from-tracks requires {tracks_p} and {calibs_p}")
        tr = np.load(tracks_p)
        fps = float(tr["fps"][0])
        w_full, h_full = int(tr["img_wh"][0]), int(tr["img_wh"][1])
        is_valid_frame = tr["is_valid_frame"].astype(bool)
        shot_ids = tr["shot_ids"].astype(np.int32)
        is_switched = tr["is_switched"].astype(bool)
        near_foot_uv = tr["near_foot_uv"].astype(np.float32)
        near_foot_conf = tr["near_foot_conf"].astype(np.float32)
        near_hip_uv = tr["near_hip_uv"].astype(np.float32)
        near_hip_conf = tr["near_hip_conf"].astype(np.float32)
        far_foot_uv = tr["far_foot_uv"].astype(np.float32)
        far_foot_conf = tr["far_foot_conf"].astype(np.float32)
        far_hip_uv = tr["far_hip_uv"].astype(np.float32)
        far_hip_conf = tr["far_hip_conf"].astype(np.float32)
        T = len(is_valid_frame)
        calibrations_by_shot = _load_saved_calibrations(calibs_p)
        rois_by_shot: Dict[int, CourtROI] = {}
        reid_keyframes: Dict[int, np.ndarray] = {}
        prev_summary_p = out_dir / "pipeline_summary.json"
        prev_fps_val = (
            float(json.loads(prev_summary_p.read_text(encoding="utf-8")).get("processing_fps_rtx4060", 0.0))
            if prev_summary_p.exists()
            else 0.0
        )
    else:
        prev_fps_val = 0.0
        # Load CourtNet & FootNet
        c_ckpt = torch.load(court_ckpt_path, map_location=device, weights_only=False)
        court_net = CourtNet(11, pretrained_backbone=False, use_coordconv=c_ckpt.get("use_coordconv", True)).to(device)
        court_net.load_state_dict(c_ckpt["model_state_dict"])
        court_net.eval()

        f_ckpt = torch.load(foot_ckpt_path, map_location=device, weights_only=False)
        foot_net = FootNet(4, pretrained_backbone=False, use_coordconv=f_ckpt.get("use_coordconv", True)).to(device)
        foot_net.load_state_dict(f_ckpt["model_state_dict"])
        foot_net.eval()

        c_cfg = cfg["court_net"]
        r_cfg = cfg["court_roi"]
        f_cfg = cfg["foot_net"]
        h_cfg = cfg["h3d"]
        s_cfg = cfg["shot_tracker"]

        # Pass 1: CourtNet + ShotTracker + Shot-Level Median H3D Calibration
        with VideoReader(video_path) as reader:
            fps = reader.fps
            w_full, h_full = reader.width, reader.height
            T = min(reader.frame_count, max_frames) if max_frames else reader.frame_count

            is_valid_frame = np.zeros((T,), dtype=bool)
            shot_ids = np.zeros((T,), dtype=np.int32)
            shot_tracker = ShotTracker(
                img_wh=(w_full, h_full),
                norm_wh=tuple(c_cfg["input_size_wh"]),
                tau_court=float(c_cfg["tau_court"]),
                tau_net=float(c_cfg["tau_net"]),
                invalid_streak_reset=int(s_cfg["invalid_streak_reset"]),
                corner_shift_px=float(s_cfg["corner_shift_px"]),
                shift_streak_reset=int(s_cfg["shift_streak_reset"]),
                hsv_corr_cut_thresh=float(s_cfg["hsv_corr_cut_thresh"]),
                max_bg_samples=int(cfg["line_snapping"]["median_bg_sample_frames"]),
            )

            shot_medians: Dict[int, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
            reid_keyframes = {}

            prev_sid = 0
            c_wh = tuple(c_cfg["input_size_wh"])
            c_hm_wh = tuple(c_cfg["heatmap_size_wh"])
            batch_sz = 32
            batch_ts: List[int] = []
            batch_frames: List[np.ndarray] = []
            batch_tensors: List[np.ndarray] = []

            def _flush_court_batch() -> None:
                nonlocal prev_sid
                if not batch_tensors:
                    return
                inp_b = torch.from_numpy(np.stack(batch_tensors, axis=0)).to(device, non_blocking=True)
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    hms = court_net(inp_b).cpu().float().numpy()
                for bi, t_i in enumerate(batch_ts):
                    frame_i = batch_frames[bi]
                    uv_hm, confs = decode_heatmaps_local5x5(hms[bi])
                    kps_full = heatmap_to_image_uv(uv_hm, c_hm_wh, (w_full, h_full))
                    hom = estimate_frame_homography(
                        kps_full,
                        confs,
                        img_wh=(w_full, h_full),
                        norm_wh=c_wh,
                        tau_court=float(c_cfg["tau_court"]),
                        min_ground_points=int(c_cfg["min_ground_points"]),
                        ransac_thresh_px=float(c_cfg["ransac_thresh_px"]),
                        max_reproj_err_px=float(c_cfg["max_reproj_err_px"]),
                    )
                    sid, _ = shot_tracker.update(frame_i, kps_full, confs, hom)
                    is_valid_frame[t_i] = hom.is_valid
                    shot_ids[t_i] = sid
                    prev_sid = sid
                    if hom.is_valid and (t_i % 15 == 0):
                        reid_keyframes[t_i] = frame_i.copy()
                batch_ts.clear()
                batch_frames.clear()
                batch_tensors.clear()

            for t, frame_bgr in tqdm(reader, total=T, desc="[Pass 1/2] CourtNet & Shot Grouping"):
                if t >= T:
                    break
                c_in = cv2.resize(frame_bgr, c_wh, interpolation=cv2.INTER_LINEAR)
                rgb = (cv2.cvtColor(c_in, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
                batch_ts.append(t)
                batch_frames.append(frame_bgr)
                batch_tensors.append(rgb.transpose(2, 0, 1))
                if len(batch_tensors) >= batch_sz:
                    _flush_court_batch()
            _flush_court_batch()

            shot_medians.update(shot_tracker.completed_shots)
            if len(shot_tracker.kps_buffer) > 0:
                shot_medians[shot_tracker.shot_id] = (
                    *shot_tracker.get_shot_median_keypoints(),
                    shot_tracker.get_temporal_median_background(),
                )

        # Build Shot-Level H3D Calibrations, Court-ROIs, and Homography Half-Court Masks
        calibrations_by_shot = {}
        rois_by_shot = {}
        masks_by_shot: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        for sid, (med_kps, med_confs, med_bg) in shot_medians.items():
            hom_med = estimate_frame_homography(
                med_kps,
                med_confs,
                img_wh=(w_full, h_full),
                norm_wh=tuple(c_cfg["input_size_wh"]),
                tau_court=float(c_cfg["tau_court"]),
            )
            if not hom_med.is_valid or hom_med.H_court_to_img is None:
                continue

            H_use = hom_med.H_court_to_img
            kps_use = med_kps
            did_snap = False
            if cfg["line_snapping"]["enabled"] and med_bg is not None:
                kps_use, H_use, did_snap = guarded_line_snapping(
                    med_bg,
                    med_kps,
                    med_confs,
                    H_use,
                    norm_wh=tuple(c_cfg["input_size_wh"]),
                    search_half_width_px=int(cfg["line_snapping"]["search_half_width_px"]),
                    max_corner_shift_1080p_px=float(cfg["line_snapping"]["max_corner_shift_1080p_px"]),
                )

            calib = calibrate_h3d(
                H_use,
                kps_use,
                med_confs,
                tau_net=float(c_cfg["tau_net"]),
                omega_post=float(h_cfg["omega_post"]),
                omega_center=float(h_cfg["omega_center"]),
                min_net_proj_y_m=float(h_cfg["min_net_proj_y_m"]),
                cx_bounds=tuple(h_cfg["cx_bounds_m"]),
                cy_bounds=tuple(h_cfg["cy_bounds_m"]),
                hc_bounds=tuple(h_cfg["hc_bounds_m"]),
                max_hc_lr_rel_diff=float(h_cfg["max_hc_lr_rel_diff"]),
                min_convergence_deg=float(h_cfg["min_convergence_deg"]),
                snapped_lines=did_snap,
            )
            roi = compute_court_roi(
                H_court_to_img=calib.H_court_to_img,
                margin_left=float(r_cfg["margin_left"]),
                margin_right=float(r_cfg["margin_right"]),
                margin_bottom=float(r_cfg["margin_bottom"]),
                margin_top=float(r_cfg["margin_top"]),
                dst_wh=tuple(r_cfg["input_size_wh"]),
            )
            hc_masks = build_half_court_masks(
                calib.H_img_to_court,
                roi,
                hm_wh=tuple(r_cfg["heatmap_size_wh"]),
                h3d=calib,
                foot_cfg=f_cfg,
                near_foot_max_y_m=float(f_cfg["near_foot_max_y_m"]),
                far_foot_min_y_m=float(f_cfg["far_foot_min_y_m"]),
            )
            calibrations_by_shot[sid] = calib
            rois_by_shot[sid] = roi
            masks_by_shot[sid] = hc_masks

        # Pass 2: FootNet Inference on Landscape Court-ROI (384x288) with Half-Court & Hip Spatial Masks
        near_foot_uv = np.full((T, 2), np.nan, dtype=np.float32)
        near_foot_conf = np.zeros((T,), dtype=np.float32)
        near_hip_uv = np.full((T, 2), np.nan, dtype=np.float32)
        near_hip_conf = np.zeros((T,), dtype=np.float32)

        far_foot_uv = np.full((T, 2), np.nan, dtype=np.float32)
        far_foot_conf = np.zeros((T,), dtype=np.float32)
        far_hip_uv = np.full((T, 2), np.nan, dtype=np.float32)
        far_hip_conf = np.zeros((T,), dtype=np.float32)

        roi_wh = tuple(r_cfg["input_size_wh"])
        hm_wh = tuple(r_cfg["heatmap_size_wh"])
        tau_foot = float(f_cfg["tau_foot"])

        with VideoReader(video_path) as reader:
            f_batch_ts: List[int] = []
            f_batch_sids: List[int] = []
            f_batch_tensors: List[np.ndarray] = []

            def _flush_foot_batch() -> None:
                if not f_batch_tensors:
                    return
                inp_b = torch.from_numpy(np.stack(f_batch_tensors, axis=0)).to(device, non_blocking=True)
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    hm4_b = foot_net(inp_b).cpu().float().numpy()
                for bi, t_i in enumerate(f_batch_ts):
                    sid_i = f_batch_sids[bi]
                    roi = rois_by_shot[sid_i]
                    nf_mask, nh_rel_mask, ff_mask, fh_rel_mask = masks_by_shot[sid_i]
                    hm4 = hm4_b[bi]

                    nf_u, nf_v, nf_c = decode_heatmap_single_channel(hm4[0], spatial_mask=nf_mask)
                    ff_u, ff_v, ff_c = decode_heatmap_single_channel(hm4[2], spatial_mask=ff_mask)

                    # Mutual-Exclusion Non-Overlap Guard: Near player cannot stand on top of Far player behind the net!
                    if nf_c >= tau_foot and ff_c >= tau_foot:
                        cal_i = calibrations_by_shot[sid_i]
                        cand_full = roi.roi_to_full_uv(
                            heatmap_to_image_uv(np.array([[nf_u, nf_v], [ff_u, ff_v]], dtype=np.float32), hm_wh, roi_wh)
                        )
                        cand_g, ok_cg = cal_i.image_to_ground(cand_full)
                        if ok_cg[0] and ok_cg[1]:
                            dist_nf_ff = float(np.linalg.norm(cand_g[0] - cand_g[1]))
                            if float(cand_g[0, 1]) > NET_Y_M and dist_nf_ff < 1.10:
                                yy_m, xx_m = np.ogrid[: hm_wh[1], : hm_wh[0]]
                                excl = ((xx_m - ff_u) ** 2 + (yy_m - ff_v) ** 2) > (6.5 ** 2)
                                nf_u2, nf_v2, nf_c2 = decode_heatmap_single_channel(
                                    hm4[0], spatial_mask=((nf_mask > 0.5) & excl)
                                )
                                if nf_c2 >= 0.18:
                                    nf_u, nf_v, nf_c = nf_u2, nf_v2, nf_c2

                    nh_mask = (
                        build_hip_above_foot_mask((nf_u, nf_v), hm_wh=hm_wh, is_near=True)
                        if nf_c >= tau_foot
                        else nh_rel_mask
                    )
                    fh_mask = (
                        build_hip_above_foot_mask((ff_u, ff_v), hm_wh=hm_wh, is_near=False)
                        if ff_c >= tau_foot
                        else fh_rel_mask
                    )
                    nh_u, nh_v, nh_c = decode_heatmap_single_channel(hm4[1], spatial_mask=nh_mask)
                    fh_u, fh_v, fh_c = decode_heatmap_single_channel(hm4[3], spatial_mask=fh_mask)

                    pts_hm = np.array([[nf_u, nf_v], [nh_u, nh_v], [ff_u, ff_v], [fh_u, fh_v]], dtype=np.float32)
                    pts_roi = heatmap_to_image_uv(pts_hm, hm_wh, roi_wh)
                    pts_full = roi.roi_to_full_uv(pts_roi)

                    near_foot_uv[t_i], near_foot_conf[t_i] = pts_full[0], nf_c
                    near_hip_uv[t_i], near_hip_conf[t_i] = pts_full[1], nh_c
                    far_foot_uv[t_i], far_foot_conf[t_i] = pts_full[2], ff_c
                    far_hip_uv[t_i], far_hip_conf[t_i] = pts_full[3], fh_c
                f_batch_ts.clear()
                f_batch_sids.clear()
                f_batch_tensors.clear()

            for t, frame_bgr in tqdm(reader, total=T, desc="[Pass 2/2] FootNet on Court-ROI"):
                if t >= T:
                    break
                if not is_valid_frame[t]:
                    continue
                sid = int(shot_ids[t])
                if sid not in calibrations_by_shot:
                    is_valid_frame[t] = False
                    continue

                roi = rois_by_shot[sid]
                roi_bgr = crop_court_roi(frame_bgr, roi)
                rgb = (cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
                f_batch_ts.append(t)
                f_batch_sids.append(sid)
                f_batch_tensors.append(rgb.transpose(2, 0, 1))
                if len(f_batch_tensors) >= 32:
                    _flush_foot_batch()
            _flush_foot_batch()

    # Tier 3: Gravity Parabola + Hip-Rise Veto + Newton/H3D Role-Separated Rectification
    near_res = rectify_player_trajectory(
        player="near",
        is_valid_frame=is_valid_frame,
        shot_ids=shot_ids,
        calibrations_by_shot=calibrations_by_shot,
        foot_uv=near_foot_uv,
        foot_conf=near_foot_conf,
        hip_uv=near_hip_uv,
        hip_conf=near_hip_conf,
        fps=fps,
        mode="h3d_pro_v2",
        cfg=cfg,
    )
    far_res = rectify_player_trajectory(
        player="far",
        is_valid_frame=is_valid_frame,
        shot_ids=shot_ids,
        calibrations_by_shot=calibrations_by_shot,
        foot_uv=far_foot_uv,
        foot_conf=far_foot_conf,
        hip_uv=far_hip_uv,
        hip_conf=far_hip_conf,
        fps=fps,
        mode="h3d_pro_v2",
        cfg=cfg,
    )

    # Tier 3.4: H3D-Guided Jersey Re-ID & Active-Play (>= 3.0s) classification
    if not from_tracks:
        reid = H3DJerseyReID(init_sample_target=int(cfg["tracking_and_heatmap"]["reid_init_frames"]))
        is_switched, switch_segments = reid.fit_and_track(
            sampled_frames_bgr=reid_keyframes,
            is_valid_frame=is_valid_frame,
            near_xy=near_res.rectified_xy,
            far_xy=far_res.rectified_xy,
            shot_ids=shot_ids,
            calibrations_by_shot=calibrations_by_shot,
            near_hip_uv=near_hip_uv,
            far_hip_uv=far_hip_uv,
            fps=fps,
        )
    is_active_play = classify_active_play(
        near_res.speed_mps,
        far_res.speed_mps,
        is_valid_frame,
        fps=fps,
        speed_each_thresh=float(cfg["tracking_and_heatmap"]["dead_time_speed_each_mps"]),
        speed_avg_thresh=float(cfg["tracking_and_heatmap"]["dead_time_speed_avg_mps"]),
        min_dead_duration_sec=float(cfg["tracking_and_heatmap"]["dead_time_min_duration_sec"]),
    )

    elapsed_wall = time.perf_counter() - t_start
    effective_fps = prev_fps_val if (from_tracks and prev_fps_val > 0.0) else (float(T) / max(elapsed_wall, 1e-3))

    # Tier 4: Build Full 10-Min, Active-Rally, and Raw-2D KDE Heatmaps (strictly inside court) + Analytics Summary
    hm_cfg = cfg.get("heatmap", {})
    kde_active_h3d = CourtKDEHeatmap(hm_cfg)
    kde_full_h3d = CourtKDEHeatmap(hm_cfg)
    kde_active_raw = CourtKDEHeatmap(hm_cfg)

    p1_canonical_pts: List[np.ndarray] = []
    p2_canonical_pts: List[np.ndarray] = []

    for t in range(T):
        if not is_valid_frame[t]:
            continue
        n_xy = near_res.rectified_xy[t]
        f_xy = far_res.rectified_xy[t]
        kde_full_h3d.add_points(np.stack([n_xy, f_xy], axis=0))
        if is_active_play[t]:
            kde_active_h3d.add_points(np.stack([n_xy, f_xy], axis=0))
            kde_active_raw.add_points(np.stack([near_res.raw_xy[t], far_res.raw_xy[t]], axis=0))

            if is_switched[t]:
                p1_canonical_pts.append(rotate_court_180(f_xy))
                p2_canonical_pts.append(rotate_court_180(n_xy))
            else:
                p1_canonical_pts.append(n_xy)
                p2_canonical_pts.append(f_xy)

    cv2.imwrite(str(out_dir / "heatmap_active_h3d.png"), kde_active_h3d.render_bgr())
    cv2.imwrite(str(out_dir / "heatmap_full_10min_h3d.png"), kde_full_h3d.render_bgr())
    cv2.imwrite(str(out_dir / "heatmap_active_raw2d.png"), kde_active_raw.render_bgr())

    cos_sim = heatmap_cosine_similarity(
        kde_active_h3d.compute_density(), kde_active_raw.compute_density()
    )

    def _calc_dist(xy_arr: np.ndarray) -> float:
        valid = np.isfinite(xy_arr).all(axis=1) & is_valid_frame
        idx_v = np.where(valid)[0]
        if len(idx_v) < 2:
            return 0.0
        steps = np.linalg.norm(np.diff(xy_arr[idx_v], axis=0), axis=1)
        same_shot = shot_ids[idx_v[1:]] == shot_ids[idx_v[:-1]]
        consec = np.diff(idx_v) <= 2
        # Suppress sub-frame micro-jitter (< 2.5cm/frame) and impossible teleports (> 0.45m/frame ~ 13.5m/s)
        clean = same_shot & consec & (steps >= 0.025) & (steps < 0.45)
        return float(np.sum(steps[clean]))

    raw_near_valid = near_res.raw_xy[np.isfinite(near_res.raw_xy).all(axis=1)]
    rect_near_valid = near_res.rectified_xy[np.isfinite(near_res.rectified_xy).all(axis=1)]
    raw_cross_rate = (
        float(np.mean(raw_near_valid[:, 1] > NET_Y_M) * 100.0) if len(raw_near_valid) else 0.0
    )
    rect_cross_rate = (
        float(np.mean(rect_near_valid[:, 1] > NET_Y_M) * 100.0) if len(rect_near_valid) else 0.0
    )

    all_jumps = near_res.jumps + far_res.jumps
    jump_heights = [j.h_max_m for j in all_jumps]

    p1_arr = np.array(p1_canonical_pts, dtype=np.float32) if p1_canonical_pts else np.zeros((0, 2))
    p2_arr = np.array(p2_canonical_pts, dtype=np.float32) if p2_canonical_pts else np.zeros((0, 2))

    tier_counts = {1: 0, 2: 0, 3: 0}
    for t in range(T):
        if is_valid_frame[t] and int(shot_ids[t]) in calibrations_by_shot:
            tier_counts[calibrations_by_shot[int(shot_ids[t])].tier] += 1
    n_val_f = max(int(is_valid_frame.sum()), 1)

    summary = {
        "video_path": str(video_path),
        "total_frames": int(T),
        "fps": round(fps, 3),
        "processing_fps_rtx4060": round(effective_fps, 2),
        "valid_court_frames": int(is_valid_frame.sum()),
        "active_rally_frames": int(is_active_play.sum()),
        "h3d_tier_percentages": {
            "tier1_finite_pct": round(tier_counts[1] / n_val_f * 100.0, 2),
            "tier2_telephoto_pct": round(tier_counts[2] / n_val_f * 100.0, 2),
            "tier3_2d_pct": round(tier_counts[3] / n_val_f * 100.0, 2),
        },
        "near_distance_m": round(_calc_dist(near_res.rectified_xy), 2),
        "far_distance_m": round(_calc_dist(far_res.rectified_xy), 2),
        "near_jumps": len(near_res.jumps),
        "far_jumps": len(far_res.jumps),
        "total_jumps": len(all_jumps),
        "avg_jump_height_m": round(float(np.mean(jump_heights)), 3) if jump_heights else 0.0,
        "max_jump_height_m": round(float(np.max(jump_heights)), 3) if jump_heights else 0.0,
        "raw_2d_cross_net_violation_pct": round(raw_cross_rate, 3),
        "h3d_pro_v2_cross_net_violation_pct": round(rect_cross_rate, 3),
        "heatmap_2d_vs_h3d_cosine_similarity": round(cos_sim, 5),
        "p1_zones": compute_zone_occupancy(p1_arr, is_near_half=True),
        "p2_zones": compute_zone_occupancy(p2_arr, is_near_half=False),
        "court_end_switched_frames": int(is_switched.sum()),
    }
    (out_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Persist full frame-level tracks & per-shot calibrations for reproducible evaluation & ablation
    if not from_tracks:
        calib_meta = {}
        for sid, cal in calibrations_by_shot.items():
            calib_meta[str(sid)] = {
                "tier": int(cal.tier),
                "H_court_to_img": cal.H_court_to_img.tolist(),
                "H_img_to_court": cal.H_img_to_court.tolist(),
                "C_xy": cal.C_xy.tolist() if cal.C_xy is not None else None,
                "h_c": float(cal.h_c) if cal.h_c is not None else None,
                "s_vec": cal.s_vec.tolist() if cal.s_vec is not None else None,
                "snapped_lines": bool(cal.snapped_lines),
                "roi_box": [rois_by_shot[sid].x1, rois_by_shot[sid].y1, rois_by_shot[sid].x2, rois_by_shot[sid].y2],
            }
        (out_dir / "shot_calibrations.json").write_text(json.dumps(calib_meta, indent=2), encoding="utf-8")
        np.savez_compressed(
            out_dir / "tracks.npz",
            fps=np.array([fps], dtype=np.float32),
            img_wh=np.array([w_full, h_full], dtype=np.int32),
            is_valid_frame=is_valid_frame,
            shot_ids=shot_ids,
            is_active_play=is_active_play,
            is_switched=is_switched,
            near_foot_uv=near_foot_uv,
            near_foot_conf=near_foot_conf,
            near_hip_uv=near_hip_uv,
            near_hip_conf=near_hip_conf,
            far_foot_uv=far_foot_uv,
            far_foot_conf=far_foot_conf,
            far_hip_uv=far_hip_uv,
            far_hip_conf=far_hip_conf,
            near_raw_xy=near_res.raw_xy,
            near_rect_xy=near_res.rectified_xy,
            near_z_foot_m=near_res.z_foot_m,
            near_is_jumping=near_res.is_jumping,
            far_raw_xy=far_res.raw_xy,
            far_rect_xy=far_res.rectified_xy,
            far_z_foot_m=far_res.z_foot_m,
            far_is_jumping=far_res.is_jumping,
        )

    if export_mp4:
        demo_mp4 = export_demo_video(
            video_path=video_path,
            output_mp4_path=out_dir / "demo_dual_window.mp4",
            is_valid_frame=is_valid_frame,
            shot_ids=shot_ids,
            calibrations_by_shot=calibrations_by_shot,
            near_res=near_res,
            far_res=far_res,
            is_active_play=is_active_play,
            is_switched=is_switched,
            near_hip_uv=near_hip_uv,
            far_hip_uv=far_hip_uv,
            max_demo_duration_sec=demo_duration_sec,
            active_only_heatmap=active_only_heatmap,
            hm_cfg=hm_cfg,
            transcode_h264=True,
        )
        summary["demo_video_path"] = str(demo_mp4)
        (out_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print("\n=== DONE! OUTPUT FILES ===")
    print(f"  Output folder : {out_dir}")
    print(f"  Heatmap (H3D) : {out_dir / 'heatmap_active_h3d.png'}")
    if export_mp4:
        print(f"  Demo Video    : {out_dir / 'demo_dual_window.mp4'}")
    else:
        print("  Demo Video    : (skipped — pass --export-video to generate demo_dual_window.mp4)")
    print(f"  Stats JSON    : {out_dir / 'pipeline_summary.json'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Badminton-DualNet-Phys3D 4-Tier Pipeline (Heatmaps + Stats, optional Demo Video).")
    parser.add_argument("--video", required=True, help="Path to any badminton match video (.mp4/.mkv/.mov)")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--court-ckpt", default="checkpoints/court_net_best.pt")
    parser.add_argument("--foot-ckpt", default="checkpoints/foot_net_stage2_best.pt")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output folder (default: outputs/<video_filename> so previous runs are never overwritten)",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for quick preview")
    parser.add_argument("--export-video", action="store_true", help="Also render 1080p H.264 2-window demo_dual_window.mp4")
    parser.add_argument("--demo-duration", type=float, default=105.0, help="Target max demo video length in seconds when --export-video is set (<120s)")
    parser.add_argument("--full-heatmap", action="store_true", help="Accumulate all valid frames (default: Active-Rally only)")
    parser.add_argument("--from-tracks", action="store_true", help="Skip AI inference and re-render heatmap (and demo with --export-video) from existing tracks.npz")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    video_p = Path(args.video).expanduser()
    if not video_p.is_absolute() and not video_p.exists() and (root / video_p).exists():
        video_p = root / video_p

    if args.out_dir is None:
        out_p = root / "outputs" / video_p.stem
    else:
        cand = Path(args.out_dir).expanduser()
        out_p = cand if cand.is_absolute() else (root / cand)

    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    foot_p = root / args.foot_ckpt
    if not foot_p.exists() and (root / "checkpoints/foot_net_stage1.pt").exists():
        foot_p = root / "checkpoints/foot_net_stage1.pt"

    run_full_pipeline(
        video_path=video_p,
        court_ckpt_path=root / args.court_ckpt,
        foot_ckpt_path=foot_p,
        out_dir=out_p,
        cfg=cfg,
        export_mp4=bool(args.export_video),
        max_frames=args.max_frames,
        demo_duration_sec=args.demo_duration,
        active_only_heatmap=(not args.full_heatmap),
        from_tracks=args.from_tracks,
    )


if __name__ == "__main__":
    main()
