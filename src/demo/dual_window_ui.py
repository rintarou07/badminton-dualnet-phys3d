"""Tầng 4: Synchronized Dual-Window 3D AR + 2D KDE Heatmap UI, Video Exporter, & Web Dashboard.

Supports:
  1. High-aesthetic 1920x1080 dual-pane MP4 Demo Exporter (< 2 min showcase + real-time mode)
  2. Synchronized 2-Window Desktop Player (`Window 1: Broadcast + 3D AR`, `Window 2: 2D Heatmap`)
  3. Modern Dark-Glass FastAPI + HTML5 Dual-Window Web Dashboard (`--web`)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from src.geometry.court_spec import (
    COURT_FLOOR_LINES_2D,
    NET_BOTTOM_HEIGHT_M,
    NET_CENTER_HEIGHT_M,
    NET_POST_HEIGHT_M,
    NET_Y_M,
)
from src.geometry.h3d_calibrator import H3DCalibration
from src.geometry.jump_rectifier import PlayerTrajectoryResult
from src.tracking.heatmap_gen import CourtKDEHeatmap
from src.utils.video_io import VideoReader, create_video_writer


def draw_ar_3d_overlay(
    frame_bgr: np.ndarray,
    calib: Optional[H3DCalibration],
    is_valid_frame: bool,
    near_raw_xy: np.ndarray,
    near_rect_xy: np.ndarray,
    near_z_m: float,
    near_jumping: bool,
    far_raw_xy: np.ndarray,
    far_rect_xy: np.ndarray,
    far_z_m: float,
    far_jumping: bool,
    near_hip_uv: Optional[np.ndarray] = None,
    far_hip_uv: Optional[np.ndarray] = None,
    is_active_play: bool = True,
    shot_id: int = 0,
    draw_3d_net: bool = True,
    near_trail_xy: Optional[np.ndarray] = None,
    far_trail_xy: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render semi-transparent 3D court lines, 1.55m 3D AR net mesh, and jump elevation pillars."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    if not is_valid_frame or calib is None:
        overlay = vis.copy()
        cv2.rectangle(overlay, (18, 18), (470, 74), (24, 24, 42), -1)
        cv2.addWeighted(overlay, 0.78, vis, 0.22, 0, vis)
        cv2.rectangle(vis, (18, 18), (470, 74), (80, 95, 240), 2, cv2.LINE_AA)
        cv2.putText(
            vis,
            "BROADCAST CUT / REPLAY FILTERED",
            (34, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (130, 165, 255),
            2,
            cv2.LINE_AA,
        )
        return vis

    # 1. Translucent floor lines
    floor_layer = vis.copy()
    for (x1, y1), (x2, y2) in COURT_FLOOR_LINES_2D:
        pts3 = np.array([[x1, y1, 0.0], [x2, y2, 0.0]], dtype=np.float32)
        uv, ok = calib.project_3d_to_image(pts3)
        if np.all(ok):
            p1 = (int(round(uv[0, 0])), int(round(uv[0, 1])))
            p2 = (int(round(uv[1, 0])), int(round(uv[1, 1])))
            cv2.line(floor_layer, p1, p2, (255, 230, 90), 2, cv2.LINE_AA)
    cv2.addWeighted(floor_layer, 0.40, vis, 0.60, 0, vis)

    # 2. 3D AR Net Wireframe (1.55m posts + 1.524m sagging top tape + vertical mesh ribs)
    if draw_3d_net and calib.tier in (1, 2):
        net_layer = vis.copy()
        xs_net = np.linspace(0.0, 6.10, 19, dtype=np.float32)
        # Parabolic sag: 1.550m at posts (X=0, 6.10) and 1.524m at center (X=3.05)
        u_norm = (xs_net - 3.05) / 3.05
        zs_top = NET_CENTER_HEIGHT_M + (NET_POST_HEIGHT_M - NET_CENTER_HEIGHT_M) * (u_norm ** 2)

        top_3d = np.stack([xs_net, np.full_like(xs_net, NET_Y_M), zs_top], axis=1)
        bot_3d = np.stack(
            [xs_net, np.full_like(xs_net, NET_Y_M), np.full_like(xs_net, NET_BOTTOM_HEIGHT_M)],
            axis=1,
        )
        uv_top, ok_t = calib.project_3d_to_image(top_3d)
        uv_bot, ok_b = calib.project_3d_to_image(bot_3d)

        if np.all(ok_t) and np.all(ok_b):
            # Vertical net mesh ribs
            for k in range(len(xs_net)):
                pt_t = (int(round(uv_top[k, 0])), int(round(uv_top[k, 1])))
                pt_b = (int(round(uv_bot[k, 0])), int(round(uv_bot[k, 1])))
                cv2.line(net_layer, pt_t, pt_b, (255, 225, 110), 1, cv2.LINE_AA)
            # Bottom mesh cord & bright white/cyan top tape
            poly_top = np.round(uv_top).astype(np.int32).reshape(-1, 1, 2)
            poly_bot = np.round(uv_bot).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(net_layer, [poly_bot], False, (220, 210, 120), 1, cv2.LINE_AA)
            cv2.polylines(net_layer, [poly_top], False, (100, 255, 255), 3, cv2.LINE_AA)

            # Left and Right full 1.55m net posts anchored to floor Z=0
            posts_3d = np.array(
                [[0.0, NET_Y_M, 0.0], [0.0, NET_Y_M, 1.55], [6.10, NET_Y_M, 0.0], [6.10, NET_Y_M, 1.55]],
                dtype=np.float32,
            )
            uv_p, ok_p = calib.project_3d_to_image(posts_3d)
            if np.all(ok_p):
                cv2.line(
                    net_layer,
                    (int(round(uv_p[0, 0])), int(round(uv_p[0, 1]))),
                    (int(round(uv_p[1, 0])), int(round(uv_p[1, 1]))),
                    (70, 235, 255),
                    3,
                    cv2.LINE_AA,
                )
                cv2.line(
                    net_layer,
                    (int(round(uv_p[2, 0])), int(round(uv_p[2, 1]))),
                    (int(round(uv_p[3, 0])), int(round(uv_p[3, 1]))),
                    (70, 235, 255),
                    3,
                    cv2.LINE_AA,
                )
        cv2.addWeighted(net_layer, 0.62, vis, 0.38, 0, vis)

    # 2.5. Recent floor trajectory trails (projected cleanly onto Z=0 court floor)
    for trail_xy, trail_col in ((near_trail_xy, (70, 245, 255)), (far_trail_xy, (255, 215, 110))):
        if trail_xy is None or len(trail_xy) < 2:
            continue
        pts3 = np.column_stack([trail_xy, np.zeros((len(trail_xy),), dtype=np.float32)]).astype(np.float32)
        uv_tr, ok_tr = calib.project_3d_to_image(pts3)
        n_tr = len(uv_tr)
        for i in range(n_tr - 1):
            if not (ok_tr[i] and ok_tr[i + 1]):
                continue
            p1 = (int(round(uv_tr[i, 0])), int(round(uv_tr[i, 1])))
            p2 = (int(round(uv_tr[i + 1, 0])), int(round(uv_tr[i + 1, 1])))
            frac = float(i + 1) / float(n_tr - 1)
            thick = max(1, int(round(1.0 + 2.5 * frac)))
            cv2.line(vis, p1, p2, trail_col, thick, cv2.LINE_AA)

    # 3. Draw each player: Raw 2D error dot (red) vs Rectified H3D ground dot (green) + 3D Z drop-line
    players_draw = [
        ("NEAR", near_raw_xy, near_rect_xy, near_z_m, near_jumping, near_hip_uv, (95, 255, 130)),
        ("FAR", far_raw_xy, far_rect_xy, far_z_m, far_jumping, far_hip_uv, (255, 215, 80)),
    ]
    for tag, raw_xy, rect_xy, z_m, jumping, hip_uv, main_color in players_draw:
        if hip_uv is not None and np.isfinite(hip_uv).all() and hip_uv[0] > 1.0:
            hp = (int(round(hip_uv[0])), int(round(hip_uv[1])))
            cv2.circle(vis, hp, 5, (40, 220, 255), -1, cv2.LINE_AA)

        if not np.isfinite(rect_xy).all():
            continue

        pts_3d = np.array(
            [
                [rect_xy[0], rect_xy[1], 0.0],
                [rect_xy[0], rect_xy[1], max(float(z_m), 0.0)],
            ],
            dtype=np.float32,
        )
        uv_g_z, ok_gz = calib.project_3d_to_image(pts_3d)
        if not np.all(ok_gz):
            continue
        p_ground = (int(round(uv_g_z[0, 0])), int(round(uv_g_z[0, 1])))
        p_elev = (int(round(uv_g_z[1, 0])), int(round(uv_g_z[1, 1])))

        # Only show red 2D parallax error dot during confirmed jump events (avoid noisy red dots on ground)
        if np.isfinite(raw_xy).all() and jumping and float(np.linalg.norm(raw_xy - rect_xy)) > 0.18:
            uv_raw, ok_r = calib.project_3d_to_image(
                np.array([[raw_xy[0], raw_xy[1], 0.0]], dtype=np.float32)
            )
            if ok_r[0]:
                pr = (int(round(uv_raw[0, 0])), int(round(uv_raw[0, 1])))
                cv2.line(vis, p_ground, pr, (80, 80, 245), 2, cv2.LINE_AA)
                cv2.circle(vis, pr, 6, (70, 70, 255), -1, cv2.LINE_AA)

        # Ground contact ring
        cv2.ellipse(vis, p_ground, (14, 6), 0, 0, 360, main_color, 2, cv2.LINE_AA)
        cv2.circle(vis, p_ground, 5, main_color, -1, cv2.LINE_AA)

        if jumping and z_m > 0.05:
            # 3D AR vertical height drop-line from elevated foot down to rectified floor point
            cv2.line(vis, p_ground, p_elev, (70, 245, 255), 3, cv2.LINE_AA)
            cv2.circle(vis, p_elev, 6, (70, 245, 255), -1, cv2.LINE_AA)
            badge = f"{tag} JUMP Z={z_m:.2f}m"
            bx = int(np.clip(p_elev[0] + 12, 10, w - 210))
            by = int(np.clip(p_elev[1] - 10, 28, h - 18))
            cv2.rectangle(vis, (bx - 6, by - 20), (bx + 188, by + 6), (22, 34, 48), -1)
            cv2.rectangle(vis, (bx - 6, by - 20), (bx + 188, by + 6), (70, 245, 255), 1)
            cv2.putText(
                vis, badge, (bx, by - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (110, 250, 255), 2, cv2.LINE_AA
            )
        else:
            bx = int(np.clip(p_ground[0] + 12, 10, w - 140))
            by = int(np.clip(p_ground[1] + 5, 25, h - 12))
            cv2.putText(
                vis, f"{tag}: GROUND", (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.44, main_color, 1, cv2.LINE_AA
            )

    # 4. Top-left status bar
    hud = vis.copy()
    cv2.rectangle(hud, (16, 16), (520, 66), (18, 22, 30), -1)
    cv2.addWeighted(hud, 0.76, vis, 0.24, 0, vis)
    tier_txt = f"TIER {calib.tier}"
    if calib.tier == 1 and calib.h_c is not None:
        tier_txt += f" (hc={calib.h_c:.1f}m)"
    elif calib.tier == 2:
        tier_txt += " (TELE)"
    play_txt = "ACTIVE RALLY" if is_active_play else "DEAD TIME"
    play_col = (100, 245, 140) if is_active_play else (140, 155, 175)
    cv2.putText(
        vis,
        f"SHOT #{shot_id} | H3D {tier_txt} | ",
        (28, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (230, 236, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(vis, play_txt, (345, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.56, play_col, 2, cv2.LINE_AA)
    return vis


@dataclass
class LiveTelemetry:
    elapsed_sec: float
    valid_sec: float
    active_sec: float
    p1_dist_m: float
    p2_dist_m: float
    p1_speed_mps: float
    p2_speed_mps: float
    p1_jumps: int
    p2_jumps: int
    max_jump_m: float
    mode_label: str = "ACTIVE-RALLY (DUALNET-PHYS3D)"
    speed_mult: float = 1.0


def compose_dual_window_frame(
    left_ar_bgr: np.ndarray,
    right_heatmap_bgr: np.ndarray,
    telemetry: LiveTelemetry,
    compare_raw_heatmap_bgr: Optional[np.ndarray] = None,
    canvas_wh: Tuple[int, int] = (1920, 1080),
) -> np.ndarray:
    """Compose broadcast-grade 1920x1080 Dual-Window dashboard frame."""
    cw, ch = int(canvas_wh[0]), int(canvas_wh[1])
    board = np.full((ch, cw, 3), (15, 18, 24), dtype=np.uint8)

    # Top title header
    cv2.rectangle(board, (0, 0), (cw, 64), (22, 27, 36), -1)
    cv2.line(board, (0, 64), (cw, 64), (52, 64, 82), 2)
    cv2.putText(
        board,
        "BADMINTON-DUALNET-PHYS3D  |  PLAYER ACTIVITY HEATMAP & 3D JUMP RECTIFICATION",
        (28, 41),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.74,
        (238, 244, 252),
        2,
        cv2.LINE_AA,
    )

    mins = int(telemetry.elapsed_sec) // 60
    secs = telemetry.elapsed_sec - 60 * mins
    speed_badge = f"{telemetry.speed_mult:.0f}x TIMELAPSE" if telemetry.speed_mult > 1.2 else "1x REALTIME"
    cv2.putText(
        board,
        f"MATCH CLOCK {mins:02d}:{secs:04.1f}  [{speed_badge}]",
        (cw - 430, 41),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (100, 235, 255),
        2,
        cv2.LINE_AA,
    )

    # Left Window Card: Video + 3D AR (W=1120, H=630 + bottom telemetry strip)
    lx0, ly0, lw, lh = 24, 86, 1120, 630
    cv2.rectangle(board, (lx0 - 2, ly0 - 2), (lx0 + lw + 2, ly0 + lh + 2), (58, 72, 94), 2)
    left_resized = cv2.resize(left_ar_bgr, (lw, lh), interpolation=cv2.INTER_AREA)
    board[ly0 : ly0 + lh, lx0 : lx0 + lw] = left_resized

    # Bottom Telemetry Cards under Left Video
    ty0, th = ly0 + lh + 20, ch - (ly0 + lh + 42)
    cv2.rectangle(board, (lx0, ty0), (lx0 + lw, ty0 + th), (22, 27, 36), -1)
    cv2.rectangle(board, (lx0, ty0), (lx0 + lw, ty0 + th), (48, 58, 76), 1)

    cards = [
        ("HEATMAP MODE", telemetry.mode_label, (105, 235, 255)),
        (
            "DISTANCE COVERED",
            f"P1 (Near): {telemetry.p1_dist_m:6.1f} m   |   P2 (Far): {telemetry.p2_dist_m:6.1f} m",
            (120, 250, 155),
        ),
        (
            "INSTANT SPEED & RALLY TIME",
            f"P1: {telemetry.p1_speed_mps:4.1f} m/s  |  P2: {telemetry.p2_speed_mps:4.1f} m/s  |  Active: {telemetry.active_sec:5.1f}s / {telemetry.valid_sec:5.1f}s",
            (235, 240, 248),
        ),
        (
            "GRAVITY + HIP-VERIFIED JUMPS",
            f"P1: {telemetry.p1_jumps:2d} jumps  |  P2: {telemetry.p2_jumps:2d} jumps  |  Peak Z_foot: {telemetry.max_jump_m:.2f} m",
            (255, 210, 95),
        ),
    ]
    for idx, (title, val, col) in enumerate(cards):
        col_x = lx0 + 24 + (idx % 2) * 555
        row_y = ty0 + 38 + (idx // 2) * 125
        cv2.putText(
            board, title, (col_x, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (145, 160, 182), 1, cv2.LINE_AA
        )
        cv2.putText(
            board, val, (col_x, row_y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2, cv2.LINE_AA
        )

    # Legend strip at bottom of telemetry box
    cv2.circle(board, (lx0 + 30, ty0 + th - 22), 6, (95, 255, 130), -1, cv2.LINE_AA)
    cv2.putText(
        board,
        "Green/Gold: DualNet-Phys3D True Ground   |   Red: Raw 2D Parallax Error   |   Cyan Pillar: 3D Z_foot(t) & 1.55m Net AR",
        (lx0 + 46, ty0 + th - 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (175, 190, 210),
        1,
        cv2.LINE_AA,
    )

    # Right Window Card: 2D Top-Down KDE Heatmap(s)
    rx0, ry0, rw, rh = lx0 + lw + 24, 86, cw - (lx0 + lw + 48), ch - 108
    cv2.rectangle(board, (rx0, ry0), (rx0 + rw, ry0 + rh), (22, 27, 36), -1)
    cv2.rectangle(board, (rx0, ry0), (rx0 + rw, ry0 + rh), (58, 72, 94), 2)

    if compare_raw_heatmap_bgr is None:
        cv2.putText(
            board,
            "2D TOP-DOWN COURT KDE HEATMAP (1 cm/px, sigma=20cm)",
            (rx0 + 22, ry0 + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (235, 242, 250),
            2,
            cv2.LINE_AA,
        )
        avail_h = rh - 62
        hm_h, hm_w = right_heatmap_bgr.shape[:2]
        scale = min((rw - 32) / float(hm_w), avail_h / float(hm_h))
        nw, nh = int(round(hm_w * scale)), int(round(hm_h * scale))
        hm_res = cv2.resize(right_heatmap_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = rx0 + (rw - nw) // 2
        oy = ry0 + 48 + (avail_h - nh) // 2
        board[oy : oy + nh, ox : ox + nw] = hm_res
    else:
        cv2.putText(
            board,
            "SIDE-BY-SIDE: RAW 2D HOMOGRAPHY vs DUALNET-PHYS3D",
            (rx0 + 26, ry0 + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 215, 110),
            2,
            cv2.LINE_AA,
        )
        avail_h = rh - 86
        half_w = (rw - 36) // 2
        hm_h, hm_w = right_heatmap_bgr.shape[:2]
        scale = min(half_w / float(hm_w), avail_h / float(hm_h))
        nw, nh = int(round(hm_w * scale)), int(round(hm_h * scale))
        hm_raw_res = cv2.resize(compare_raw_heatmap_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        hm_h3d_res = cv2.resize(right_heatmap_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        oy = ry0 + 66 + (avail_h - nh) // 2
        ox1 = rx0 + 12 + (half_w - nw) // 2
        ox2 = rx0 + 24 + half_w + (half_w - nw) // 2
        board[oy : oy + nh, ox1 : ox1 + nw] = hm_raw_res
        board[oy : oy + nh, ox2 : ox2 + nw] = hm_h3d_res
        cv2.putText(
            board, "RAW 2D (Net Spill)", (ox1 + 10, oy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (110, 120, 255), 2
        )
        cv2.putText(
            board, "DUALNET-PHYS3D (Clean)", (ox2 + 10, oy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (110, 255, 140), 2
        )

    return board


def export_demo_video(
    video_path: str | Path,
    output_mp4_path: str | Path,
    is_valid_frame: np.ndarray,
    shot_ids: np.ndarray,
    calibrations_by_shot: Dict[int, H3DCalibration],
    near_res: PlayerTrajectoryResult,
    far_res: PlayerTrajectoryResult,
    is_active_play: np.ndarray,
    is_switched: Optional[np.ndarray] = None,
    near_hip_uv: Optional[np.ndarray] = None,
    far_hip_uv: Optional[np.ndarray] = None,
    max_demo_duration_sec: float = 105.0,
    active_only_heatmap: bool = True,
    hm_cfg: Optional[dict] = None,
    transcode_h264: bool = True,
) -> Path:
    """Export synchronized <2-minute Dual-Window Demo MP4 from any match video.

    Intelligently plays confirmed jump rallies at 1x real-time (so viewers clearly see the 3D AR
    jump pillar, red 2D error vs green H3D ground fix, and net crossing prevention), while smoothly
    accelerating routine rallies/dead-time into a timelapse so the full match heatmap
    accumulation completes inside `max_demo_duration_sec` (< 120 seconds, per assignment rule!).
    Automatically transcodes to web-compatible H.264 (`yuv420p`, `+faststart`) when `ffmpeg` is available.
    """
    out_path = Path(output_mp4_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg") if transcode_h264 else None
    raw_mp4_path = out_path.with_name(f"{out_path.stem}_raw_tmp.mp4") if ffmpeg_bin else out_path

    with VideoReader(video_path) as reader:
        fps = reader.fps
        T = min(reader.frame_count, len(is_valid_frame))
        max_out_frames = max(int(round(max_demo_duration_sec * fps)), int(round(10.0 * fps)))

        # Build highlight mask around confirmed jumps (+1.2s context before/after),
        # capped at <=60% of budget so long matches always reach 100% completion inside max_demo_duration_sec.
        highlight = np.zeros((T,), dtype=bool)
        pad = int(round(1.2 * fps))
        hl_cap = int(round(0.60 * max_out_frames))
        sorted_jumps = sorted(
            near_res.jumps + far_res.jumps,
            key=lambda e: (1 if getattr(e, "is_boundary_forced", False) else 0, float(e.h_max_m)),
            reverse=True,
        )
        for evt in sorted_jumps[:18]:
            a, b = max(0, evt.t0 - pad), min(T, evt.t1 + pad + 1)
            if int(highlight.sum()) + int((~highlight[a:b]).sum()) > hl_cap:
                continue
            highlight[a:b] = True

        hl_count = int(highlight.sum())
        rem_budget = max(max_out_frames - hl_count, int(round(0.35 * max_out_frames)))
        non_hl_count = max(T - hl_count, 1)
        stride_fast = max(int(np.ceil(non_hl_count / float(rem_budget))), 1)

        # Smooth, natural live heatmap buildup: require ~5.5s equivalent dwell mass before reaching red
        demo_hm_cfg = dict(hm_cfg) if isinstance(hm_cfg, dict) else {}
        demo_hm_cfg.setdefault("min_peak_frames", max(float(round(5.5 * fps)), 120.0))
        kde_h3d = CourtKDEHeatmap(demo_hm_cfg)
        kde_raw = CourtKDEHeatmap(demo_hm_cfg)

        p1_dist = 0.0
        p2_dist = 0.0
        prev_p1: Optional[np.ndarray] = None
        prev_p2: Optional[np.ndarray] = None
        valid_frames_seen = 0
        active_frames_seen = 0
        p1_jumps_seen = 0
        p2_jumps_seen = 0
        max_jump_seen = 0.0

        near_jump_starts = {e.t0: e for e in near_res.jumps}
        far_jump_starts = {e.t0: e for e in far_res.jumps}

        trail_max_len = max(int(round(0.80 * fps)), 20)
        p1_trail: List[np.ndarray] = []
        p2_trail: List[np.ndarray] = []
        near_trail: List[np.ndarray] = []
        far_trail: List[np.ndarray] = []
        last_trail_shot: Optional[int] = None

        writer = create_video_writer(raw_mp4_path, fps=fps, size_wh=(1920, 1080))
        written = 0

        for t, frame_bgr in tqdm(reader, total=T, desc="[Pass 3/3] Rendering Dual-Window Demo"):
            if t >= T or written >= max_out_frames:
                break

            sw = bool(is_switched[t]) if is_switched is not None else False
            valid_f = bool(is_valid_frame[t])
            active_f = bool(is_active_play[t])

            if valid_f:
                valid_frames_seen += 1
            if active_f:
                active_frames_seen += 1

            if t in near_jump_starts:
                if not sw:
                    p1_jumps_seen += 1
                else:
                    p2_jumps_seen += 1
                max_jump_seen = max(max_jump_seen, near_jump_starts[t].h_max_m)
            if t in far_jump_starts:
                if not sw:
                    p2_jumps_seen += 1
                else:
                    p1_jumps_seen += 1
                max_jump_seen = max(max_jump_seen, far_jump_starts[t].h_max_m)

            n_xy = near_res.rectified_xy[t]
            f_xy = far_res.rectified_xy[t]
            p1_xy = f_xy if sw else n_xy
            p2_xy = n_xy if sw else f_xy

            # Maintain short, clean recent motion trails (reset on broadcast cuts / teleports)
            cur_sid = int(shot_ids[t])
            if (not valid_f) or (last_trail_shot is not None and cur_sid != last_trail_shot):
                p1_trail.clear()
                p2_trail.clear()
                near_trail.clear()
                far_trail.clear()
                last_trail_shot = cur_sid if valid_f else None
            else:
                last_trail_shot = cur_sid
                for buf, pt in ((p1_trail, p1_xy), (p2_trail, p2_xy), (near_trail, n_xy), (far_trail, f_xy)):
                    if np.isfinite(pt).all():
                        if buf and float(np.linalg.norm(pt - buf[-1])) > 0.85:
                            buf.clear()
                        buf.append(pt.copy())
                        if len(buf) > trail_max_len:
                            del buf[0]
                    else:
                        buf.clear()

            if valid_f:
                if np.isfinite(p1_xy).all():
                    if prev_p1 is not None:
                        step = float(np.linalg.norm(p1_xy - prev_p1))
                        if 0.025 <= step < 0.45:
                            p1_dist += step
                    prev_p1 = p1_xy.copy()
                else:
                    prev_p1 = None

                if np.isfinite(p2_xy).all():
                    if prev_p2 is not None:
                        step = float(np.linalg.norm(p2_xy - prev_p2))
                        if 0.025 <= step < 0.45:
                            p2_dist += step
                    prev_p2 = p2_xy.copy()
                else:
                    prev_p2 = None

                should_acc = active_f if active_only_heatmap else valid_f
                if should_acc:
                    kde_h3d.add_points(np.stack([n_xy, f_xy], axis=0))
                    kde_raw.add_points(np.stack([near_res.raw_xy[t], far_res.raw_xy[t]], axis=0))

            # Decide whether to emit this frame to the <2-min output demo video
            is_hl = bool(highlight[t])
            if (not is_hl) and (t % stride_fast != 0):
                continue

            calib = calibrations_by_shot.get(int(shot_ids[t])) if valid_f else None
            nh_uv = near_hip_uv[t] if near_hip_uv is not None else None
            fh_uv = far_hip_uv[t] if far_hip_uv is not None else None

            left_ar = draw_ar_3d_overlay(
                frame_bgr=frame_bgr,
                calib=calib,
                is_valid_frame=valid_f,
                near_raw_xy=near_res.raw_xy[t],
                near_rect_xy=n_xy,
                near_z_m=float(near_res.z_foot_m[t]),
                near_jumping=bool(near_res.is_jumping[t]),
                far_raw_xy=far_res.raw_xy[t],
                far_rect_xy=f_xy,
                far_z_m=float(far_res.z_foot_m[t]),
                far_jumping=bool(far_res.is_jumping[t]),
                near_hip_uv=nh_uv,
                far_hip_uv=fh_uv,
                is_active_play=active_f,
                shot_id=int(shot_ids[t]),
                draw_3d_net=True,
                near_trail_xy=np.asarray(near_trail, dtype=np.float32) if len(near_trail) >= 2 else None,
                far_trail_xy=np.asarray(far_trail, dtype=np.float32) if len(far_trail) >= 2 else None,
            )

            live_pts = {
                "P1": (p1_xy, bool(far_res.is_jumping[t] if sw else near_res.is_jumping[t])),
                "P2": (p2_xy, bool(near_res.is_jumping[t] if sw else far_res.is_jumping[t])),
            }
            live_trails = {
                "P1": np.asarray(p1_trail, dtype=np.float32) if len(p1_trail) >= 2 else None,
                "P2": np.asarray(p2_trail, dtype=np.float32) if len(p2_trail) >= 2 else None,
            }
            right_hm = kde_h3d.render_bgr(live_points=live_pts, trails=live_trails)

            # During the final 12% of the demo video, automatically reveal Side-by-Side 2D Raw vs H3D comparison!
            show_compare = (t > int(0.88 * T)) and (kde_raw.total_samples > 30)
            comp_hm = kde_raw.render_bgr() if show_compare else None

            telem = LiveTelemetry(
                elapsed_sec=float(t) / float(fps),
                valid_sec=float(valid_frames_seen) / float(fps),
                active_sec=float(active_frames_seen) / float(fps),
                p1_dist_m=p1_dist,
                p2_dist_m=p2_dist,
                p1_speed_mps=float(far_res.speed_mps[t] if sw else near_res.speed_mps[t]),
                p2_speed_mps=float(near_res.speed_mps[t] if sw else far_res.speed_mps[t]),
                p1_jumps=p1_jumps_seen,
                p2_jumps=p2_jumps_seen,
                max_jump_m=max_jump_seen,
                mode_label="ACTIVE-RALLY (DUALNET-PHYS3D)" if active_only_heatmap else "FULL MATCH (DUALNET-PHYS3D)",
                speed_mult=1.0 if is_hl else float(stride_fast),
            )

            dual_frame = compose_dual_window_frame(
                left_ar_bgr=left_ar,
                right_heatmap_bgr=right_hm,
                telemetry=telem,
                compare_raw_heatmap_bgr=comp_hm,
            )
            writer.write(dual_frame)
            written += 1

        writer.release()

    if ffmpeg_bin and raw_mp4_path.exists():
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_mp4_path),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        res = subprocess.run(cmd, check=False)
        if res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
            raw_mp4_path.unlink(missing_ok=True)
        else:
            raw_mp4_path.replace(out_path)

    return out_path
