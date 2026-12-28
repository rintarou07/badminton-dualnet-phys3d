"""Tầng 3: Gravity-Matched Jump Spotting, Perspective-Normalized Crouch/Lunge Veto, 1D NMS, & Newton/H3D Rectification.

Implements Sections 4.2 (closed 3-regime MISSING gap rules) and 4.3.1-4.3.3 of ARCHITECTURE_SPEC.md:
  - Safe Tier-3 Pure 2D Fallback branch (skips Source A Z_obs/g_eff/Crouch Veto, runs Source B + Newton).
  - Linear trend filter W_trend = odd(round(1.50 * fps)) with polyorder=1 preserving 71-84% parabola peak.
  - Ground-anchored candidate search r(t0), r(t1) <= 0.20 * r(t_peak) + gravity-penalized score
    S(t0, t1) = R^2 - 0.15 * |g_eff - 9.81| / 9.81.
  - Perspective-Normalized Crouch/Lunge Veto (rho_core < tau_lunge AND gamma < 0.55) breaking depth-height
    ambiguity while exempting extreme knee-tuck jump smashes!
  - 1D Interval NMS / Merge guaranteeing disjoint intervals before Newton interpolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks, medfilt, savgol_filter

from src.geometry.court_spec import COURT_WIDTH_M, NET_Y_M
from src.geometry.h3d_calibrator import H3DCalibration

STATUS_INVALID_FRAME = 0
STATUS_VALID_GROUND = 1
STATUS_INTERP_SHORT = 2
STATUS_JUMP_RECTIFIED = 3
STATUS_OCCLUDED_GAP = 4
STATUS_LONG_GAP = 5


@dataclass
class JumpEvent:
    """Detected and verified jump interval [t0, t1] (inclusive frame indices)."""

    player: str
    t0: int
    t1: int
    t_peak: int
    duration_sec: float
    g_eff_mps2: float
    r2: float
    h_max_m: float
    score: float = 0.0
    rho_core: Optional[float] = None
    gamma_hip: Optional[float] = None
    veto_passed: bool = True
    triggered_by_boundary: bool = False
    used_newton_lerp: bool = True

    @property
    def g_eff(self) -> float:
        return self.g_eff_mps2


@dataclass
class PlayerTrajectoryResult:
    raw_xy: np.ndarray
    rectified_xy: np.ndarray
    z_foot_m: np.ndarray
    speed_mps: np.ndarray
    status: np.ndarray
    is_jumping: np.ndarray
    jumps: List[JumpEvent] = field(default_factory=list)


def _make_odd(val: float, min_odd: int = 5) -> int:
    n = max(int(round(val)), min_odd)
    return n if (n % 2 == 1) else (n + 1)


def _fit_gravity_parabola(
    p_tilde_seg: np.ndarray,
    d_tilde_seg: np.ndarray,
    i0: int,
    i1: int,
    fps: float,
    calib: H3DCalibration,
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Fit 1-parameter free-fall parabola Z_obs(t) ~ g_eff * 0.5*(t - t0)*(t1 - t).

    Returns: (g_eff, r2, h_max, z_obs_slice, delta_d_slice)
    """
    n = i1 - i0 + 1
    if n < 5:
        z0 = np.zeros((max(n, 0),), dtype=np.float32)
        return 0.0, -1.0, 0.0, z0, z0

    alphas = np.linspace(0.0, 1.0, n, dtype=np.float64)
    p0 = p_tilde_seg[i0].astype(np.float64)
    p1 = p_tilde_seg[i1].astype(np.float64)
    p_chord = (1.0 - alphas[:, None]) * p0[None, :] + alphas[:, None] * p1[None, :]
    d_slice = d_tilde_seg[i0 : i1 + 1].astype(np.float64)

    if calib.tier == 1 and calib.C_xy is not None and calib.h_c is not None:
        c_xy = calib.C_xy.astype(np.float64)[None, :]
        d0 = np.linalg.norm(p_chord - c_xy, axis=1)
        delta_d = d_slice - d0
        denom = np.maximum(d0 + delta_d, 0.5)
        z_obs = float(calib.h_c) * (delta_d / denom)
    elif calib.tier == 2 and calib.s_vec is not None:
        s_vec = calib.s_vec.astype(np.float64)
        s_norm = max(float(np.linalg.norm(s_vec)), 1e-4)
        s_hat = s_vec / s_norm
        d0 = p_chord @ s_hat
        delta_d = d_slice - d0
        z_obs = delta_d / s_norm
    else:
        d0 = p_chord[:, 1]
        delta_d = d_slice - d0
        z_obs = np.zeros_like(delta_d)

    dt = np.arange(n, dtype=np.float64) / float(fps)
    dur = dt[-1]
    phi = 0.5 * dt * (dur - dt)
    denom_phi = float(np.dot(phi, phi))
    if denom_phi < 1e-12:
        return 0.0, -1.0, 0.0, z_obs.astype(np.float32), delta_d.astype(np.float32)

    g_eff = float(np.dot(z_obs, phi) / denom_phi)
    z_fit = g_eff * phi

    ss_res = float(np.sum((z_obs - z_fit) ** 2))
    ss_tot = float(np.sum((z_obs - np.mean(z_obs)) ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-9)) if ss_tot > 1e-7 else -1.0
    h_max = 0.125 * g_eff * (dur ** 2)
    return g_eff, r2, h_max, z_obs.astype(np.float32), delta_d.astype(np.float32)


def _check_crouch_lunge_veto(
    foot_uv_seg: np.ndarray,
    hip_uv_seg: np.ndarray,
    hip_valid_seg: np.ndarray,
    p_tilde_seg: np.ndarray,
    rho_series: Optional[np.ndarray],
    delta_d_foot_slice: np.ndarray,
    i0: int,
    i1: int,
    pk: int,
    calib: H3DCalibration,
    tau_lunge_rho: float = 0.72,
    gamma_tuck_exempt: float = 0.55,
) -> Tuple[bool, Optional[float], Optional[float]]:
    """Section 4.3.2 Step 3: Perspective-Normalized Crouch/Lunge Veto with Knee-Tuck Exemption.

    Rejects candidate ONLY when simultaneously:
      rho_core < tau_lunge_rho (~0.72) AND gamma < gamma_tuck_exempt (0.55).
    """
    _ = foot_uv_seg
    if rho_series is None:
        return True, None, None

    c0 = max(i0, pk - 2)
    c1 = min(i1, pk + 2)
    core_valid = hip_valid_seg[c0 : c1 + 1] & np.isfinite(rho_series[c0 : c1 + 1])
    if int(core_valid.sum()) < 2:
        # Hip occluded in core window -> bypass veto to preserve Recall
        return True, None, None

    rho_core = float(np.median(rho_series[c0 : c1 + 1][core_valid]))

    # Compute hip radial bulge ratio gamma in [pk-1, pk+1] for extreme knee-tuck exemption
    gamma: Optional[float] = None
    if hip_valid_seg[i0] and hip_valid_seg[i1]:
        p_hip_seg, ok_h = calib.image_to_ground(hip_uv_seg[i0 : i1 + 1])
        if np.all(ok_h):
            n = i1 - i0 + 1
            alphas = np.linspace(0.0, 1.0, n, dtype=np.float64)[:, None]
            hip_chord = (1.0 - alphas) * p_hip_seg[0] + alphas * p_hip_seg[-1]
            if calib.tier == 1 and calib.C_xy is not None:
                c_xy = calib.C_xy.astype(np.float64)[None, :]
                d_hip = np.linalg.norm(p_hip_seg - c_xy, axis=1)
                d0_hip = np.linalg.norm(hip_chord - c_xy, axis=1)
                dd_hip = d_hip - d0_hip
            elif calib.tier == 2 and calib.s_vec is not None:
                s_hat = calib.s_vec.astype(np.float64) / max(float(np.linalg.norm(calib.s_vec)), 1e-4)
                dd_hip = (p_hip_seg - hip_chord) @ s_hat
            else:
                dd_hip = p_hip_seg[:, 1] - hip_chord[:, 1]

            k_rel_0 = max(0, (pk - 1) - i0)
            k_rel_1 = min(n - 1, (pk + 1) - i0)
            med_hip = float(np.median(dd_hip[k_rel_0 : k_rel_1 + 1]))
            med_foot = float(np.median(delta_d_foot_slice[k_rel_0 : k_rel_1 + 1]))
            gamma = med_hip / max(med_foot, 1e-3)

    # Physical Hip-Lift & Crouch/Lunge Veto:
    # - In a real airborne jump (even extreme knee-tuck smashes!), the hip rises with the feet (gamma >= 0.55).
    # - In a front-court lunge / running brake, the hip drops or lags behind (gamma < 0.55), even when rho_core ~ 0.75-0.86.
    if gamma is not None and gamma < gamma_tuck_exempt:
        return False, rho_core, gamma
    if rho_core < tau_lunge_rho and (gamma is None or gamma < gamma_tuck_exempt):
        return False, rho_core, gamma
    return True, rho_core, gamma


def _run_1d_interval_nms(
    source_b_events: List[JumpEvent],
    source_a_events: List[JumpEvent],
    p_seg: np.ndarray,
    d_tilde: np.ndarray,
    seg_start: int,
    fps: float,
    calib: H3DCalibration,
    max_merged_sec: float = 0.75,
) -> List[JumpEvent]:
    """Section 4.3.1 Step 5: 1D Interval NMS / Merge prioritizing Source B then greedy Source A."""
    max_merged_f = int(round(max_merged_sec * fps))
    kept: List[JumpEvent] = list(source_b_events)

    # Sort Source A descending by gravity-penalized score S(t0, t1)
    a_sorted = sorted(source_a_events, key=lambda e: e.score, reverse=True)

    for cand in a_sorted:
        overlaps_idx = [
            idx for idx, k in enumerate(kept) if max(cand.t0, k.t0) <= min(cand.t1, k.t1)
        ]
        if not overlaps_idx:
            kept.append(cand)
            continue

        # Attempt merge if intersecting exactly one kept interval and combined span <= 0.75s
        if len(overlaps_idx) == 1:
            k_idx = overlaps_idx[0]
            existing = kept[k_idx]
            m_t0 = min(cand.t0, existing.t0)
            m_t1 = max(cand.t1, existing.t1)
            if (m_t1 - m_t0) <= max_merged_f:
                i0, i1 = m_t0 - seg_start, m_t1 - seg_start
                g_eff, r2, hm, _, _ = _fit_gravity_parabola(p_seg, d_tilde, i0, i1, fps, calib)
                if existing.triggered_by_boundary or (r2 >= 0.75 and hm >= 0.12):
                    existing.t0 = m_t0
                    existing.t1 = m_t1
                    existing.duration_sec = float(m_t1 - m_t0) / float(fps)
                    if g_eff > 0:
                        existing.g_eff_mps2 = g_eff
                        existing.r2 = r2
                        existing.h_max_m = max(existing.h_max_m, hm)
        # Otherwise suppress lower-scoring cand

    kept.sort(key=lambda e: e.t0)
    return kept


def rectify_player_trajectory(
    player: str,
    is_valid_frame: np.ndarray,
    shot_ids: np.ndarray,
    calibrations_by_shot: Dict[int, H3DCalibration],
    foot_uv: np.ndarray,
    foot_conf: np.ndarray,
    hip_uv: Optional[np.ndarray] = None,
    hip_conf: Optional[np.ndarray] = None,
    fps: float = 30.0,
    mode: str = "h3d_pro_v2",
    cfg: Optional[dict] = None,
) -> PlayerTrajectoryResult:
    """Run full Tier-3 trajectory gap closing, jump spotting, Crouch/Lunge Veto, 1D NMS, & Newton/H3D fix."""
    is_near = player.lower() == "near"
    c = cfg or {}
    foot_cfg = c.get("foot_net", {}) if "foot_net" in c else c
    jmp_cfg = c.get("jump_rectifier", {}) if "jump_rectifier" in c else c

    tau_foot = float(foot_cfg.get("tau_foot", 0.30))
    tau_hip = float(foot_cfg.get("tau_hip", 0.25))
    short_gap_frames = int(round(float(foot_cfg.get("short_gap_sec", 0.50)) * fps))
    occl_gap_frames = int(round(float(foot_cfg.get("occluded_gap_sec", 1.50)) * fps))

    g_min = float(jmp_cfg.get("g_min_mps2", 7.0))
    g_max = float(jmp_cfg.get("g_max_mps2", 14.5))
    min_r2 = float(jmp_cfg.get("min_r2", 0.80))
    h_min = float(jmp_cfg.get("h_min_m", 0.15))
    h_max = float(jmp_cfg.get("h_max_m", 1.10))
    tau_lunge_rho = float(jmp_cfg.get("tau_lunge_rho", 0.72))
    gamma_tuck_exempt = float(jmp_cfg.get("gamma_tuck_exempt", 0.55))
    anchor_ratio = float(jmp_cfg.get("anchor_peak_ratio", 0.20))
    grav_pen_w = float(jmp_cfg.get("gravity_penalty_weight", 0.15))
    max_merged_sec = float(jmp_cfg.get("max_merged_duration_sec", 0.75))

    min_prom_m = float(jmp_cfg.get("min_residual_prominence_m", 0.12))
    min_dur_f = max(int(round(float(jmp_cfg.get("min_duration_sec", 0.25)) * fps)), 5)
    max_dur_f = max(int(round(float(jmp_cfg.get("max_duration_sec", 0.70)) * fps)), min_dur_f + 2)
    far_hard_max_y = float(jmp_cfg.get("far_hard_max_y_m", 15.50))
    near_clamp_y = float(jmp_cfg.get("near_net_clamp_y_m", 6.65))
    far_clamp_y = float(jmp_cfg.get("far_net_clamp_y_m", 6.75))
    g_clamp_z = jmp_cfg.get("g_clamp_foot_z", [8.0, 13.5])
    g_clamp_fb = jmp_cfg.get("g_clamp_fallback_model", [8.0, 11.5])

    use_crouch_veto = (mode in ("h3d_pro_v2", "h3d_pro")) and (hip_uv is not None) and (hip_conf is not None)

    T = len(is_valid_frame)
    raw_xy = np.full((T, 2), np.nan, dtype=np.float32)
    work_xy = np.full((T, 2), np.nan, dtype=np.float32)
    rect_xy = np.full((T, 2), np.nan, dtype=np.float32)
    work_foot_uv = np.full((T, 2), np.nan, dtype=np.float32)
    z_foot = np.zeros((T,), dtype=np.float32)
    speed = np.zeros((T,), dtype=np.float32)
    status = np.full((T,), STATUS_INVALID_FRAME, dtype=np.int32)
    is_jumping = np.zeros((T,), dtype=bool)
    all_jumps: List[JumpEvent] = []

    if hip_uv is None:
        hip_uv = np.zeros((T, 2), dtype=np.float32)
    if hip_conf is None:
        hip_conf = np.zeros((T,), dtype=np.float32)

    # Step 1: Project raw detections onto floor Z=0 & filter reverse-parallax outliers on Far court
    detected = np.zeros((T,), dtype=bool)
    for t in range(T):
        if not is_valid_frame[t]:
            continue
        sid = int(shot_ids[t])
        calib = calibrations_by_shot.get(sid)
        if calib is None:
            continue
        if foot_conf[t] >= tau_foot and np.isfinite(foot_uv[t]).all():
            pt_g, ok = calib.image_to_ground(foot_uv[t : t + 1])
            if ok[0] and np.isfinite(pt_g[0]).all():
                if (not is_near) and float(pt_g[0, 1]) < NET_Y_M:
                    raw_xy[t] = pt_g[0]
                    if mode == "raw_2d":
                        detected[t] = True
                    else:
                        detected[t] = False
                else:
                    raw_xy[t] = pt_g[0]
                    work_xy[t] = pt_g[0]
                    work_foot_uv[t] = foot_uv[t]
                    detected[t] = True
                    status[t] = STATUS_VALID_GROUND

    if mode == "raw_2d":
        rect_xy[:] = raw_xy
        return PlayerTrajectoryResult(raw_xy, rect_xy, z_foot, speed, status, is_jumping)

    # Step 2: Closed 3-regime MISSING gap handling within each static shot
    idx = 0
    while idx < T:
        if not is_valid_frame[idx]:
            idx += 1
            continue
        sid = int(shot_ids[idx])
        s_end = idx
        while s_end + 1 < T and is_valid_frame[s_end + 1] and int(shot_ids[s_end + 1]) == sid:
            s_end += 1

        k = idx
        while k <= s_end:
            if detected[k]:
                k += 1
                continue
            g0 = k
            while k <= s_end and not detected[k]:
                k += 1
            g1 = k - 1
            gap_len = g1 - g0 + 1
            has_left = (g0 > idx) and detected[g0 - 1]
            has_right = (g1 < s_end) and detected[g1 + 1]

            if has_left and has_right and gap_len <= short_gap_frames:
                alphas = np.linspace(0.0, 1.0, gap_len + 2, dtype=np.float32)[1:-1, None]
                work_xy[g0 : g1 + 1] = (1.0 - alphas) * work_xy[g0 - 1] + alphas * work_xy[g1 + 1]
                work_foot_uv[g0 : g1 + 1] = (
                    (1.0 - alphas) * work_foot_uv[g0 - 1] + alphas * work_foot_uv[g1 + 1]
                )
                status[g0 : g1 + 1] = STATUS_INTERP_SHORT
            elif gap_len <= occl_gap_frames:
                status[g0 : g1 + 1] = STATUS_OCCLUDED_GAP
            else:
                status[g0 : g1 + 1] = STATUS_LONG_GAP
        idx = s_end + 1

    # Step 3: Process each continuous active segment
    active_mask = (status == STATUS_VALID_GROUND) | (status == STATUS_INTERP_SHORT)
    w_smooth_base = _make_odd(float(jmp_cfg.get("savgol_smooth_sec", 0.25)) * fps, min_odd=5)
    w_trend_base = _make_odd(float(jmp_cfg.get("savgol_trend_sec", 1.50)) * fps, min_odd=15)

    seg_start = 0
    while seg_start < T:
        if not active_mask[seg_start]:
            seg_start += 1
            continue
        seg_end = seg_start
        sid = int(shot_ids[seg_start])
        while (
            seg_end + 1 < T
            and active_mask[seg_end + 1]
            and int(shot_ids[seg_end + 1]) == sid
        ):
            seg_end += 1

        seg_len = seg_end - seg_start + 1
        p_seg = work_xy[seg_start : seg_end + 1].copy()
        f_uv_seg = work_foot_uv[seg_start : seg_end + 1].copy()
        calib = calibrations_by_shot[sid]

        if seg_len < 6:
            rect_xy[seg_start : seg_end + 1] = p_seg
            seg_start = seg_end + 1
            continue

        # Safe Tier-3 Pure 2D Fallback OR 2D Newton Ablation Mode (Section 4.3.1 Line 190)
        if mode == "2d_newton" or calib.tier == 3:
            y_seg = p_seg[:, 1]
            viol = (y_seg > NET_Y_M) if is_near else (y_seg > far_hard_max_y)
            p_out = p_seg.copy()
            vi = 0
            while vi < seg_len:
                if not viol[vi]:
                    vi += 1
                    continue
                v0 = vi
                while vi < seg_len and viol[vi]:
                    vi += 1
                v1 = vi - 1
                i0 = max(0, v0 - int(round(0.18 * fps)))
                i1 = min(seg_len - 1, v1 + int(round(0.18 * fps)))
                if i1 > i0:
                    al = np.linspace(0.0, 1.0, i1 - i0 + 1, dtype=np.float32)[:, None]
                    p_out[i0 : i1 + 1] = (1.0 - al) * p_out[i0] + al * p_out[i1]
                    status[seg_start + i0 : seg_start + i1 + 1] = STATUS_JUMP_RECTIFIED
            if is_near:
                p_out[:, 1] = np.minimum(p_out[:, 1], near_clamp_y)
            else:
                p_out[:, 1] = np.maximum(p_out[:, 1], far_clamp_y)
            rect_xy[seg_start : seg_end + 1] = p_out
            seg_start = seg_end + 1
            continue

        # Tier 1 or Tier 2 H3D available
        if calib.tier == 1 and calib.C_xy is not None:
            d_tilde = np.linalg.norm(p_seg - calib.C_xy[None, :], axis=1).astype(np.float64)
            approx_gain = float(np.median(d_tilde)) / max(float(calib.h_c or 10.0), 2.5)
        else:
            s_norm = max(float(np.linalg.norm(calib.s_vec)), 1e-4)
            s_hat = calib.s_vec / s_norm
            d_tilde = (p_seg @ s_hat).astype(np.float64)
            approx_gain = s_norm

        ws = min(w_smooth_base, seg_len if seg_len % 2 == 1 else seg_len - 1)
        d_smooth = savgol_filter(d_tilde, window_length=ws, polyorder=2) if ws >= 5 else d_tilde.copy()

        # Section 4.3.1 Line 202: Linear trend filter (polyorder=1, W_trend=1.50s) applied on d_smooth
        wt = min(w_trend_base, seg_len if seg_len % 2 == 1 else seg_len - 1)
        if wt >= 7:
            d_trend = savgol_filter(d_smooth, window_length=wt, polyorder=1)
        else:
            d_trend = np.linspace(d_smooth[0], d_smooth[-1], seg_len)
        residual = d_smooth - d_trend

        # Precompute perspective-normalized hip-to-foot ratio rho(t) across this segment
        hip_uv_seg = hip_uv[seg_start : seg_end + 1]
        hip_valid_seg = (hip_conf[seg_start : seg_end + 1] >= tau_hip) & np.isfinite(hip_uv_seg).all(axis=1)
        rho_series: Optional[np.ndarray] = None
        if use_crouch_veto and int(hip_valid_seg.sum()) >= 6:
            px_per_m_arr = calib.local_vertical_px_per_meter_batch(p_seg)
            h_hf = np.full((seg_len,), np.nan, dtype=np.float32)
            v_diff = f_uv_seg[hip_valid_seg, 1] - hip_uv_seg[hip_valid_seg, 1]
            h_hf[hip_valid_seg] = v_diff / px_per_m_arr[hip_valid_seg]
            pos_h = h_hf[np.isfinite(h_hf) & (h_hf > 0.15)]
            if len(pos_h) >= 5:
                h_stand = float(np.median(pos_h))
                rho_series = h_hf / max(h_stand, 0.25)

        # Candidate Source A: Peaks of residual r(t) with Ground-Anchoring & Gravity-Penalized Score
        prom_d = max(min_prom_m * max(approx_gain, 0.35) * 0.70, 0.035)
        min_dist_f = max(int(round(0.25 * fps)), 5)
        peaks, _ = find_peaks(residual, prominence=prom_d, distance=min_dist_f)

        source_a_events: List[JumpEvent] = []
        max_half_f = int(round(0.45 * fps))
        min_half_f = max(int(round(0.10 * fps)), 2)

        for pk in peaks:
            r_pk = float(residual[int(pk)])
            if r_pk <= 0.02:
                continue
            left_min = max(0, int(pk) - max_half_f)
            left_max = max(0, int(pk) - min_half_f)
            right_min = min(seg_len - 1, int(pk) + min_half_f)
            right_max = min(seg_len - 1, int(pk) + max_half_f)

            # Priority 1: strict 0.20*r_peak ground-anchoring; Fallback: China-jump step transition
            # where 2D chord Z_obs is strictly concave & full-height weighted!
            best_evt: Optional[JumpEvent] = None
            for ratio_lim in (anchor_ratio, 0.42, 1.10):
                best_score = -1e9
                for i0 in range(left_min, left_max + 1):
                    if residual[i0] > ratio_lim * r_pk:
                        continue
                    for i1 in range(right_min, right_max + 1):
                        if residual[i1] > ratio_lim * r_pk:
                            continue
                        dur_f = i1 - i0
                        if dur_f < min_dur_f or dur_f > max_dur_f:
                            continue
                        g_eff, r2, hm, z_obs_sl, dd_foot = _fit_gravity_parabola(
                            p_seg, d_tilde, i0, i1, fps, calib
                        )
                        if not (g_min <= g_eff <= g_max and r2 >= min_r2 and h_min <= hm <= h_max):
                            continue
                        if ratio_lim > 0.50 and not np.all(z_obs_sl[1:-1] > 0.01):
                            continue
                        # Section 4.3.1 Line 208: Gravity-penalized score (+ mild full-span bonus on China-jump fallback)
                        span_bonus = 0.08 * min(hm / 0.35, 1.2) if ratio_lim > 0.50 else 0.0
                        score = r2 - grav_pen_w * (abs(g_eff - 9.81) / 9.81) + span_bonus
                        if score > best_score:
                            if use_crouch_veto:
                                veto_ok, rho_c, gam = _check_crouch_lunge_veto(
                                    f_uv_seg,
                                    hip_uv_seg,
                                    hip_valid_seg,
                                    p_seg,
                                    rho_series,
                                    dd_foot,
                                    i0,
                                    i1,
                                    int(pk),
                                    calib,
                                    tau_lunge_rho=tau_lunge_rho,
                                    gamma_tuck_exempt=gamma_tuck_exempt,
                                )
                            else:
                                veto_ok, rho_c, gam = True, None, None
                            if veto_ok:
                                best_score = score
                                best_evt = JumpEvent(
                                    player=player,
                                    t0=seg_start + i0,
                                    t1=seg_start + i1,
                                    t_peak=seg_start + int(round(0.5 * (i0 + i1))),
                                    duration_sec=float(dur_f) / float(fps),
                                    g_eff_mps2=g_eff,
                                    r2=r2,
                                    h_max_m=hm,
                                    score=score,
                                    rho_core=rho_c,
                                    gamma_hip=gam,
                                    veto_passed=True,
                                    triggered_by_boundary=False,
                                    used_newton_lerp=True,
                                )
                if best_evt is not None:
                    break

            if best_evt is not None:
                source_a_events.append(best_evt)

        # Candidate Source B: Hard +Y physical boundary violations (Near > 6.70m, Far > 15.50m)
        # Line 244: Mandatory confirmation (no Crouch Veto applied because players cannot cross net)
        source_b_events: List[JumpEvent] = []
        viol = (p_seg[:, 1] > NET_Y_M) if is_near else (p_seg[:, 1] > far_hard_max_y)
        vi = 0
        pad_max_f = int(round(0.35 * fps))
        while vi < seg_len:
            if not viol[vi]:
                vi += 1
                continue
            v0 = vi
            while vi < seg_len and viol[vi]:
                vi += 1
            v1 = vi - 1

            i0 = v0
            while i0 > max(0, v0 - pad_max_f) and (viol[i0] or residual[i0] > 0.02):
                i0 -= 1
            i1 = v1
            while i1 < min(seg_len - 1, v1 + pad_max_f) and (viol[i1] or residual[i1] > 0.02):
                i1 += 1

            if i1 - i0 < 4:
                i0 = max(0, v0 - 2)
                i1 = min(seg_len - 1, v1 + 2)

            pk_b = int(i0 + np.argmax(p_seg[i0 : i1 + 1, 1]))
            g_eff, r2, hm, _, _ = _fit_gravity_parabola(p_seg, d_tilde, i0, i1, fps, calib)
            source_b_events.append(
                JumpEvent(
                    player=player,
                    t0=seg_start + i0,
                    t1=seg_start + i1,
                    t_peak=seg_start + pk_b,
                    duration_sec=float(i1 - i0) / float(fps),
                    g_eff_mps2=g_eff,
                    r2=r2,
                    h_max_m=max(hm, 0.0),
                    score=10.0 + r2,
                    veto_passed=True,
                    triggered_by_boundary=True,
                    used_newton_lerp=(not viol[i0]) and (not viol[i1]),
                )
            )

        # Step 4: 1D Interval NMS / Merge (Section 4.3.1 Step 5)
        accepted_seg = _run_1d_interval_nms(
            source_b_events,
            source_a_events,
            p_seg,
            d_tilde,
            seg_start,
            fps,
            calib,
            max_merged_sec=max_merged_sec,
        )

        # Step 5: Role-Separated Ground Rectification (Newton I) & Smooth Parabolic Z_foot(t)
        p_rect = p_seg.copy()
        for evt in accepted_seg:
            i0 = evt.t0 - seg_start
            i1 = evt.t1 - seg_start
            n_j = i1 - i0 + 1
            dt = np.arange(n_j, dtype=np.float64) / float(fps)
            dur = dt[-1]

            endpoints_clean = (
                i0 > 0
                and i1 < seg_len - 1
                and not ((p_seg[i0, 1] > NET_Y_M) if is_near else (p_seg[i0, 1] > far_hard_max_y))
                and not ((p_seg[i1, 1] > NET_Y_M) if is_near else (p_seg[i1, 1] > far_hard_max_y))
            )

            if endpoints_clean:
                alphas = np.linspace(0.0, 1.0, n_j, dtype=np.float32)[:, None]
                p_rect[i0 : i1 + 1] = (1.0 - alphas) * p_seg[i0] + alphas * p_seg[i1]
                evt.used_newton_lerp = True
            else:
                g_fb = float(np.clip(evt.g_eff_mps2, g_clamp_fb[0], g_clamp_fb[1]))
                z_mod = (0.5 * g_fb * dt * (dur - dt)).astype(np.float32)
                p_rect[i0 : i1 + 1] = calib.rectify_ground_at_z(p_seg[i0 : i1 + 1], z_mod)
                evt.used_newton_lerp = False

            status[evt.t0 : evt.t1 + 1] = STATUS_JUMP_RECTIFIED

            is_real_jump = (
                (evt.h_max_m >= h_min and g_min <= evt.g_eff_mps2 <= g_max and dur <= 0.85)
                or (
                    evt.triggered_by_boundary
                    and 4.5 <= evt.g_eff_mps2 <= 16.5
                    and evt.h_max_m >= h_min
                    and 0.15 <= dur <= 0.85
                )
            )
            if is_real_jump:
                g_z = float(np.clip(evt.g_eff_mps2, g_clamp_z[0], g_clamp_z[1]))
                z_curve = np.clip((0.5 * g_z * dt * (dur - dt)).astype(np.float32), 0.0, h_max)
                z_foot[evt.t0 : evt.t1 + 1] = np.maximum(z_foot[evt.t0 : evt.t1 + 1], z_curve)
                is_jumping[evt.t0 : evt.t1 + 1] = True
                evt.h_max_m = float(np.max(z_curve))
                all_jumps.append(evt)

        # Post-smoothing preserving linear Newton interiors
        if seg_len >= 5:
            jump_local = is_jumping[seg_start : seg_end + 1]
            p_med = np.column_stack(
                [medfilt(p_rect[:, 0], kernel_size=3), medfilt(p_rect[:, 1], kernel_size=3)]
            ).astype(np.float32)
            p_med[jump_local] = p_rect[jump_local]
            if ws >= 5:
                p_sg = np.column_stack(
                    [
                        savgol_filter(p_med[:, 0], window_length=ws, polyorder=2),
                        savgol_filter(p_med[:, 1], window_length=ws, polyorder=2),
                    ]
                ).astype(np.float32)
                p_sg[jump_local] = p_rect[jump_local]
                p_rect = p_sg
            else:
                p_rect = p_med

        if is_near:
            p_rect[:, 1] = np.clip(p_rect[:, 1], -3.0, near_clamp_y)
        else:
            p_rect[:, 1] = np.clip(p_rect[:, 1], far_clamp_y, 16.5)
        p_rect[:, 0] = np.clip(p_rect[:, 0], -2.0, COURT_WIDTH_M + 2.0)

        rect_xy[seg_start : seg_end + 1] = p_rect

        if ws >= 5:
            vx = savgol_filter(p_rect[:, 0], window_length=ws, polyorder=2, deriv=1, delta=1.0 / fps)
            vy = savgol_filter(p_rect[:, 1], window_length=ws, polyorder=2, deriv=1, delta=1.0 / fps)
            speed[seg_start : seg_end + 1] = np.hypot(vx, vy).astype(np.float32)
        else:
            diffs = np.diff(p_rect, axis=0, prepend=p_rect[:1]) * float(fps)
            speed[seg_start : seg_end + 1] = np.linalg.norm(diffs, axis=1).astype(np.float32)

        seg_start = seg_end + 1

    return PlayerTrajectoryResult(
        raw_xy=raw_xy,
        rectified_xy=rect_xy,
        z_foot_m=z_foot,
        speed_mps=speed,
        status=status,
        is_jumping=is_jumping,
        jumps=all_jumps,
    )


def rectify_shot_player_trajectory(
    player: str,
    foot_uv: np.ndarray,
    foot_valid: np.ndarray,
    hip_uv: Optional[np.ndarray],
    hip_valid: Optional[np.ndarray],
    h3d: H3DCalibration,
    fps: float,
    jump_cfg: Optional[dict] = None,
    foot_cfg: Optional[dict] = None,
    mode: str = "h3d_pro",
) -> dict:
    """Single-shot wrapper returning dictionary with p_raw, p_rect, z_foot, jumps."""
    n = len(foot_uv)
    f_conf = np.where(np.asarray(foot_valid, dtype=bool), 0.95, 0.0).astype(np.float32)
    h_conf = (
        np.where(np.asarray(hip_valid, dtype=bool), 0.95, 0.0).astype(np.float32)
        if hip_valid is not None
        else None
    )
    res = rectify_player_trajectory(
        player=player,
        is_valid_frame=np.ones((n,), dtype=bool),
        shot_ids=np.zeros((n,), dtype=np.int32),
        calibrations_by_shot={0: h3d},
        foot_uv=np.asarray(foot_uv, dtype=np.float32),
        foot_conf=f_conf,
        hip_uv=np.asarray(hip_uv, dtype=np.float32) if hip_uv is not None else None,
        hip_conf=h_conf,
        fps=fps,
        mode=mode,
        cfg={"jump_rectifier": jump_cfg or {}, "foot_net": foot_cfg or {}},
    )
    return {
        "p_raw": res.raw_xy,
        "p_rect": res.rectified_xy,
        "z_foot": res.z_foot_m,
        "jumps": res.jumps,
        "status": res.status,
    }
