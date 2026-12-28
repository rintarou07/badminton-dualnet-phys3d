"""Section 4.3.4: H3D-Guided Jersey Re-ID with 3-Layer Safety Lock (Similar-Jersey Guard, Consensus, Hysteresis)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.geometry.court_spec import COURT_LENGTH_M, COURT_WIDTH_M
from src.geometry.h3d_calibrator import H3DCalibration


def compute_jersey_hist(patch_bgr: np.ndarray) -> np.ndarray:
    """Compute normalized HSV histogram of a cropped jersey/torso patch."""
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    h_hs = cv2.calcHist([hsv], [0, 1], None, [18, 12], [0, 180, 0, 256])
    h_v = cv2.calcHist([hsv], [2], None, [12], [0, 256])
    feat = np.concatenate([h_hs.ravel(), 0.5 * h_v.ravel()]).astype(np.float32)
    cv2.normalize(feat, feat, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    return feat


def extract_outfit_descriptor(
    frame_bgr: np.ndarray,
    foot_xy_ground: np.ndarray,
    calib: H3DCalibration,
    hip_uv_hint: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Extract scale-normalized torso/outfit HSV histogram via H3D forward projection Z in [0.7m, 1.4m]."""
    if not np.isfinite(foot_xy_ground).all():
        return None
    h_img, w_img = frame_bgr.shape[:2]
    x_g, y_g = float(foot_xy_ground[0]), float(foot_xy_ground[1])

    pts_3d = np.array([[x_g, y_g, 0.55], [x_g, y_g, 0.90], [x_g, y_g, 1.40]], dtype=np.float32)
    uv_proj, ok = calib.project_3d_to_image(pts_3d)
    if not np.all(ok):
        return None

    v_low = float(uv_proj[0, 1])
    v_mid = float(uv_proj[1, 1])
    v_top = float(uv_proj[2, 1])
    body_span = v_low - v_top
    if body_span < 10.0:
        return None

    u_center = float(uv_proj[1, 0])
    if hip_uv_hint is not None and np.isfinite(hip_uv_hint).all():
        if abs(float(hip_uv_hint[0]) - u_center) < 0.8 * body_span:
            u_center = 0.5 * (u_center + float(hip_uv_hint[0]))

    half_w = max(0.25 * body_span, 4.0)
    x1 = int(np.clip(round(u_center - half_w), 0, w_img - 2))
    x2 = int(np.clip(round(u_center + half_w), x1 + 2, w_img))
    y1 = int(np.clip(round(min(v_top, v_mid)), 0, h_img - 2))
    y2 = int(np.clip(round(max(v_low, v_mid)), y1 + 2, h_img))

    patch = frame_bgr[y1:y2, x1:x2]
    if patch.size < 36:
        return None
    return compute_jersey_hist(patch)


class JerseyReIDTracker:
    """Section 4.3.4: 3-Layer Safety-Locked Jersey Re-ID Tracker."""

    def __init__(self, reid_cfg: Optional[dict] = None) -> None:
        c = reid_cfg or {}
        self.max_similar_corr = float(c.get("max_similar_jersey_corr", 0.75))
        self.consensus_frames = int(c.get("consensus_frames", 25))
        self.hysteresis_margin = float(c.get("hysteresis_margin", 0.15))
        self.enabled: bool = False
        self.status: str = "UNINITIALIZED"
        self.ref_p1: Optional[np.ndarray] = None
        self.ref_p2: Optional[np.ndarray] = None

    def fit_reference(self, near_hists: List[np.ndarray], far_hists: List[np.ndarray]) -> str:
        if len(near_hists) < 3 or len(far_hists) < 3:
            self.enabled = False
            self.status = "REID_DISABLED_INSUFFICIENT_SAMPLES"
            return self.status

        self.ref_p1 = np.mean(np.stack(near_hists, axis=0), axis=0).astype(np.float32)
        self.ref_p2 = np.mean(np.stack(far_hists, axis=0), axis=0).astype(np.float32)
        corr = float(cv2.compareHist(self.ref_p1, self.ref_p2, cv2.HISTCMP_CORREL))

        # Safety Lock 1: Disable auto-swap when both players wear similar jerseys (e.g. both white)
        if corr >= self.max_similar_corr:
            self.enabled = False
            self.status = f"REID_DISABLED_SIMILAR_JERSEY (corr={corr:.2f})"
            return self.status

        self.enabled = True
        self.status = f"REID_ACTIVE (corr={corr:.2f})"
        return self.status

    def check_swap_consensus(
        self, near_hists: List[np.ndarray], far_hists: List[np.ndarray], current_swapped: bool = False
    ) -> Tuple[bool, float]:
        """Safety Lock 2 & 3: Multi-frame consensus vote + Hysteresis Margin (+0.15)."""
        if not self.enabled or self.ref_p1 is None or self.ref_p2 is None:
            return current_swapped, 0.0
        if len(near_hists) < 3 or len(far_hists) < 3:
            return current_swapped, 0.0

        mn = np.mean(np.stack(near_hists[: self.consensus_frames], axis=0), axis=0).astype(np.float32)
        mf = np.mean(np.stack(far_hists[: self.consensus_frames], axis=0), axis=0).astype(np.float32)

        score_keep = float(
            cv2.compareHist(mn, self.ref_p1, cv2.HISTCMP_CORREL)
            + cv2.compareHist(mf, self.ref_p2, cv2.HISTCMP_CORREL)
        )
        score_swap = float(
            cv2.compareHist(mn, self.ref_p2, cv2.HISTCMP_CORREL)
            + cv2.compareHist(mf, self.ref_p1, cv2.HISTCMP_CORREL)
        )
        margin = score_swap - score_keep
        if margin > self.hysteresis_margin:
            return True, margin
        if margin < -self.hysteresis_margin:
            return False, margin
        return current_swapped, margin


@dataclass
class ReIDSwitchSegment:
    start_frame: int
    end_frame: int
    is_switched: bool
    similarity_margin: float


class H3DJerseyReID:
    """Full-video wrapper around 3-Layer Safety-Locked JerseyReIDTracker."""

    def __init__(self, init_sample_target: int = 50, reid_cfg: Optional[dict] = None) -> None:
        self.init_sample_target = int(init_sample_target)
        self.tracker = JerseyReIDTracker(reid_cfg)

    def fit_and_track(
        self,
        sampled_frames_bgr: Dict[int, np.ndarray],
        is_valid_frame: np.ndarray,
        near_xy: np.ndarray,
        far_xy: np.ndarray,
        shot_ids: np.ndarray,
        calibrations_by_shot: Dict[int, H3DCalibration],
        near_hip_uv: Optional[np.ndarray] = None,
        far_hip_uv: Optional[np.ndarray] = None,
        fps: float = 30.0,
        cut_gap_sec: float = 1.5,
        long_gap_sec: float = 10.0,
    ) -> Tuple[np.ndarray, List[ReIDSwitchSegment]]:
        T = len(is_valid_frame)
        is_switched = np.zeros((T,), dtype=bool)
        segments: List[ReIDSwitchSegment] = []

        cut_frames = max(int(round(cut_gap_sec * fps)), 5)
        long_frames = max(int(round(long_gap_sec * fps)), 30)

        blocks: List[Tuple[int, int]] = []
        t = 0
        while t < T:
            if not is_valid_frame[t]:
                t += 1
                continue
            b_start = t
            b_end = t
            inv_run = 0
            miss_run = 0
            t += 1
            while t < T:
                if not is_valid_frame[t]:
                    inv_run += 1
                    if inv_run >= cut_frames:
                        break
                else:
                    inv_run = 0
                    both_miss = not (np.isfinite(near_xy[t]).all() or np.isfinite(far_xy[t]).all())
                    miss_run = (miss_run + 1) if both_miss else 0
                    if miss_run >= long_frames:
                        break
                    b_end = t
                t += 1
            blocks.append((b_start, b_end))

        if not blocks:
            return is_switched, segments

        block_hists: List[Tuple[List[np.ndarray], List[np.ndarray]]] = []
        for b0, b1 in blocks:
            nh_list: List[np.ndarray] = []
            fh_list: List[np.ndarray] = []
            cand_frames = [f for f in sorted(sampled_frames_bgr.keys()) if b0 <= f <= b1 and is_valid_frame[f]]
            for f in cand_frames[: self.init_sample_target]:
                calib = calibrations_by_shot.get(int(shot_ids[f]))
                if calib is None:
                    continue
                frame = sampled_frames_bgr[f]
                nh = near_hip_uv[f] if near_hip_uv is not None else None
                fh = far_hip_uv[f] if far_hip_uv is not None else None
                dn = extract_outfit_descriptor(frame, near_xy[f], calib, hip_uv_hint=nh)
                df = extract_outfit_descriptor(frame, far_xy[f], calib, hip_uv_hint=fh)
                if dn is not None:
                    nh_list.append(dn)
                if df is not None:
                    fh_list.append(df)
            block_hists.append((nh_list, fh_list))

        self.tracker.fit_reference(block_hists[0][0], block_hists[0][1])

        curr_sw = False
        for (b0, b1), (nh_list, fh_list) in zip(blocks, block_hists):
            curr_sw, margin = self.tracker.check_swap_consensus(nh_list, fh_list, current_swapped=curr_sw)
            is_switched[b0 : b1 + 1] = curr_sw
            segments.append(ReIDSwitchSegment(b0, b1, curr_sw, margin))

        return is_switched, segments


def rotate_court_180(xy: np.ndarray) -> np.ndarray:
    out = np.asarray(xy, dtype=np.float32).copy()
    out[..., 0] = COURT_WIDTH_M - out[..., 0]
    out[..., 1] = COURT_LENGTH_M - out[..., 1]
    return out
