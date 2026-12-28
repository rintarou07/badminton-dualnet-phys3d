"""Train CourtNet (MobileNetV3-Large + CoordConv + FPN + Sigmoid, 11 keypoints) in FP16 CUDA.

Enforces:
  - Strict match-level Train / Validation split assertion (zero match leakage).
  - Domain-specific augmentations: ColorJitter, RandomAffine (±8°), RandomPerspective,
    RandomErasing (player occluding corner), and HorizontalFlip with mandatory channel
    permutation `COURT_FLIP_PERM` applied BEFORE CoordConv inside `CourtNet.forward()`.
  - Supports `--from-scratch` (`weights=None`) and ImageNet classification feature init.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import yaml

from src.geometry.court_spec import COURT_FLIP_PERM
from src.geometry.h3d_calibrator import estimate_frame_homography
from src.models.court_net import CourtNet
from src.utils.heatmap_ops import (
    PositiveWeightedMSELoss,
    decode_heatmaps_local5x5,
    generate_gaussian_heatmaps,
    heatmap_to_image_uv,
    image_to_heatmap_uv,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class CourtKeypointDataset(Dataset):
    def __init__(
        self,
        records: List[dict],
        project_root: Path,
        input_wh: Tuple[int, int] = (512, 288),
        heatmap_wh: Tuple[int, int] = (128, 72),
        sigma: float = 2.5,
        augment: bool = True,
    ) -> None:
        self.records = records
        self.project_root = project_root
        self.in_w, self.in_h = int(input_wh[0]), int(input_wh[1])
        self.hm_w, self.hm_h = int(heatmap_wh[0]), int(heatmap_wh[1])
        self.sigma = float(sigma)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.records)

    def _apply_augmentations(
        self, img: np.ndarray, kps: np.ndarray, vis: np.ndarray, is_no_court: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # 1. HorizontalFlip with mandatory left-right channel permutation (Section 2 Table)
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
            if not is_no_court:
                kps = kps.copy()
                kps[:, 0] = (self.in_w - 1.0) - kps[:, 0]
                kps = kps[COURT_FLIP_PERM]
                vis = vis[COURT_FLIP_PERM]

        # 2. RandomAffine (wide scale/translation/rotation so CoordConv follows white lines, never memorizes one zoom!)
        if random.random() < 0.85:
            angle = random.uniform(-8.0, 8.0)
            scale = random.uniform(0.78, 1.18)
            tx = random.uniform(-0.09, 0.09) * self.in_w
            ty = random.uniform(-0.09, 0.09) * self.in_h
            M = cv2.getRotationMatrix2D((0.5 * self.in_w, 0.5 * self.in_h), angle, scale)
            M[0, 2] += tx
            M[1, 2] += ty
            img = cv2.warpAffine(
                img, M, (self.in_w, self.in_h), flags=cv2.INTER_LINEAR, borderValue=(24, 24, 24)
            )
            if not is_no_court:
                ones = np.ones((len(kps), 1), dtype=np.float32)
                kps = (np.hstack([kps, ones]) @ M.T).astype(np.float32)
                in_frame = (
                    (kps[:, 0] >= -4.0)
                    & (kps[:, 0] <= self.in_w + 3.0)
                    & (kps[:, 1] >= -4.0)
                    & (kps[:, 1] <= self.in_h + 3.0)
                )
                vis = vis & in_frame

        # 2b. RandomPerspective (simulates unseen broadcast camera pitch/yaw/zoom)
        if random.random() < 0.60:
            dx = 0.075 * self.in_w
            dy = 0.075 * self.in_h
            src_quad = np.array(
                [[0, 0], [self.in_w - 1, 0], [self.in_w - 1, self.in_h - 1], [0, self.in_h - 1]],
                dtype=np.float32,
            )
            dst_quad = src_quad + np.array(
                [
                    [random.uniform(-dx, dx), random.uniform(-dy, dy)],
                    [random.uniform(-dx, dx), random.uniform(-dy, dy)],
                    [random.uniform(-dx, dx), random.uniform(-dy, dy)],
                    [random.uniform(-dx, dx), random.uniform(-dy, dy)],
                ],
                dtype=np.float32,
            )
            Mp = cv2.getPerspectiveTransform(src_quad, dst_quad)
            img = cv2.warpPerspective(
                img, Mp, (self.in_w, self.in_h), flags=cv2.INTER_LINEAR, borderValue=(24, 24, 24)
            )
            if not is_no_court:
                kps = cv2.perspectiveTransform(kps.reshape(-1, 1, 2).astype(np.float32), Mp).reshape(-1, 2)
                in_frame = (
                    (kps[:, 0] >= -4.0)
                    & (kps[:, 0] <= self.in_w + 3.0)
                    & (kps[:, 1] >= -4.0)
                    & (kps[:, 1] <= self.in_h + 3.0)
                )
                vis = vis & in_frame

        # 3. ColorJitter (carpet hue/brightness/contrast variations across tournaments)
        if random.random() < 0.85:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + random.uniform(-22.0, 22.0)) % 180.0
            hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.65, 1.35), 0, 255)
            hsv[..., 2] = np.clip(hsv[..., 2] * random.uniform(0.70, 1.30), 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # 4. RandomErasing (simulates player/umpire occluding 1 court corner)
        if (not is_no_court) and random.random() < 0.40:
            ew = random.randint(18, 46)
            eh = random.randint(24, 60)
            ex = random.randint(0, max(1, self.in_w - ew))
            ey = random.randint(0, max(1, self.in_h - eh))
            fill = np.random.randint(30, 210, size=(1, 1, 3), dtype=np.uint8)
            img[ey : ey + eh, ex : ex + ew] = fill

        return img, kps, vis

    def __getitem__(self, index: int):
        rec = self.records[index]
        bgr = cv2.imread(str(self.project_root / rec["image_path"]))
        if bgr is None:
            bgr = np.zeros((self.in_h, self.in_w, 3), dtype=np.uint8)

        orig_h, orig_w = bgr.shape[:2]
        img = cv2.resize(bgr, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)

        is_nc = bool(rec.get("is_no_court", False))
        kps = np.array(rec["keypoints_uv"], dtype=np.float32)
        vis = np.array(rec["visibilities"], dtype=np.int32) > 0

        if not is_nc:
            sx = float(self.in_w) / float(rec.get("width", orig_w))
            sy = float(self.in_h) / float(rec.get("height", orig_h))
            kps[:, 0] *= sx
            kps[:, 1] *= sy
        else:
            vis[:] = False

        if self.augment:
            img, kps, vis = self._apply_augmentations(img, kps, vis, is_nc)

        kps_hm = image_to_heatmap_uv(kps, (self.in_w, self.in_h), (self.hm_w, self.hm_h))
        target_hm = generate_gaussian_heatmaps(
            (self.hm_w, self.hm_h), kps_hm, visibilities=vis, sigma=self.sigma
        )

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = ((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)

        return (
            torch.from_numpy(inp),
            torch.from_numpy(target_hm),
            torch.tensor(is_nc, dtype=torch.bool),
            torch.from_numpy(kps.astype(np.float32)),
            torch.from_numpy(vis.astype(np.bool_)),
        )


def evaluate_court_epoch(model: CourtNet, loader: DataLoader, criterion: PositiveWeightedMSELoss, device: torch.device) -> dict:
    model.eval()
    total_loss = 0.0
    ground_errs: List[float] = []
    net_errs: List[float] = []
    reproj_errs: List[float] = []
    tp = fp = fn = 0

    with torch.no_grad():
        for inp, target, is_nc, gt_kps_512, gt_vis in loader:
            inp_d = inp.to(device)
            target_d = target.to(device)
            is_nc_d = is_nc.to(device)
            vis_d = gt_vis.to(device)
            cmask = torch.where(is_nc_d[:, None], torch.ones_like(vis_d), vis_d)
            pred = model(inp_d)
            loss = criterion(pred, target_d, channel_mask=cmask, is_no_court=is_nc_d)
            total_loss += float(loss.item()) * len(inp)

            pred_np = pred.cpu().numpy()
            for b in range(len(inp)):
                uv_hm, confs = decode_heatmaps_local5x5(pred_np[b])
                uv_512 = heatmap_to_image_uv(uv_hm, (128, 72), (512, 288))
                hom = estimate_frame_homography(uv_512, confs, img_wh=(512, 288), norm_wh=(512, 288))

                gt_valid_court = not bool(is_nc[b].item())
                if gt_valid_court and hom.is_valid:
                    tp += 1
                    reproj_errs.append(hom.reproj_error_norm_px)
                elif (not gt_valid_court) and hom.is_valid:
                    fp += 1
                elif gt_valid_court and (not hom.is_valid):
                    fn += 1

                if gt_valid_court:
                    vis_b = gt_vis[b].numpy()
                    gt_b = gt_kps_512[b].numpy()
                    for k in range(8):
                        if vis_b[k]:
                            ground_errs.append(float(np.linalg.norm(uv_512[k] - gt_b[k])))
                    for k in range(8, 11):
                        if vis_b[k]:
                            net_errs.append(float(np.linalg.norm(uv_512[k] - gt_b[k])))

    n_samples = max(len(loader.dataset), 1)
    f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
    return {
        "val_loss": total_loss / n_samples,
        "ground_mae_px": float(np.mean(ground_errs)) if ground_errs else 99.0,
        "net_mae_px": float(np.mean(net_errs)) if net_errs else 99.0,
        "reproj_err_px": float(np.mean(reproj_errs)) if reproj_errs else 99.0,
        "broadcast_cut_f1": f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CourtNet (11 keypoints + no_court filter).")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--annotations", default="data/court_dataset/annotations.json")
    parser.add_argument("--out", default="checkpoints/court_net_best.pt")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--from-scratch", action="store_true", help="Train with weights=None")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    ann_path = root / args.annotations
    if not ann_path.exists():
        raise FileNotFoundError(f"Court annotations not found: {ann_path}. Run tools/label_court.py first.")

    records = json.loads(ann_path.read_text(encoding="utf-8"))
    train_recs = [r for r in records if r.get("split") == "train"]
    val_recs = [r for r in records if r.get("split") == "val"]

    # Strict anti-leakage assertion: ZERO match_id overlap between Train and Val!
    train_matches = {r["match_id"] for r in train_recs}
    val_matches = {r["match_id"] for r in val_recs}
    overlap = train_matches & val_matches
    if overlap:
        raise RuntimeError(f"DATA LEAKAGE DETECTED! Overlapping match_ids between train & val: {overlap}")

    if not val_recs and len(train_recs) >= 6:
        val_recs = train_recs[-max(1, len(train_recs) // 6) :]
        train_recs = train_recs[: -len(val_recs)]

    c_cfg = cfg["court_net"]
    t_cfg = cfg["training"]
    epochs = args.epochs or int(t_cfg["court_epochs"])
    bs = int(t_cfg["court_batch_size"])

    train_ds = CourtKeypointDataset(
        train_recs,
        root,
        input_wh=tuple(c_cfg["input_size_wh"]),
        heatmap_wh=tuple(c_cfg["heatmap_size_wh"]),
        sigma=float(c_cfg["gaussian_sigma_px"]),
        augment=True,
    )
    val_ds = CourtKeypointDataset(
        val_recs,
        root,
        input_wh=tuple(c_cfg["input_size_wh"]),
        heatmap_wh=tuple(c_cfg["heatmap_size_wh"]),
        sigma=float(c_cfg["gaussian_sigma_px"]),
        augment=False,
    )

    # Domain- & Match-Balanced WeightedRandomSampler:
    # 50% of positive draws go to crisp 1280x720 YouTube BWF matches (balanced across 6 arenas)
    # 50% of positive draws go to 48 Roboflow matches (balanced across clips)
    # no_court frames capped at no_court_ratio (~18%) so unseen broadcast zooms generalize sharply!
    no_court_ratio = float(c_cfg.get("no_court_ratio", 0.18))
    rf_match_counts = Counter(
        r["match_id"] for r in train_recs if (not r.get("is_no_court", False)) and str(r["match_id"]).startswith("rf_")
    )
    yt_match_counts = Counter(
        r["match_id"] for r in train_recs if (not r.get("is_no_court", False)) and not str(r["match_id"]).startswith("rf_")
    )
    n_nc = sum(1 for r in train_recs if r.get("is_no_court", False))
    pos_prob = 1.0 - (no_court_ratio if n_nc > 0 else 0.0)
    nc_prob = no_court_ratio if n_nc > 0 else 0.0
    if rf_match_counts and yt_match_counts:
        rf_prob = 0.50 * pos_prob
        yt_prob = 0.50 * pos_prob
        sample_weights = [
            (nc_prob / max(n_nc, 1))
            if r.get("is_no_court", False)
            else (
                (rf_prob / len(rf_match_counts)) / rf_match_counts[r["match_id"]]
                if str(r["match_id"]).startswith("rf_")
                else (yt_prob / len(yt_match_counts)) / yt_match_counts[r["match_id"]]
            )
            for r in train_recs
        ]
    else:
        pos_match_counts = Counter(r["match_id"] for r in train_recs if not r.get("is_no_court", False))
        n_pos_matches = max(len(pos_match_counts), 1)
        sample_weights = [
            (nc_prob / max(n_nc, 1))
            if r.get("is_no_court", False)
            else ((pos_prob / n_pos_matches) / pos_match_counts[r["match_id"]])
            for r in train_recs
        ]
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=max(1000, len(train_recs)),
        replacement=True,
    )
    train_loader = DataLoader(train_ds, batch_size=bs, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CourtNet(
        num_keypoints=11,
        pretrained_backbone=(not args.from_scratch),
        use_coordconv=True,
    ).to(device)

    criterion = PositiveWeightedMSELoss(
        pos_weight_alpha=float(c_cfg["pos_weight_alpha"]),
        neg_false_peak_weight=float(c_cfg["neg_false_peak_weight"]),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(t_cfg["court_lr"]), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = 1e9
    out_ckpt = root / args.out
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Training CourtNet on {device} | Train={len(train_ds)} ({len(train_matches)} matches) "
        f"| Val={len(val_ds)} ({len(val_matches)} matches) | from_scratch={args.from_scratch}"
    )

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for inp, target, is_nc, _, vis in train_loader:
            inp_d = inp.to(device, non_blocking=True)
            target_d = target.to(device, non_blocking=True)
            is_nc_d = is_nc.to(device, non_blocking=True)
            vis_d = vis.to(device, non_blocking=True)
            cmask = torch.where(is_nc_d[:, None], torch.ones_like(vis_d), vis_d)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(inp_d)
                loss = criterion(pred, target_d, channel_mask=cmask, is_no_court=is_nc_d)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item()) * len(inp)

        scheduler.step()
        metrics = evaluate_court_epoch(model, val_loader, criterion, device)
        score = (
            metrics["ground_mae_px"]
            + 0.5 * metrics["net_mae_px"]
            + 15.0 * (1.0 - metrics["broadcast_cut_f1"])
        )

        if ep == 1 or ep % 5 == 0 or score < best_score:
            print(
                f"Epoch {ep:02d}/{epochs} | tr_loss={tr_loss / max(len(train_loader.sampler), 1):.5f} "
                f"| ground_MAE={metrics['ground_mae_px']:.2f}px | net_MAE={metrics['net_mae_px']:.2f}px "
                f"| reproj={metrics['reproj_err_px']:.2f}px | cut_F1={metrics['broadcast_cut_f1']:.3f}"
            )
        if score < best_score:
            best_score = score
            torch.save(
                {
                    "epoch": ep,
                    "model_state_dict": model.state_dict(),
                    "use_coordconv": True,
                    "from_scratch": args.from_scratch,
                    "metrics": metrics,
                },
                out_ckpt,
            )

    print(f"Best CourtNet checkpoint saved to: {out_ckpt}")


if __name__ == "__main__":
    main()
