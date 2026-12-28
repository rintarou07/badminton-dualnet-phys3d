"""Train FootNet (MobileNetV2 + CoordConv + FPN + Sigmoid, 4 channels: Near/Far Foot + Hip).

Supports:
  - Stage 1 (`--stage 1`): Base pre-train across 55+ stadiums (`stage1_roboflow.json`) to learn
    multi-tournament carpet, jersey, and lighting invariance.
  - Stage 2 (`--stage 2`): Clean Fine-Tune + Hard-Negative Mining (`stage2_clean.json`) — drops
    100% of noisy 16% boxes and uses differential learning rates (`lr_enc = 5e-5, lr_dec = 5e-4`).
  - Baseline Ablation (`--ablation-baseline`): Full-frame without Court-ROI and without CoordConv
    for Table 3 Milestone 1 comparison.
  - Targeted Net-Band Occlusion Augmentation: Randomly draws a realistic white translucent net
    tape band across the Far player's ankle/shoe zone so FootNet learns to infer ground contact
    from shins and hip posture.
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

from src.models.foot_net import FootNet
from src.utils.heatmap_ops import (
    PositiveWeightedMSELoss,
    decode_heatmaps_local5x5,
    generate_gaussian_heatmaps,
    heatmap_to_image_uv,
    image_to_heatmap_uv,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class FootKeypointDataset(Dataset):
    def __init__(
        self,
        records: List[dict],
        project_root: Path,
        input_wh: Tuple[int, int] = (384, 288),
        heatmap_wh: Tuple[int, int] = (96, 72),
        sigma: float = 2.0,
        augment: bool = True,
        full_frame_baseline: bool = False,
    ) -> None:
        self.records = records
        self.project_root = project_root
        self.in_w, self.in_h = int(input_wh[0]), int(input_wh[1])
        self.hm_w, self.hm_h = int(heatmap_wh[0]), int(heatmap_wh[1])
        self.sigma = float(sigma)
        self.augment = bool(augment)
        self.full_frame_baseline = bool(full_frame_baseline)

    def __len__(self) -> int:
        return len(self.records)

    def _apply_augmentations(
        self, img: np.ndarray, kps: np.ndarray, vis: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # 1. HorizontalFlip (Near stays Near, Far stays Far -> no channel permutation needed!)
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
            kps = kps.copy()
            kps[:, 0] = (self.in_w - 1.0) - kps[:, 0]

        # 2. Random Crop Jitter + mild rotation (±5 deg) to immunize against Stage-1 CourtNet jitter
        if random.random() < 0.75:
            angle = random.uniform(-5.0, 5.0)
            scale = random.uniform(0.90, 1.10)
            tx = random.uniform(-0.06, 0.06) * self.in_w
            ty = random.uniform(-0.06, 0.06) * self.in_h
            M = cv2.getRotationMatrix2D((0.5 * self.in_w, 0.5 * self.in_h), angle, scale)
            M[0, 2] += tx
            M[1, 2] += ty
            img = cv2.warpAffine(img, M, (self.in_w, self.in_h), borderValue=(24, 24, 24))
            ones = np.ones((4, 1), dtype=np.float32)
            kps = (np.hstack([kps, ones]) @ M.T).astype(np.float32)
            ok = (
                (kps[:, 0] >= -3.0)
                & (kps[:, 0] <= self.in_w + 2.0)
                & (kps[:, 1] >= -3.0)
                & (kps[:, 1] <= self.in_h + 2.0)
            )
            vis = vis & ok

        # 3. Targeted Net-Band Occlusion across Far_Foot (channel 2) ankle/shoe region!
        if vis[2] and random.random() < 0.45:
            fy = int(round(float(kps[2, 1]) + random.uniform(-4.0, 2.0)))
            band_h = random.randint(4, 9)
            y0 = int(np.clip(fy - band_h // 2, 0, self.in_h - 2))
            y1 = int(np.clip(y0 + band_h, y0 + 1, self.in_h))
            alpha = random.uniform(0.68, 0.94)
            tape_color = np.array([235, 240, 242], dtype=np.float32)
            img[y0:y1] = np.clip(
                (1.0 - alpha) * img[y0:y1].astype(np.float32) + alpha * tape_color, 0, 255
            ).astype(np.uint8)

        # 4. ColorJitter (wide carpet/jersey invariance) + mild MotionBlur
        if random.random() < 0.80:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + random.uniform(-24.0, 24.0)) % 180.0
            hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.65, 1.35), 0, 255)
            hsv[..., 2] = np.clip(hsv[..., 2] * random.uniform(0.70, 1.30), 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        if random.random() < 0.25:
            img = cv2.GaussianBlur(img, (3, 3), sigmaX=0.9)

        return img, kps, vis

    def __getitem__(self, index: int):
        rec = self.records[index]
        if self.full_frame_baseline and "full_image_path" in rec and "roi_box" in rec:
            bgr = cv2.imread(str(self.project_root / rec["full_image_path"]))
            oh, ow = bgr.shape[:2]
            img = cv2.resize(bgr, (self.in_w, self.in_h))
            x1, y1, x2, y2 = rec["roi_box"]
            rw, rh = rec.get("roi_wh", [384, 288])
            kps_roi = np.array(rec["keypoints_4_roi_uv"], dtype=np.float32)
            u_full = kps_roi[:, 0] * ((x2 - x1) / rw) + x1
            v_full = kps_roi[:, 1] * ((y2 - y1) / rh) + y1
            kps = np.stack([u_full * (self.in_w / ow), v_full * (self.in_h / oh)], axis=1)
        else:
            bgr = cv2.imread(str(self.project_root / rec["roi_image_path"]))
            if bgr is None:
                bgr = np.zeros((self.in_h, self.in_w, 3), dtype=np.uint8)
            oh, ow = bgr.shape[:2]
            img = cv2.resize(bgr, (self.in_w, self.in_h))
            kps = np.array(rec["keypoints_4_roi_uv"], dtype=np.float32)
            kps[:, 0] *= float(self.in_w) / float(rec.get("roi_wh", [ow, oh])[0])
            kps[:, 1] *= float(self.in_h) / float(rec.get("roi_wh", [ow, oh])[1])

        vis = np.array(rec.get("visibilities_4", [1, 1, 1, 1]), dtype=np.int32) > 0
        if self.augment:
            img, kps, vis = self._apply_augmentations(img, kps, vis)

        kps_hm = image_to_heatmap_uv(kps, (self.in_w, self.in_h), (self.hm_w, self.hm_h))
        target_hm = generate_gaussian_heatmaps(
            (self.hm_w, self.hm_h), kps_hm, visibilities=vis, sigma=self.sigma
        )

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = ((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)

        return (
            torch.from_numpy(inp),
            torch.from_numpy(target_hm),
            torch.from_numpy(vis.astype(np.float32)),
            torch.from_numpy(kps.astype(np.float32)),
        )


def evaluate_foot_epoch(model: FootNet, loader: DataLoader, criterion: PositiveWeightedMSELoss, device: torch.device) -> dict:
    model.eval()
    total_loss = 0.0
    near_foot_errs: List[float] = []
    far_foot_errs: List[float] = []
    hip_errs: List[float] = []

    with torch.no_grad():
        for inp, target, vis, gt_kps in loader:
            pred = model(inp.to(device))
            loss = criterion(pred, target.to(device), channel_mask=vis.to(device))
            total_loss += float(loss.item()) * len(inp)

            pred_np = pred.cpu().numpy()
            for b in range(len(inp)):
                uv_hm, _ = decode_heatmaps_local5x5(pred_np[b])
                uv_roi = heatmap_to_image_uv(uv_hm, (96, 72), (384, 288))
                vb = vis[b].numpy() > 0.5
                gb = gt_kps[b].numpy()
                if vb[0]:
                    near_foot_errs.append(float(np.linalg.norm(uv_roi[0] - gb[0])))
                if vb[2]:
                    far_foot_errs.append(float(np.linalg.norm(uv_roi[2] - gb[2])))
                for hc in (1, 3):
                    if vb[hc]:
                        hip_errs.append(float(np.linalg.norm(uv_roi[hc] - gb[hc])))

    return {
        "val_loss": total_loss / max(len(loader.dataset), 1),
        "near_foot_mae_px": float(np.mean(near_foot_errs)) if near_foot_errs else 99.0,
        "far_foot_mae_px": float(np.mean(far_foot_errs)) if far_foot_errs else 99.0,
        "hip_mae_px": float(np.mean(hip_errs)) if hip_errs else 99.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FootNet (Stage 1 Base / Stage 2 Clean / Baseline).")
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data", default=None)
    parser.add_argument("--init-ckpt", default="checkpoints/foot_net_stage1.pt")
    parser.add_argument("--out", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--ablation-baseline", action="store_true", help="Full-frame, no CoordConv (Table 3 Mốc 1)")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))

    default_data = (
        "data/foot_dataset/stage1_roboflow.json"
        if args.stage == 1
        else "data/foot_dataset/stage2_clean.json"
    )
    data_path = root / (args.data or default_data)
    if not data_path.exists():
        raise FileNotFoundError(f"FootNet dataset not found: {data_path}")

    records = json.loads(data_path.read_text(encoding="utf-8"))
    train_recs = [r for r in records if r.get("split") == "train"]
    val_recs = [r for r in records if r.get("split") == "val"]

    train_matches = {r["match_id"] for r in train_recs}
    val_matches = {r["match_id"] for r in val_recs}
    overlap = train_matches & val_matches
    if overlap:
        raise RuntimeError(f"DATA LEAKAGE DETECTED in FootNet split: {overlap}")

    if not val_recs and len(train_recs) >= 6:
        val_recs = train_recs[-max(1, len(train_recs) // 6) :]
        train_recs = train_recs[: -len(val_recs)]

    t_cfg = cfg["training"]
    f_cfg = cfg["foot_net"]
    r_cfg = cfg["court_roi"]

    use_coord = not args.ablation_baseline
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FootNet(
        num_channels=4,
        pretrained_backbone=(args.stage == 1 and not args.from_scratch),
        use_coordconv=use_coord,
    ).to(device)

    if args.stage == 2:
        init_p = root / args.init_ckpt
        if init_p.exists():
            ckpt = torch.load(init_p, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"Loaded Stage-1 weights from {init_p} for Clean Stage-2 Fine-Tune.")
        epochs = args.epochs or int(t_cfg["foot_stage2_epochs"])
        bs = int(t_cfg["foot_stage2_batch_size"])
        # Differential learning rate: Encoder 10x lower than Decoder to preserve 55-stadium invariance!
        optimizer = torch.optim.AdamW(
            [
                {"params": model.encoder_parameters(), "lr": float(t_cfg["foot_stage2_lr_encoder"])},
                {"params": model.decoder_parameters(), "lr": float(t_cfg["foot_stage2_lr_decoder"])},
            ],
            weight_decay=1e-4,
        )
        default_out = "checkpoints/foot_net_stage2_best.pt"
    else:
        epochs = args.epochs or int(t_cfg["foot_stage1_epochs"])
        bs = int(t_cfg["foot_stage1_batch_size"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(t_cfg["foot_stage1_lr"]), weight_decay=1e-4)
        default_out = (
            "checkpoints/foot_net_baseline_moc1.pt"
            if args.ablation_baseline
            else "checkpoints/foot_net_stage1.pt"
        )

    train_ds = FootKeypointDataset(
        train_recs,
        root,
        input_wh=tuple(r_cfg["input_size_wh"]),
        heatmap_wh=tuple(r_cfg["heatmap_size_wh"]),
        sigma=float(f_cfg["gaussian_sigma_px"]),
        augment=True,
        full_frame_baseline=args.ablation_baseline,
    )
    val_ds = FootKeypointDataset(
        val_recs,
        root,
        input_wh=tuple(r_cfg["input_size_wh"]),
        heatmap_wh=tuple(r_cfg["heatmap_size_wh"]),
        sigma=float(f_cfg["gaussian_sigma_px"]),
        augment=False,
        full_frame_baseline=args.ablation_baseline,
    )

    # Match-Balanced WeightedRandomSampler:
    # - In Stage 1: equal weight across all 48 Roboflow stadiums (prevents large clips drowning small ones).
    # - In Stage 2: 45% diverse Roboflow clean stadiums + 55% crisp 720p YouTube Train matches (balanced per match).
    rf_matches = Counter(r["match_id"] for r in train_recs if str(r["match_id"]).startswith("rf_"))
    yt_matches = Counter(r["match_id"] for r in train_recs if not str(r["match_id"]).startswith("rf_"))
    if rf_matches and yt_matches:
        p_rf, p_yt = 0.45, 0.55
        sample_weights = [
            (p_rf / len(rf_matches)) / rf_matches[r["match_id"]]
            if str(r["match_id"]).startswith("rf_")
            else (p_yt / len(yt_matches)) / yt_matches[r["match_id"]]
            for r in train_recs
        ]
    else:
        all_mc = Counter(r["match_id"] for r in train_recs)
        sample_weights = [(1.0 / max(len(all_mc), 1)) / all_mc[r["match_id"]] for r in train_recs]

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=max(960, len(train_recs)),
        replacement=True,
    )
    train_loader = DataLoader(train_ds, batch_size=bs, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)

    criterion = PositiveWeightedMSELoss(pos_weight_alpha=float(f_cfg["pos_weight_alpha"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = 1e9
    out_ckpt = root / (args.out or default_out)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Training FootNet Stage-{args.stage} on {device} | Train={len(train_ds)} | Val={len(val_ds)} "
        f"| CoordConv={use_coord} | FullFrameBaseline={args.ablation_baseline}"
    )

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for inp, target, vis, _ in train_loader:
            inp_d = inp.to(device, non_blocking=True)
            target_d = target.to(device, non_blocking=True)
            vis_d = vis.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(inp_d)
                loss = criterion(pred, target_d, channel_mask=vis_d)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item()) * len(inp)

        scheduler.step()
        metrics = evaluate_foot_epoch(model, val_loader, criterion, device)
        score = 0.5 * (metrics["near_foot_mae_px"] + metrics["far_foot_mae_px"])

        if ep == 1 or ep % 5 == 0 or score < best_score:
            print(
                f"Epoch {ep:02d}/{epochs} | tr_loss={tr_loss / max(len(train_loader.sampler), 1):.5f} "
                f"| NearFoot={metrics['near_foot_mae_px']:.2f}px | FarFoot={metrics['far_foot_mae_px']:.2f}px "
                f"| Hip={metrics['hip_mae_px']:.2f}px"
            )
        if score < best_score:
            best_score = score
            torch.save(
                {
                    "epoch": ep,
                    "stage": args.stage,
                    "model_state_dict": model.state_dict(),
                    "use_coordconv": use_coord,
                    "full_frame_baseline": args.ablation_baseline,
                    "metrics": metrics,
                },
                out_ckpt,
            )

    print(f"Best FootNet checkpoint saved to: {out_ckpt}")


if __name__ == "__main__":
    main()
