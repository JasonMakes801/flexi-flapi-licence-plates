"""Train the plate-corner student: MobileNetV3-Small features + a small heatmap
head, one heatmap per corner (TL, TR, BR, BL), soft-argmax to sub-pixel corners.

Labels come from SAM 2.1 Large (label_with_sam2.py). Input is the plate's box,
padded, warped to 256x128; at render time that box comes from the detector.

    DATA=/vol/images/plate-redact python train_corners.py --epochs 40
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

OUT_W, OUT_H = 256, 128
PAD = 0.25                     # around the box, each side, as a fraction of its size
MIN_IOU, MIN_SCORE = 0.75, 0.8
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_quad(box, pad=PAD):
    """Padded box as four source corners (TL, TR, BR, BL)."""
    x0, y0, x1, y1 = box
    pw, ph = (x1 - x0) * pad, (y1 - y0) * pad
    return np.float32([[x0 - pw, y0 - ph], [x1 + pw, y0 - ph], [x1 + pw, y1 + ph], [x0 - pw, y1 + ph]])


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())


class Corners(torch.utils.data.Dataset):
    def __init__(self, root: Path, split: str, train: bool):
        self.dir = root / "openimages" / "images" / split
        rows = [json.loads(l) for l in open(root / "labels" / f"{split}-corners.jsonl")]
        self.rows = [r for r in rows if r["corners"] and r["quad_iou"] >= MIN_IOU
                     and r["sam_score"] >= MIN_SCORE]
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = cv2.cvtColor(cv2.imread(str(self.dir / f"{r['image']}.jpg")), cv2.COLOR_BGR2RGB)
        src = crop_quad(r["box"])
        rng = random.Random(i) if not self.train else random
        x0, y0, x1, y1 = r["box"]
        bw, bh = x1 - x0, y1 - y0
        # imitate detector box error: shift and scale the crop
        dx, dy = rng.uniform(-.12, .12) * bw, rng.uniform(-.15, .15) * bh
        sc = rng.uniform(.85, 1.2) if self.train else rng.uniform(.95, 1.05)
        c = src.mean(0)
        src = (src - c) * sc + c + [dx, dy]
        if self.train:                          # perspective warp: jiggle each source corner
            src = src + np.float32([[rng.uniform(-.12, .12) * bw, rng.uniform(-.12, .12) * bh]
                                    for _ in range(4)])
        dst = np.float32([[0, 0], [OUT_W, 0], [OUT_W, OUT_H], [0, OUT_H]])
        M = cv2.getPerspectiveTransform(src.astype(np.float32), dst)
        crop = cv2.warpPerspective(img, M, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
        q = cv2.perspectiveTransform(np.float32(r["corners"])[None], M)[0]
        if self.train:
            if rng.random() < 0.5:              # mirror, and keep the corner order TL TR BR BL
                crop = crop[:, ::-1]
                q[:, 0] = OUT_W - q[:, 0]
                q = q[[1, 0, 3, 2]]
            crop = np.clip(crop.astype(np.float32) * rng.uniform(.6, 1.4) + rng.uniform(-30, 30), 0, 255)
            if rng.random() < 0.3:
                crop = cv2.GaussianBlur(crop, (0, 0), rng.uniform(.5, 2.0))
            if rng.random() < 0.3:
                crop = crop + np.random.normal(0, rng.uniform(2, 10), crop.shape)
            crop = np.clip(crop, 0, 255).astype(np.uint8)
        q = q / np.float32([OUT_W, OUT_H])           # normalised 0..1
        diag = float(np.linalg.norm(q[2] - q[0]))
        return to_tensor(np.ascontiguousarray(crop)), torch.from_numpy(q.astype(np.float32)), diag


class CornerNet(nn.Module):
    """MobileNetV3-Small features (stride 8 and 16) -> heatmaps at stride 4."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        f = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None).features
        self.s8 = f[:4]        # 24 channels, stride 8
        self.s16 = f[4:9]      # 48 channels, stride 16

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.up16 = block(48, 64)
        self.fuse8 = block(64 + 24, 64)
        self.up4 = block(64, 48)
        self.head = nn.Conv2d(48, 4, 1)

    def forward(self, x):
        a = self.s8(x)
        b = self.s16(a)
        y = F.interpolate(self.up16(b), size=a.shape[-2:], mode="bilinear", align_corners=False)
        y = self.fuse8(torch.cat([y, a], 1))
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
        return self.head(self.up4(y))            # B x 4 x H/4 x W/4 heatmaps


def soft_argmax(h: torch.Tensor) -> torch.Tensor:
    """Heatmaps B x 4 x h x w -> corners B x 4 x 2, normalised 0..1 (pixel centres)."""
    B, C, hh, ww = h.shape
    p = F.softmax(h.flatten(2), -1).view(B, C, hh, ww)
    xs = (torch.arange(ww, device=h.device, dtype=h.dtype) + .5) / ww
    ys = (torch.arange(hh, device=h.device, dtype=h.dtype) + .5) / hh
    return torch.stack([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1)


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    errs = []
    for x, q, diag in loader:
        pred = soft_argmax(model(x.to(device))).cpu()
        # corner error in pixels of the 256x128 crop, relative to the plate's diagonal there
        d = ((pred - q) * torch.tensor([OUT_W, OUT_H])).norm(dim=-1).mean(-1)
        dg = (q[:, 2] - q[:, 0]) * torch.tensor([OUT_W, OUT_H])
        errs += (d / dg.norm(dim=-1)).tolist()
    e = np.array(errs) * 100
    return {"mean_err_pct": round(float(e.mean()), 2), "median_err_pct": round(float(np.median(e)), 2),
            "p95_err_pct": round(float(np.percentile(e, 95)), 2), "n": len(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    root = Path(os.environ.get("DATA", "."))
    out = root / "models"
    device = torch.device("cuda:0")
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    tr, va = Corners(root, "train", True), Corners(root, "validation", False)
    print(f"train {len(tr)} plates, val {len(va)}", flush=True)
    tl = torch.utils.data.DataLoader(tr, a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=True)
    vl = torch.utils.data.DataLoader(va, 256, num_workers=a.workers)
    model = CornerNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    best, hist, t0 = 1e9, [], time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for x, q, _ in tl:
            x, q = x.to(device), q.to(device)
            loss = F.l1_loss(soft_argmax(model(x)), q)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        m = evaluate(model, vl, device)
        m.update(epoch=ep, train_l1=round(tot / len(tl), 5), minutes=round((time.time() - t0) / 60, 1))
        hist.append(m); print(json.dumps(m), flush=True)
        if m["mean_err_pct"] < best:
            best = m["mean_err_pct"]
            torch.save(model.state_dict(), out / "plate_corners_mnv3s.pth")
    model.load_state_dict(torch.load(out / "plate_corners_mnv3s.pth"))
    te = evaluate(model, torch.utils.data.DataLoader(Corners(root, "test", False), 256,
                                                     num_workers=a.workers), device)
    print("TEST", json.dumps(te), flush=True)
    json.dump({"val_best_mean_err_pct": best, "test": te, "history": hist,
               "params": sum(p.numel() for p in model.parameters())},
              open(out / "corners_metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
