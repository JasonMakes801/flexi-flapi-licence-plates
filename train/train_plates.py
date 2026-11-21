"""Fine-tune torchvision's Faster R-CNN MobileNetV3-Large FPN to find vehicle
registration plates, on Open Images (see get_openimages_plates.sh).

Uses only torch and torchvision, so it runs on the Flexi PyTorch platform the
effect itself runs on:

    DATA_DIR=/vol/images/plate-redact/openimages OUT_DIR=/vol/images/plate-redact/models \
      /vol/.support/flexi/platforms/pytorch-2.8/bin/python train_plates.py --epochs 15

Writes the best weights (by validation AP50) and a metrics.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torchvision
from torchvision.io import ImageReadMode, decode_image, read_file
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou


def load_boxes(csv_path: Path) -> dict[str, list[list[float]]]:
    """ImageID -> normalized [x0, y0, x1, y1] plate boxes. Images with a group
    box (one box over several plates) or a drawn plate are skipped: both would
    teach the model the wrong thing."""
    boxes, skip = defaultdict(list), set()
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if r["IsGroupOf"] == "1" or r["IsDepiction"] == "1":
                skip.add(r["ImageID"])
                continue
            boxes[r["ImageID"]].append([float(r["XMin"]), float(r["YMin"]),
                                        float(r["XMax"]), float(r["YMax"])])
    return {k: v for k, v in boxes.items() if k not in skip}


class Plates(torch.utils.data.Dataset):
    def __init__(self, data_dir: Path, split: str, train: bool):
        self.dir = data_dir / "images" / split
        allb = load_boxes(data_dir / f"{split}-plates.csv")
        self.items = [(k, v) for k, v in sorted(allb.items()) if (self.dir / f"{k}.jpg").is_file()]
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, nboxes = self.items[i]
        img = decode_image(read_file(str(self.dir / f"{image_id}.jpg")), mode=ImageReadMode.RGB)
        img = img.float() / 255.0
        _, h, w = img.shape
        b = torch.tensor(nboxes) * torch.tensor([w, h, w, h])
        if self.train:
            if random.random() < 0.5:                       # mirror
                img = img.flip(-1)
                b[:, [0, 2]] = w - b[:, [2, 0]]
            img = (img * random.uniform(0.7, 1.3) + random.uniform(-0.1, 0.1)).clamp(0, 1)
        b[:, 2:] = torch.maximum(b[:, 2:], b[:, :2] + 1)    # no zero-size boxes
        return img, {"boxes": b, "labels": torch.ones(len(b), dtype=torch.int64)}


def collate(batch):
    return tuple(zip(*batch))


def build_model(num_classes: int = 2, pretrained: bool = True):
    """pretrained=True starts from COCO weights (training only: it downloads them).
    For inference, build bare and load our fine-tuned weights."""
    model = (fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT") if pretrained else
             fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None))
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


@torch.no_grad()
def evaluate(model, loader, device, iou=0.5, score_thresh=0.5) -> dict:
    """AP50 over all scores, plus recall and precision at score_thresh."""
    model.eval()
    scored, n_gt, tp_t, fp_t = [], 0, 0, 0
    for imgs, targets in loader:
        outs = model([im.to(device) for im in imgs])
        for out, tgt in zip(outs, targets):
            gt = tgt["boxes"].to(device)
            n_gt += len(gt)
            order = out["scores"].argsort(descending=True)
            boxes, scores = out["boxes"][order], out["scores"][order]
            used = torch.zeros(len(gt), dtype=torch.bool, device=device)
            ious = box_iou(boxes, gt) if len(gt) and len(boxes) else None
            for j in range(len(boxes)):
                hit = False
                if ious is not None:
                    cand = ious[j].clone()
                    cand[used] = 0
                    k = int(cand.argmax())
                    if cand[k] >= iou:
                        used[k], hit = True, True
                scored.append((float(scores[j]), hit))
                if scores[j] >= score_thresh:
                    tp_t, fp_t = tp_t + hit, fp_t + (not hit)
    scored.sort(key=lambda s: -s[0])
    tp = fp = 0
    precisions, recalls = [], []
    for _, hit in scored:
        tp, fp = tp + hit, fp + (not hit)
        precisions.append(tp / (tp + fp))
        recalls.append(tp / max(n_gt, 1))
    ap, prev_r = 0.0, 0.0                       # area under the interpolated PR curve
    for i, r in enumerate(recalls):
        ap += (r - prev_r) * max(precisions[i:])
        prev_r = r
    return {"ap50": round(ap, 4), "n_gt": n_gt,
            f"recall@{score_thresh}": round(tp_t / max(n_gt, 1), 4),
            f"precision@{score_thresh}": round(tp_t / max(tp_t + fp_t, 1), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="train on N images (smoke test)")
    a = ap.parse_args()

    data = Path(os.environ.get("DATA_DIR", "openimages"))
    out = Path(os.environ.get("OUT_DIR", "models"))
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0); random.seed(0)

    train_ds, val_ds = Plates(data, "train", True), Plates(data, "validation", False)
    if a.limit:
        train_ds.items = train_ds.items[:a.limit]
        val_ds.items = val_ds.items[:max(a.limit // 4, 8)]
    print(f"train {len(train_ds)} images, val {len(val_ds)} images, device {device}", flush=True)
    tl = torch.utils.data.DataLoader(train_ds, a.batch, shuffle=True, num_workers=a.workers,
                                     collate_fn=collate, drop_last=True)
    vl = torch.utils.data.DataLoader(val_ds, 4, num_workers=a.workers, collate_fn=collate)

    model = build_model().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4)
    steps = a.epochs * len(tl)
    warm = min(500, len(tl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) *
                                              0.5 * (1 + math.cos(math.pi * s / steps)))
    history, best, t0 = [], -1.0, time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        for imgs, targets in tl:
            imgs = [im.to(device) for im in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(imgs, targets).values())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item()
        m = evaluate(model, vl, device)
        m.update(epoch=epoch, train_loss=round(total / len(tl), 4),
                 minutes=round((time.time() - t0) / 60, 1))
        history.append(m)
        print(json.dumps(m), flush=True)
        if m["ap50"] > best:
            best = m["ap50"]
            torch.save(model.state_dict(), out / "plates_frcnn_mnv3.pth")
    (out / "metrics.json").write_text(json.dumps({
        "model": "fasterrcnn_mobilenet_v3_large_fpn, COCO weights, fine-tuned",
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "train_images": len(train_ds), "val_images": len(val_ds),
        "best_ap50": best, "history": history}, indent=2))
    print("best AP50", best, flush=True)


if __name__ == "__main__":
    main()
