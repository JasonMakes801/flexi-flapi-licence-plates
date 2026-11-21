"""Label Open Images plate corners with SAM 2.1 Large (the teacher).

For every plate box (skipping group boxes and drawings, as in training):
crop around the box, prompt SAM2 with it, fit four corners to the mask, and
write one JSON line per box to labels/<split>-corners.jsonl:
  image, box (pixels), corners [TL, TR, BR, BL] (pixels), sam_score,
  quad_iou (how well the four-corner shape matches the mask).
Low-quality labels are filtered later, at training time.

Run from inside the SAM 2.1 Flexi effect's folder with its own Python:
  cd /vol/.support/flexi/effects/uk.ltd.filmlight.sam.v2 && PYTHONPATH=$PWD \
  CUDA_VISIBLE_DEVICES=0 bin/python /vol/images/plate-redact/code/label_with_sam2.py \
     /vol/images/plate-redact
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

sys.path.insert(0, str(Path(__file__).parent))
from teacher_test import CROP_LONG, CTX, mask_corners  # noqa: E402


def boxes_by_image(csv_path: Path) -> dict[str, list[list[float]]]:
    out, skip = defaultdict(list), set()
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if r["IsGroupOf"] == "1" or r["IsDepiction"] == "1":
                skip.add(r["ImageID"]); continue
            out[r["ImageID"]].append([float(r[k]) for k in ("XMin", "YMin", "XMax", "YMax")])
    return {k: v for k, v in out.items() if k not in skip}


def quad_iou(quad: np.ndarray, mask: np.ndarray) -> float:
    q = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(q, quad.astype(np.int32), 1)
    m = mask.astype(np.uint8)
    inter, union = (q & m).sum(), (q | m).sum()
    return float(inter / union) if union else 0.0


def main(root: str) -> None:
    root = Path(root)
    data = root / "openimages"
    (root / "labels").mkdir(exist_ok=True)
    pred = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml",
                                         "sam2.1_hiera_large.pt", device="cuda"))
    for split in ("train", "validation", "test"):
        out_path = root / "labels" / f"{split}-corners.jsonl"
        done = set()
        if out_path.exists():                                    # resume
            done = {(j["image"], tuple(j["box"])) for j in map(json.loads, open(out_path))}
        out = open(out_path, "a")
        items = boxes_by_image(data / f"{split}-plates.csv")
        t0, n = time.time(), 0
        for image_id, nboxes in sorted(items.items()):
            path = data / "images" / split / f"{image_id}.jpg"
            img = cv2.imread(str(path))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]
            for nb in nboxes:
                x0, y0, x1, y1 = nb[0] * W, nb[1] * H, nb[2] * W, nb[3] * H
                key = (image_id, (round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)))
                if key in done:
                    continue
                bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
                cx0, cy0 = int(max(0, x0 - CTX * bw)), int(max(0, y0 - CTX * bh * 2))
                cx1, cy1 = int(min(W, x1 + CTX * bw)), int(min(H, y1 + CTX * bh * 2))
                crop = img[cy0:cy1, cx0:cx1]
                if crop.size == 0:
                    continue
                s = CROP_LONG / max(crop.shape[:2])
                big = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
                box = np.array([(x0 - cx0) * s, (y0 - cy0) * s, (x1 - cx0) * s, (y1 - cy0) * s])
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pred.set_image(big)
                    masks, scores, _ = pred.predict(box=box, multimask_output=False)
                m = masks[0] > 0
                q = mask_corners(m)
                rec = {"image": image_id, "box": list(key[1]), "sam_score": round(float(scores[0]), 4),
                       "corners": None, "quad_iou": 0.0}
                if q is not None:
                    rec["quad_iou"] = round(quad_iou(q, m), 4)
                    rec["corners"] = (q / s + np.array([cx0, cy0])).round(2).tolist()
                out.write(json.dumps(rec) + "\n")
                n += 1
                if n % 500 == 0:
                    out.flush()
                    print(f"{split}: {n} boxes, {n / (time.time() - t0):.1f}/s", flush=True)
        out.close()
        print(f"{split}: done, {n} new boxes", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
