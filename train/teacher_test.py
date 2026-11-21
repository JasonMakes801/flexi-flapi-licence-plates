"""Check SAM 2.1 Large (FilmLight's shipped Flexi effect) as a plate-mask teacher.

For N frames per clip: crop around the detector's box, prompt SAM2 with the
box, fit four corners to the returned mask, draw mask outline (cyan) and
corners (green), and time each call. Run from inside the SAM 2.1 effect's
folder with its own Python (read-only), e.g.

  cd /vol/.support/flexi/effects/uk.ltd.filmlight.sam.v2 && \
  CUDA_VISIBLE_DEVICES=0 bin/python /vol/images/plate-redact/code/teacher_test.py \
     /vol/images/plate-redact clipA clipB ...
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

PER_CLIP = 10
CTX = 0.6          # context around the box, as a fraction of its size
CROP_LONG = 1024   # upscale the crop so the plate fills SAM2's input
KEEP = 0.8


def mask_corners(mask: np.ndarray) -> np.ndarray | None:
    """Four corners (TL, TR, BR, BL) from a binary mask: largest component's
    convex hull reduced to four points, else its rotated rectangle."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            quad = a.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
    s, d = quad.sum(1), np.diff(quad, axis=1).ravel()
    return np.array([quad[s.argmin()], quad[d.argmin()], quad[s.argmax()], quad[d.argmax()]])


def frames_at(path: Path, idxs: set[int], W: int, H: int):
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={W}:{H}",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    i = 0
    while True:
        buf = dec.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        if i in idxs:
            yield i, np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
        i += 1
    dec.kill()


def main(root: str, clips: list[str]) -> None:
    root = Path(root)
    model = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt",
                       device="cuda")
    pred = SAM2ImagePredictor(model)
    tiles, times, stats = [], [], []
    for clip in clips:
        p = root / "footage" / f"{clip}.mp4"
        w, h = [int(x) for x in subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height", "-of", "csv=p=0", str(p)],
            capture_output=True, text=True).stdout.strip().split(",")]
        W = min(w, 1920); H = round(h * W / w / 2) * 2
        frames = json.load(open(root / "detections" / f"{clip}.json"))["frames"]
        cand = [f for f in frames if any(s >= KEEP for s in f["scores"])]
        pick = {cand[int(k * (len(cand) - 1) / (PER_CLIP - 1))]["frame"]: None for k in range(PER_CLIP)}
        boxes = {f["frame"]: max(zip(f["scores"], f["boxes"]))[1] for f in cand if f["frame"] in pick}
        row = []
        for i, img in frames_at(p, set(pick), W, H):
            x0, y0, x1, y1 = boxes[i]
            bw, bh = x1 - x0, y1 - y0
            cx0, cy0 = int(max(0, x0 - CTX * bw)), int(max(0, y0 - CTX * bh * 2))
            cx1, cy1 = int(min(W, x1 + CTX * bw)), int(min(H, y1 + CTX * bh * 2))
            crop = img[cy0:cy1, cx0:cx1]
            s = CROP_LONG / max(crop.shape[:2])
            big = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            box = np.array([(x0 - cx0) * s, (y0 - cy0) * s, (x1 - cx0) * s, (y1 - cy0) * s])
            torch.cuda.synchronize(); t = time.time()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred.set_image(big)
                masks, scores, _ = pred.predict(box=box, multimask_output=False)
            torch.cuda.synchronize(); times.append(time.time() - t)
            m = masks[0] > 0
            q = mask_corners(m)
            vis = big.copy()
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cs, -1, (0, 220, 255), 3)
            if q is not None:
                cv2.polylines(vis, [q.astype(np.int32)], True, (40, 230, 70), 4)
                for c in q:
                    cv2.circle(vis, tuple(int(v) for v in c), 9, (40, 230, 70), -1)
            cv2.rectangle(vis, tuple(box[:2].astype(int)), tuple(box[2:].astype(int)), (255, 255, 255), 1)
            row.append(cv2.resize(vis, (320, int(320 * vis.shape[0] / vis.shape[1]))))
            stats.append({"clip": clip, "frame": i, "sam_score": round(float(scores[0]), 3),
                          "mask_fill_of_box": round(float(m.sum()) / max(1.0, (box[2] - box[0]) * (box[3] - box[1])), 2)})
        hmax = max(r.shape[0] for r in row)
        tiles.append(np.hstack([cv2.copyMakeBorder(r, 0, hmax - r.shape[0], 0, 4, cv2.BORDER_CONSTANT) for r in row]))
    wmax = max(t.shape[1] for t in tiles)
    sheet = np.vstack([cv2.copyMakeBorder(t, 0, 6, 0, wmax - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles])
    out = root / "review" / "teacher-sam2-large.jpg"
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    json.dump(stats, open(root / "review" / "teacher-sam2-large.json", "w"), indent=1)
    t = sorted(times[1:])                               # skip the first (warm-up) call
    print(json.dumps({"calls": len(times), "median_ms": round(1000 * t[len(t) // 2], 1),
                      "p95_ms": round(1000 * t[int(len(t) * .95)], 1),
                      "median_sam_score": round(float(np.median([s["sam_score"] for s in stats])), 3),
                      "mask_fill_of_box": [s["mask_fill_of_box"] for s in stats]}))
    print("sheet", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
