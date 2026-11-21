"""Run the trained plate detector on every frame of the tutorial clips.

Per clip: every detection (score >= 0.3) to detections/<clip>.json, a summary
line, and a preview strip of six evenly spaced frames with the boxes drawn
(green >= 0.5, yellow 0.3-0.5).

    CUDA_VISIBLE_DEVICES=0 python run_on_clips.py footage/*.mp4
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch
from torchvision.io import write_jpeg
from torchvision.utils import draw_bounding_boxes

sys.path.insert(0, str(Path(__file__).parent))
from train_plates import build_model  # noqa: E402

MAX_W = 1920          # 4K clips are scaled to HD, as a working resolution would be
LOW, HIGH = 0.3, 0.5


def frames(path: Path):
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, check=True).stdout.strip().split(",")
    w, h = int(probe[0]), int(probe[1])
    if w > MAX_W:
        w, h = MAX_W, round(h * MAX_W / w / 2) * 2
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={w}:{h}",
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size = w * h * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield torch.frombuffer(bytearray(buf), dtype=torch.uint8).view(h, w, 3).permute(2, 0, 1)
    proc.wait()


@torch.no_grad()
def main(paths: list[str]):
    model = build_model()
    model.load_state_dict(torch.load("models/plates_frcnn_mnv3.pth", map_location="cpu"))
    model = model.cuda().eval()
    Path("detections").mkdir(exist_ok=True)
    Path("previews").mkdir(exist_ok=True)
    for p in map(Path, paths):
        dets, imgs = [], []
        for i, img in enumerate(frames(p)):
            out = model([img.cuda().float() / 255])[0]
            keep = out["scores"] >= LOW
            boxes, scores = out["boxes"][keep].cpu(), out["scores"][keep].cpu()
            dets.append({"frame": i, "boxes": [[round(v, 1) for v in b.tolist()] for b in boxes],
                         "scores": [round(float(s), 3) for s in scores]})
            imgs.append((img, boxes, scores))
        n = len(dets)
        hit = [d for d in dets if any(s >= HIGH for s in d["scores"])]
        top = [max(d["scores"]) for d in dets if d["scores"]]
        summary = {"clip": p.stem, "frames": n, "frames_with_plate@0.5": len(hit),
                   "pct": round(100 * len(hit) / max(n, 1), 1),
                   "max_plates_in_a_frame": max((sum(s >= HIGH for s in d["scores"]) for d in dets), default=0),
                   "median_top_score": round(sorted(top)[len(top) // 2], 3) if top else None}
        print(json.dumps(summary), flush=True)
        json.dump({"summary": summary, "frames": dets}, open(f"detections/{p.stem}.json", "w"))
        strip = []
        for k in range(6):
            img, boxes, scores = imgs[min(n - 1, k * n // 6 + n // 12)]
            colors = ["#22dd44" if s >= HIGH else "#ffcc00" for s in scores]
            drawn = draw_bounding_boxes(img, boxes, colors=colors, width=6) if len(boxes) else img
            strip.append(torch.nn.functional.interpolate(drawn[None].float(), size=(270, 480))[0].byte())
        write_jpeg(torch.cat(strip, dim=2), f"previews/{p.stem}.jpg", quality=85)


if __name__ == "__main__":
    main(sys.argv[1:])
