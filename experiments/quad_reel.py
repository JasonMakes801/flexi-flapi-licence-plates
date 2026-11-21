"""Prototype check for effect/plate_quad.py on the tutorial clips.

For every kept detection (score >= KEEP) it fits the plate's corners, then
reports the fit rate and corner jitter per clip, and renders a reel:
green = fitted outline, orange = fell back to the padded box, thin white =
the detector's box.

    python quad_reel.py review/quad-reel.mp4 footage/a.mp4 ...
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from plate_quad import PAD, fit_quad  # noqa: E402

KEEP = 0.8
DET_MAX_W = 1920
OUT_W, OUT_H = 1280, 720


def probe(path):
    w, h, rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                 "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(path)],
                                capture_output=True, text=True, check=True).stdout.strip().split(",")
    return int(w), int(h), rate


def run_clip(path: Path, out: Path) -> dict:
    sw, sh, rate = probe(path)
    W = min(sw, DET_MAX_W)
    H = round(sh * W / sw / 2) * 2
    frames = json.load(open(f"detections/{path.stem}.json"))["frames"]
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={W}:{H}",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", rate, "-i", "-", "-vf", f"scale={OUT_W}:{OUT_H}",
                            "-c:v", "h264_nvenc", "-b:v", "8M", "-pix_fmt", "yuv420p", str(out)],
                           stdin=subprocess.PIPE)
    kept = fits = 0
    reasons: dict[str, int] = {}
    prev, jitter = None, []
    lw = max(2, W // 640)
    for f in frames:
        buf = dec.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        img = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
        quads = []
        for b, s in zip(f["boxes"], f["scores"]):
            if s < KEEP:
                continue
            kept += 1
            q, why = fit_quad(img, b)
            x0, y0, x1, y1 = map(int, b)
            cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 1)
            if q is not None:
                fits += 1
                quads.append(q)
                cv2.polylines(img, [q.astype(np.int32)], True, (40, 230, 70), lw * 2)
            else:
                reasons[why] = reasons.get(why, 0) + 1
                pw, ph = (x1 - x0) * PAD, (y1 - y0) * PAD
                cv2.rectangle(img, (int(x0 - pw), int(y0 - ph)), (int(x1 + pw), int(y1 + ph)),
                              (255, 140, 0), lw * 2)
        if len(quads) == 1 and prev is not None:          # jitter: one plate, consecutive frames
            diag = np.linalg.norm(quads[0][2] - quads[0][0])
            jitter.append(float(np.abs(quads[0] - prev).sum(1).mean() / diag))
        prev = quads[0] if len(quads) == 1 else None
        label = f"{path.stem}  frame {f['frame']}"
        cv2.rectangle(img, (0, 0), (W, 34 * lw // 2 + 10), (0, 0, 0), -1)
        cv2.putText(img, label, (10, 26 * lw // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * lw / 2 + 0.3,
                    (255, 255, 255), lw)
        enc.stdin.write(img.tobytes())
    enc.stdin.close(); enc.wait(); dec.kill()
    j = sorted(jitter)
    return {"clip": path.stem, "kept_detections": kept, "fit": fits,
            "fit_rate_pct": round(100 * fits / kept, 1) if kept else None,
            "fallback_reasons": reasons,
            "jitter_median_pct_of_diag": round(100 * j[len(j) // 2], 2) if j else None,
            "jitter_p95_pct_of_diag": round(100 * j[int(len(j) * .95)], 2) if j else None}


def main(out: str, clips: list[str]) -> None:
    parts, stats = [], []
    for c in map(Path, clips):
        part = Path(out).parent / f"{c.stem}-quad.mp4"
        s = run_clip(c, part)
        print(json.dumps(s), flush=True)
        stats.append(s); parts.append(part)
    json.dump(stats, open(Path(out).with_suffix(".json"), "w"), indent=1)
    inputs = sum((["-i", str(p)] for p in parts), [])
    graph = "".join(f"[{i}:v]fps=30,setsar=1[v{i}];" for i in range(len(parts)))
    graph += "".join(f"[v{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0[o]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", graph, "-map", "[o]",
                    "-c:v", "h264_nvenc", "-b:v", "8M", "-pix_fmt", "yuv420p", out], check=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
