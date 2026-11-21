"""Burn the detector's results into the clips for review, as one reel.

Green box: kept (score >= KEEP). Yellow box: seen but ignored (below KEEP).
A frame with nothing kept says "no detection". Uses detections/<clip>.json
from run_on_clips.py.

    python review_reel.py out/review.mp4 footage/a.mp4 footage/b.mp4 ...
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

KEEP = 0.8
W, H = 1280, 720
DET_MAX_W = 1920           # run_on_clips.py detected at min(source width, 1920)
FONT = "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"
GREEN, YELLOW, WHITE = (40, 220, 70), (255, 200, 0), (255, 255, 255)


def probe(path: Path) -> tuple[int, int, str]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout.strip().split(",")
    return int(out[0]), int(out[1]), out[2]


def render_clip(path: Path, out: Path) -> None:
    src_w, _, rate = probe(path)
    scale = W / min(src_w, DET_MAX_W)
    frames = json.load(open(f"detections/{path.stem}.json"))["frames"]
    big, small = ImageFont.truetype(FONT, 26), ImageFont.truetype(FONT, 20)
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={W}:{H}",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", rate, "-i", "-", "-c:v", "h264_nvenc",
                            "-b:v", "8M", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    for f in frames:
        buf = dec.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        img = Image.frombytes("RGB", (W, H), buf)
        d = ImageDraw.Draw(img)
        kept = 0
        for b, s in zip(f["boxes"], f["scores"]):
            x0, y0, x1, y1 = (v * scale for v in b)
            col = GREEN if s >= KEEP else YELLOW
            kept += s >= KEEP
            d.rectangle([x0, y0, x1, y1], outline=col, width=4)
            label = f"plate {s:.2f}" if s >= KEEP else f"ignored {s:.2f}"
            tw = d.textlength(label, font=small)
            ty = y0 - 26 if y0 > 30 else y1 + 4
            d.rectangle([x0, ty, x0 + tw + 10, ty + 24], fill=col)
            d.text((x0 + 5, ty + 1), label, fill=(0, 0, 0), font=small)
        d.rectangle([0, 0, W, 44], fill=(0, 0, 0))
        status = f"{kept} plate{'s' if kept != 1 else ''} kept" if kept else "no detection"
        d.text((14, 8), f"{path.stem}   frame {f['frame']}", fill=WHITE, font=big)
        d.text((W - 14 - d.textlength(status, font=big), 8), status,
               fill=GREEN if kept else WHITE, font=big)
        enc.stdin.write(img.tobytes())
    enc.stdin.close(); enc.wait(); dec.kill()


def main(out: str, clips: list[str]) -> None:
    parts = []
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    for c in map(Path, clips):
        part = Path(out).parent / f"{c.stem}-review.mp4"
        render_clip(c, part)
        parts.append(part)
        print("rendered", part, flush=True)
    inputs = sum((["-i", str(p)] for p in parts), [])
    graph = "".join(f"[{i}:v]fps=30,setsar=1[v{i}];" for i in range(len(parts)))
    graph += "".join(f"[v{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0[out]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", graph, "-map", "[out]",
                    "-c:v", "h264_nvenc", "-b:v", "8M", "-pix_fmt", "yuv420p", out], check=True)
    print("reel", out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
