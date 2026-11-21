"""Render the six tutorial clips with the perspective mosaic applied from the
smoothed corner tracks (tracks/<clip>.json). Clips without a track pass
through untouched.  python mosaic_reel.py review/mosaic-reel.mp4 footage/*.mp4"""
import json, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from mosaic import mosaic_plate

def probe(p):
    w, h, r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(p)],
                             capture_output=True, text=True, check=True).stdout.strip().split(",")
    return int(w), int(h), r

def clip(p: Path, out: Path):
    sw, sh, rate = probe(p)
    W = min(sw, 1920); H = round(sh * W / sw / 2) * 2
    t = Path(os.environ.get("TRACKS", "tracks")) / f"{p.stem}.json"
    track = json.load(open(t))["smoothed"] if t.exists() else []
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(p), "-vf", f"scale={W}:{H}",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", rate, "-i", "-", "-vf", "scale=1280:720",
                            "-c:v", "h264_nvenc", "-b:v", "10M", "-pix_fmt", "yuv420p", str(out)],
                           stdin=subprocess.PIPE)
    i = 0
    while True:
        buf = dec.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        img = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        q = track[i] if i < len(track) else None
        if q is not None:
            img = mosaic_plate(img, np.array(q, np.float32))
        enc.stdin.write(np.ascontiguousarray(img).tobytes())
        i += 1
    enc.stdin.close(); enc.wait(); dec.kill()

def main(out, clips):
    parts = []
    for c in map(Path, clips):
        part = Path(out).parent / f"{c.stem}-mosaic.mp4"
        clip(c, part); parts.append(part); print("rendered", part, flush=True)
    inputs = sum((["-i", str(p)] for p in parts), [])
    g = "".join(f"[{i}:v]fps=30,setsar=1[v{i}];" for i in range(len(parts)))
    g += "".join(f"[v{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0[o]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", g, "-map", "[o]",
                    "-c:v", "h264_nvenc", "-b:v", "10M", "-pix_fmt", "yuv420p", out], check=True)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
