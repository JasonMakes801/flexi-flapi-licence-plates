"""Student corners on every frame of each clip (kept detections only), smoothed
over the shot as FLAPI would, saved to tracks_student/<clip>.json."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from corner_model import corners, load
from smooth_tracks import smooth_track
KEEP = 0.8
root = Path(sys.argv[1]); model = load(str(root / "models" / "plate_corners_mnv3s.pth"))
(root / "tracks_student").mkdir(exist_ok=True)
for clip in sys.argv[2:]:
    p = root / "footage" / f"{clip}.mp4"
    w, h = [int(x) for x in subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height", "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip().split(",")]
    W = min(w, 1920); H = round(h * W / w / 2) * 2
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(p), "-vf", f"scale={W}:{H}", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    raw = []
    for f in json.load(open(root / "detections" / f"{clip}.json"))["frames"]:
        buf = dec.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        img = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        kept = [b for b, s in sorted(zip(f["boxes"], f["scores"]), key=lambda t: -t[1]) if s >= KEEP]
        raw.append(corners(model, img, kept[:1])[0] if kept else None)
    dec.kill()
    sm = smooth_track(raw)
    def steady(qs):
        m = [np.abs(b - a).max() / np.linalg.norm(b[2] - b[0]) * 100 for a, b in zip(qs, qs[1:]) if a is not None and b is not None]
        return round(float(np.percentile(m, 95)), 2) if m else None
    print(json.dumps({"clip": clip, "p95_corner_jump_raw_pct": steady(raw), "p95_corner_jump_smoothed_pct": steady(sm)}), flush=True)
    json.dump({"raw": [None if q is None else q.tolist() for q in raw],
               "smoothed": [None if q is None else q.tolist() for q in sm]}, open(root / "tracks_student" / f"{clip}.json", "w"))
