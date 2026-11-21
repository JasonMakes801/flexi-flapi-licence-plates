"""On the 40 clip frames used for the teacher check: corners from SAM 2.1 Large
and from the student, error between them (% of plate diagonal), and timings.
Run in the SAM 2.1 effect's environment (it has both sam2 and torchvision)."""
import json, subprocess, sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from teacher_test import CROP_LONG, CTX, KEEP, PER_CLIP, frames_at, mask_corners
from corner_model import corners as student_corners, load
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

root = Path(sys.argv[1]); clips = sys.argv[2:]
pred = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt", device="cuda"))
student = load(str(root / "models" / "plate_corners_mnv3s.pth"))
errs, t_student, out = [], [], {}
for clip in clips:
    p = root / "footage" / f"{clip}.mp4"
    w, h = [int(x) for x in subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height", "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip().split(",")]
    W = min(w, 1920); H = round(h * W / w / 2) * 2
    frames = json.load(open(root / "detections" / f"{clip}.json"))["frames"]
    cand = [f for f in frames if any(s >= KEEP for s in f["scores"])]
    pick = {cand[int(k * (len(cand) - 1) / (PER_CLIP - 1))]["frame"] for k in range(PER_CLIP)}
    boxes = {f["frame"]: max(zip(f["scores"], f["boxes"]))[1] for f in cand if f["frame"] in pick}
    ce = []
    for i, img in frames_at(p, pick, W, H):
        x0, y0, x1, y1 = boxes[i]; bw, bh = x1 - x0, y1 - y0
        cx0, cy0 = int(max(0, x0 - CTX * bw)), int(max(0, y0 - CTX * bh * 2))
        cx1, cy1 = int(min(W, x1 + CTX * bw)), int(min(H, y1 + CTX * bh * 2))
        crop = img[cy0:cy1, cx0:cx1]; s = CROP_LONG / max(crop.shape[:2])
        big = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred.set_image(big)
            m, _, _ = pred.predict(box=np.array([(x0-cx0)*s, (y0-cy0)*s, (x1-cx0)*s, (y1-cy0)*s]), multimask_output=False)
        tq = mask_corners(m[0] > 0)
        if tq is None:
            continue
        tq = tq / s + [cx0, cy0]
        torch.cuda.synchronize(); t = time.time()
        sq = student_corners(student, img, [boxes[i]])[0]
        torch.cuda.synchronize(); t_student.append(time.time() - t)
        e = np.linalg.norm(sq - tq, axis=1).mean() / np.linalg.norm(tq[2] - tq[0]) * 100
        ce.append(e); errs.append(e)
    out[clip] = {"median_pct": round(float(np.median(ce)), 2), "max_pct": round(float(np.max(ce)), 2)}
ts = sorted(t_student[1:])
print(json.dumps({"per_clip": out, "all_median_pct": round(float(np.median(errs)), 2),
                  "all_p90_pct": round(float(np.percentile(errs, 90)), 2),
                  "student_ms_per_plate_median": round(1000 * ts[len(ts) // 2], 2)}, indent=1))
