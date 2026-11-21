"""Contact sheet of SAM2 corner labels by quality band, to choose a cut-off."""
import json, random, sys
import cv2, numpy as np
random.seed(1)
r = [json.loads(l) for l in open("labels/train-corners.jsonl")]
ok = [x for x in r if x["corners"]]
bands = {"pass": [x for x in ok if x["quad_iou"] >= .85 and x["sam_score"] >= .9],
         "iou 0.70-0.85": [x for x in ok if .70 <= x["quad_iou"] < .85 and x["sam_score"] >= .9],
         "iou < 0.70": [x for x in ok if x["quad_iou"] < .70],
         "score < 0.9": [x for x in ok if x["sam_score"] < .9]}
rows = []
for name, xs in bands.items():
    print(name, len(xs))
    tiles = []
    for x in random.sample(xs, min(8, len(xs))):
        img = cv2.imread(f"openimages/images/train/{x['image']}.jpg")
        x0, y0, x1, y1 = x["box"]; bw, bh = x1 - x0, y1 - y0
        cx0, cy0 = int(max(0, x0 - .6 * bw)), int(max(0, y0 - 1.2 * bh))
        cx1, cy1 = int(min(img.shape[1], x1 + .6 * bw)), int(min(img.shape[0], y1 + 1.2 * bh))
        crop = img[cy0:cy1, cx0:cx1].copy()
        s = 240 / max(crop.shape[:2]); crop = cv2.resize(crop, None, fx=s, fy=s)
        q = (np.array(x["corners"]) - [cx0, cy0]) * s
        cv2.polylines(crop, [q.astype(np.int32)], True, (70, 230, 40), 2)
        t = np.zeros((180, 240, 3), np.uint8); h, w = crop.shape[:2]
        t[:min(h, 180), :w] = crop[:180]
        cv2.putText(t, f"{name[:9]} iou {x['quad_iou']:.2f} s {x['sam_score']:.2f}", (4, 174),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
        tiles.append(t)
    while len(tiles) < 8:
        tiles.append(np.zeros((180, 240, 3), np.uint8))
    rows.append(np.hstack(tiles))
cv2.imwrite("review/label-bands.jpg", np.vstack(rows))
