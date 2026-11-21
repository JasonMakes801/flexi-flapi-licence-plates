"""Run the plate-corner student on detector boxes: box -> padded crop warped to
256x128 -> heatmaps -> corners -> back to frame pixels."""
from __future__ import annotations
import sys
from pathlib import Path
import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train_corners import OUT_H, OUT_W, CornerNet, crop_quad, soft_argmax, to_tensor  # noqa: E402

_DST = np.float32([[0, 0], [OUT_W, 0], [OUT_W, OUT_H], [0, OUT_H]])


def load(path: str, device: str = "cuda") -> CornerNet:
    m = CornerNet(pretrained=False)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.to(device).eval()


@torch.no_grad()
def corners(model: CornerNet, frame: np.ndarray, boxes: list, device: str = "cuda") -> list[np.ndarray]:
    """frame: HxWx3 uint8 RGB. boxes: [x0,y0,x1,y1] in frame pixels. All plates in one batch."""
    if not boxes:
        return []
    Ms, crops = [], []
    for b in boxes:
        M = cv2.getPerspectiveTransform(crop_quad(b), _DST)
        crops.append(to_tensor(cv2.warpPerspective(frame, M, (OUT_W, OUT_H), borderMode=cv2.BORDER_REPLICATE)))
        Ms.append(M)
    q = soft_argmax(model(torch.stack(crops).to(device))).cpu().numpy() * [OUT_W, OUT_H]
    return [cv2.perspectiveTransform(qi[None].astype(np.float32), np.linalg.inv(M))[0] for qi, M in zip(q, Ms)]
