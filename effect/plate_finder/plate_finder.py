"""Plate Finder: finds licence plates and their four corners.

Pixels pass through untouched. The result goes out as the 'plates' metadata
key, with the source file and frame it came from, which a FLAPI script reads
back with FrameAnalysis. The script tracks and smooths the plates and covers
them with a native Baselight shader: this effect only detects.

PyTorch and torchvision only (no OpenCV), so the same code runs on the Linux
and macOS Flexi platforms.
"""
import json
import os
import sys

import flexi

EFFECT_ID = 'com.fullstate.plate_finder'
EFFECT_VERSION = 1
HERE = os.path.dirname(os.path.abspath(__file__))
DET_WEIGHTS = os.path.join(HERE, 'weights', 'plates_frcnn_mnv3.pth')
CORNER_WEIGHTS = os.path.join(HERE, 'weights', 'plate_corners_mnv3s.pth')
FIXED_MB = 600 if sys.platform == 'darwin' else 1200

CROP_W, CROP_H, PAD = 256, 128, 0.25          # corner model input, as trained
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- models

def build_detector():
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    m = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
    return m


def build_corner_net():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import mobilenet_v3_small

    class CornerNet(nn.Module):
        def __init__(self):
            super().__init__()
            f = mobilenet_v3_small(weights=None).features
            self.s8, self.s16 = f[:4], f[4:9]

            def block(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                                     nn.ReLU(inplace=True))
            self.up16, self.fuse8, self.up4 = block(48, 64), block(88, 64), block(64, 48)
            self.head = nn.Conv2d(48, 4, 1)

        def forward(self, x):
            a = self.s8(x)
            b = self.s16(a)
            y = F.interpolate(self.up16(b), size=a.shape[-2:], mode='bilinear', align_corners=False)
            y = self.fuse8(torch.cat([y, a], 1))
            y = F.interpolate(y, scale_factor=2, mode='bilinear', align_corners=False)
            return self.head(self.up4(y))
    return CornerNet()


def soft_argmax(h):
    import torch
    import torch.nn.functional as F
    B, C, hh, ww = h.shape
    p = F.softmax(h.flatten(2), -1).view(B, C, hh, ww)
    xs = (torch.arange(ww, device=h.device, dtype=h.dtype) + .5) / ww
    ys = (torch.arange(hh, device=h.device, dtype=h.dtype) + .5) / hh
    return torch.stack([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1)


# ---------------------------------------------------------------- geometry (torch)

def homography(src, dst):
    """3x3 H with dst ~ H @ src, from four point pairs (4x2 tensors, float64)."""
    import torch
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src.tolist(), dst.tolist()):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        rhs += [u, v]
    h = torch.linalg.solve(torch.tensor(rows, dtype=torch.float64), torch.tensor(rhs, dtype=torch.float64))
    return torch.cat([h, torch.ones(1, dtype=torch.float64)]).view(3, 3)


def apply_h(H, pts):
    """pts N x 2 -> N x 2."""
    import torch
    p = torch.cat([pts, torch.ones_like(pts[:, :1])], 1) @ H.T
    return p[:, :2] / p[:, 2:3]


def sample_quad(img, quad, out_w, out_h):
    """Warp the area inside quad (TL TR BR BL, pixels) of img (3 x H x W) to an
    out_h x out_w rectangle, bilinear, edges replicated."""
    import torch
    import torch.nn.functional as F
    _, H, W = img.shape
    rect = torch.tensor([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=torch.float64)
    Hm = homography(rect, quad.double())                          # rect -> image
    ys, xs = torch.meshgrid(torch.arange(out_h, dtype=torch.float64) + .5,
                            torch.arange(out_w, dtype=torch.float64) + .5, indexing='ij')
    src = apply_h(Hm, torch.stack([xs.flatten(), ys.flatten()], 1))
    # Clamp to pixel centres: replicates the edges (MPS has no 'border' padding).
    gx = (src[:, 0].clamp(0.5, W - 0.5) / W) * 2 - 1
    gy = (src[:, 1].clamp(0.5, H - 0.5) / H) * 2 - 1
    grid = torch.stack([gx, gy], 1).view(1, out_h, out_w, 2)
    return F.grid_sample(img[None], grid.to(img.device, img.dtype), mode='bilinear',
                         padding_mode='zeros', align_corners=False)[0]


# ---------------------------------------------------------------- effect

class PlateFinder(flexi.Effect):

    def __init__(self):
        self.device = None
        self.detector = None
        self.corner_net = None

    def describe_effect(self, effect_id):
        return {
            'process_mode': {'linux': 'cuda_ipc', 'macos': 'shm'},
            'inputs': [{'name': 'src', 'label': 'Source', 'type': 'image', 'format': '3XFLOAT', 'planar': True}],
            'outputs': [{'name': 'out', 'label': 'Result', 'type': 'image', 'format': '3XFLOAT', 'planar': True}],
            'roi_sensitive': True,
            'params': [
                {'name': 'threshold', 'label': 'Threshold', 'type': 'float', 'default': 0.8,
                 'range': [0.1, 1.0, 0.01], 'animated': False,
                 'tooltip': 'Detector score a plate needs.', 'uilocation': [0, 0]},
                {'name': '_colourspace_src', 'label': 'Colour Space', 'type': 'enum',
                 'default': 'sRGB_Display', 'uilocation': [0, 1],
                 'tooltip': 'The detector was trained on display sRGB.',
                 'values': [{'value': 'sRGB_Display', 'label': ''}, {'value': 'Input', 'label': ''},
                            {'value': 'Auto', 'label': ''}]},
            ],
            'help': ('Finds licence plates for the Cover Licence Plates FLAPI script. The picture passes '
                     'through unchanged: results go out as *plates* metadata.'),
        }

    def query_vram_requirement(self, effect_id, data):
        frame_mb = data['width'] * data['height'] * 3 * 4 // (1024 * 1024)
        return {'min_mb': FIXED_MB + 3 * frame_mb, 'max_mb': FIXED_MB + 3 * frame_mb}

    def set_vram_limit(self, effect_id, data):
        if int(data['limit_mb']) == 0 and self.device is not None:
            if self.device.type == 'cuda':
                return 'quit'
            if self.device.type == 'mps':
                import torch
                self.detector = self.corner_net = None
                torch.mps.empty_cache()
        return {}

    # -- analyse

    def load_models(self):
        import torch
        det = build_detector()
        det.load_state_dict(torch.load(DET_WEIGHTS, map_location='cpu', weights_only=True))
        cn = build_corner_net()
        cn.load_state_dict(torch.load(CORNER_WEIGHTS, map_location='cpu', weights_only=True))
        det.eval()
        if self.device.type == 'mps':
            # The convolutions are fast on the Apple GPU, the detector's second
            # stage (proposals, NMS, RoIAlign) is far faster on the CPU.
            det.backbone.to(self.device)
        else:
            det.to(self.device)
        self.detector, self.corner_net = det, cn.to(self.device).eval()

    def detect(self, img):
        """img 3 x H x W, 0..1 sRGB on the CPU. Returns [(score, box, corners)]."""
        import torch
        det = self.detector
        il, _ = det.transform([img])
        feats = det.backbone(il.tensors.to(self.device))
        if self.device.type == 'mps':
            feats = {k: v.cpu() for k, v in feats.items()}
            il.tensors = il.tensors.cpu()
        props, _ = det.rpn(il, feats)
        dets, _ = det.roi_heads(feats, props, il.image_sizes)
        return det.transform.postprocess(dets, il.image_sizes, [img.shape[-2:]])[0]

    def corners(self, img, boxes):
        import torch
        if not len(boxes):
            return []
        crops, quads = [], []
        mean = torch.tensor(MEAN).view(3, 1, 1)
        std = torch.tensor(STD).view(3, 1, 1)
        for x0, y0, x1, y1 in boxes.tolist():
            pw, ph = (x1 - x0) * PAD, (y1 - y0) * PAD
            q = torch.tensor([[x0 - pw, y0 - ph], [x1 + pw, y0 - ph], [x1 + pw, y1 + ph], [x0 - pw, y1 + ph]])
            quads.append(q)
            crops.append((sample_quad(img, q, CROP_W, CROP_H) - mean) / std)
        pred = soft_argmax(self.corner_net(torch.stack(crops).to(self.device))).cpu().double()
        out = []
        rect = torch.tensor([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=torch.float64)
        for q, p in zip(quads, pred):
            out.append(apply_h(homography(rect, q.double()), p))  # crop coords -> frame px
        return out

    def analyse(self, data, img, rect):
        import torch
        if self.detector is None:
            self.load_models()
        thr = float(data['params'].get('threshold', 0.8))
        with torch.inference_mode():
            r = self.detect(img)
            keep = r['scores'] >= thr
            boxes, scores = r['boxes'][keep].cpu(), r['scores'][keep].cpu()
            quads = self.corners(img, boxes)
        ox, oy = rect['left'], rect['top']
        plates = [{'score': round(float(s), 4),
                   'box': [round(v, 2) for v in (b + torch.tensor([ox, oy, ox, oy])).tolist()],
                   'corners': [[round(x + ox, 2), round(y + oy, 2)] for x, y in q.tolist()]}
                  for s, b, q in zip(scores, boxes, quads)]
        return plates


    def run_generate(self, effect_id, instance, data):
        import torch
        if self.device is None:
            self.device = self.get_torch_device()
        meta = data['inputs']['src:0'].get('metadata', {})
        clip, _, _ = meta.get('ImageName', '').rpartition(':')
        with self.open_input(data['inputs'], 'src', channels=3, planar=True) as (src, irect), \
             self.open_output(data['output'], channels=3, planar=True) as (out, orect):
            image = torch.as_tensor(src).to(self.device)
            plates = self.analyse(data, image.float().clamp(0, 1).cpu(), irect)
            self.write_output(out, orect, image, irect)
        result = {'clip': clip, 'frame': meta.get('ImageFrame', ''), 'width': data['width'],
                  'height': data['height'], 'plates': plates}
        return {'metadata': {'plates': json.dumps(result)}}


if __name__ == '__main__':
    effect = PlateFinder()
    effect.init([(EFFECT_ID, EFFECT_VERSION)])
    flexi.run()
