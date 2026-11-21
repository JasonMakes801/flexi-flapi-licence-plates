"""Metadata probe: passes the image through and records everything Baselight
sends with each frame (params, sizes, rects, render and image metadata) to
/tmp/flexi_probe.jsonl, and returns it as the 'probe' metadata key so
FrameAnalysis can read it back. A throwaway diagnostic, not part of the tutorial."""
import json
import sys
import time

import flexi

EFFECT_ID = 'com.fullstate.metadata_probe'
EFFECT_VERSION = 1
FIXED_MB = 64 if sys.platform == 'darwin' else 500


class ProbeEffect(flexi.Effect):

    def __init__(self):
        self.device = None

    def describe_effect(self, effect_id):
        return {
            'process_mode': {'linux': 'cuda_ipc', 'macos': 'shm'},
            'inputs': [{'name': 'src', 'label': 'Source', 'type': 'image', 'format': '3XFLOAT', 'planar': True}],
            'outputs': [{'name': 'out', 'label': 'Result', 'type': 'image', 'format': '3XFLOAT', 'planar': True}],
            'params': [{'name': 'note', 'label': 'Note', 'type': 'float', 'default': 0.0,
                        'range': [0.0, 1.0, 0.01], 'animated': True, 'uilocation': [0, 0]}],
            'help': 'Diagnostic: records what Baselight sends with each frame.',
        }

    def query_vram_requirement(self, effect_id, data):
        frame_mb = data['width'] * data['height'] * 3 * 4 // (1024 * 1024)
        return {'min_mb': FIXED_MB + 2 * frame_mb, 'max_mb': FIXED_MB + 2 * frame_mb}

    def set_vram_limit(self, effect_id, data):
        return 'quit' if int(data['limit_mb']) == 0 and self.device is not None and self.device.type == 'cuda' else {}

    def run_generate(self, effect_id, instance, data):
        import torch
        if self.device is None:
            self.device = self.get_torch_device()
        record = {
            't': time.time(),
            'keys': sorted(data.keys()),
            'params': data.get('params'),
            'width': data.get('width'), 'height': data.get('height'),
            'render_metadata': data.get('metadata'),
            'inputs': {k: {kk: vv for kk, vv in v.items() if kk in ('rect', 'metadata', 'file')}
                       for k, v in data.get('inputs', {}).items()},
            'output_rect': data.get('output', {}).get('rect'),
        }
        with open('/tmp/flexi_probe.jsonl', 'a') as f:
            f.write(json.dumps(record, default=str) + '\n')
        with self.open_input(data['inputs'], 'src', channels=3, planar=True) as (src, irect), \
             self.open_output(data['output'], channels=3, planar=True) as (out, orect):
            self.write_output(out, orect, torch.as_tensor(src).to(self.device), irect)
        return {'metadata': {'probe': json.dumps(record, default=str)}}


if __name__ == '__main__':
    effect = ProbeEffect()
    effect.init([(EFFECT_ID, EFFECT_VERSION)])
    flexi.run()
