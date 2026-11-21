"""Write a plate track into a Baselight BLG as shape keyframes.

FLAPI can load a BLG onto a shot (Shot.insert_blg_stack) but has no way to
write one. So we start from a template BLG exported from Baselight (a
four-point shape with a blur inside it) and rewrite the shape's point
values as keyframes. The stack is ICI text stored in the EXR header
attribute 'uk.ltd.filmlight.blg'.

Format (worked out from a template exported with two keys):
  value record   GM_Bezier1dInterp 2:gm 1 0 0 <f|t> <default hex> <len>:<curve>
  static curve   6 0 0 0 0 -1 0.001 <value>
  keyed curve    6 0 <n> (<time s> <value> <h1> <h2> <h3> <h4>) * n 0 2 -1 0.001 <default>
  times are seconds from the start of the shot; x and y are pixels / frame width,
  from the top left. Each shape point has 6 values: x, y and two tangent handles.

usage: blg_from_track.py template.blg.exr track.json clip_path out.blg.exr [fps] [step]
"""
from __future__ import annotations

import json
import re
import struct
import sys

HANDLES = "3.141592653589793116 0.78411745078411776433 0 0.78411745078411776433"
# Template point order is TL, BL, BR, TR; our track's is TL, TR, BR, BL.
TRACK_INDEX = [0, 3, 2, 1]


def read_exr(path):
    b = open(path, "rb").read()
    i, attrs = 8, []
    while b[i] != 0:
        n = b[i:b.index(b"\0", i)]; i += len(n) + 1
        t = b[i:b.index(b"\0", i)]; i += len(t) + 1
        sz = struct.unpack("<i", b[i:i + 4])[0]; i += 4
        attrs.append([n, t, b[i:i + sz]]); i += sz
    return b, attrs, i + 1                              # header end (after the null)


def write_exr(src, attrs, header_end, path):
    a = {n: v for n, t, v in attrs}
    comp = a[b"compression"][0]
    lines = {0: 1, 1: 1, 2: 1, 3: 16, 4: 32, 5: 16, 6: 32, 7: 16, 8: 32, 9: 256}[comp]
    xmin, ymin, xmax, ymax = struct.unpack("<4i", a[b"dataWindow"])
    nchunks = -(-(ymax - ymin + 1) // lines)
    head = src[:8] + b"".join(n + b"\0" + t + b"\0" + struct.pack("<i", len(v)) + v
                              for n, t, v in attrs) + b"\0"
    delta = len(head) - header_end
    table = struct.unpack(f"<{nchunks}Q", src[header_end:header_end + 8 * nchunks])
    table = struct.pack(f"<{nchunks}Q", *(o + delta for o in table))
    open(path, "wb").write(head + table + src[header_end + 8 * nchunks:])


def curve_record(default: float, keys: list[tuple[float, float]]) -> str:
    body = "6 0 %d %s 0 2 -1 0.0010000000000000000208 %r " % (
        len(keys), " ".join("%r %r %s" % (t, v, HANDLES) for t, v in keys), default)
    return "t %s %d:%s" % (struct.pack(">d", default).hex(), len(body), body)


def main(template, track_path, clip, out, fps=30000 / 1001, step=2):
    src, attrs, header_end = read_exr(template)
    blg_attr = next(x for x in attrs if x[0] == b"uk.ltd.filmlight.blg")
    text = blg_attr[2].decode()
    width = 1920.0
    frames = json.load(open(track_path))["clips"][clip]
    nums = sorted(int(f) for f in frames)
    nums = [f for f in nums if f % step == 0 or f == nums[-1]]

    # The shape: the BEZ_Bezier2dInterp record lists its value records.
    m = re.search(r'\((\d+)\)="18:BEZ_Bezier2dInterp 3:bez 1 25 (\d+) ((?:\d+ ){24})', text)
    value_ids = [int(v) for v in m.group(3).split()]             # 24 values: 4 points x 6
    for p in range(4):
        for axis in range(2):
            rid = value_ids[p * 6 + axis]
            keys = [(f / fps, frames[str(f)][0][TRACK_INDEX[p]][axis] / width) for f in nums]
            pat = re.compile(r'(\(%d\)="17:GM_Bezier1dInterp 2:gm 1 0 0 )[ft] \w+ \d+:.*?(\s*",?)$' % rid, re.M)
            text, n = pat.subn(lambda mm: mm.group(1) + curve_record(keys[0][1], keys) + mm.group(2), text)
            assert n == 1, (rid, n)
    blg_attr[2] = text.encode()
    write_exr(src, attrs, header_end, out)
    print("wrote", out, "keys per value:", len(nums), "frames", nums[0], "-", nums[-1])


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], *(float(x) for x in a[4:5]), *(int(x) for x in a[5:6]))
