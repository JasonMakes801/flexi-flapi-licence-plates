"""Cover Licence Plates without the GUI: the same scan, tracking and shaders as the
menu script, run against flapid (headless, port 1984) or a running app (1985).

It builds a temporary scene from the clips, runs the Plate Finder effect with
FrameAnalysis on the same source-frame grid, and writes each clip's tracks and
generated shader to the output folder, with timings. Good for batches and for
benchmarking a machine.

  PYTHONPATH=<flapi> python plate_cover_headless.py --out OUT clip.mov [clip.mov ...]
"""
import argparse
import json
import os
import sys
import time

os.environ["PLATE_COVER_LIBRARY"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "flapi"))
import flapi                      # noqa: E402
import plate_cover_menu as pr    # noqa: E402


class Progress:                    # stands in for the GUI's ProgressDialog
    def is_cancelled(self):
        return 0

    def set_progress(self, value, message):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1984)
    ap.add_argument("--fps", type=float, default=30000 / 1001)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "detections"), exist_ok=True)
    pr.SHADER_DIR = a.out
    pr.log = lambda *x: print("[plate-cover]", *x, flush=True)

    conn = flapi.Connection(a.host, a.port)
    conn.connect()
    pr.conn = conn
    options = flapi.NewSceneOptions(format="HD 1920x1080", colourspace="FilmLight_TLog_EGamut",
                                    frame_rate=a.fps, field_order=flapi.FIELDORDER_PROGRESSIVE)
    t0 = time.time()
    scene = conn.Scene.temporary_scene(options)
    scene.start_delta("Cover Licence Plates headless")
    for path in a.clips:
        seq = conn.SequenceDescriptor.get_for_file(path)
        shot = scene.insert_sequence(seq, flapi.INSERT_END, None, None, None)
        shot.release(); seq.release()
    scene.end_delta()
    ids = [si.ShotId for si in scene.get_shot_ids()]
    stride = max(1, round(a.fps / pr.SAMPLES_PER_SECOND))
    t1 = time.time()
    results, lengths, failed, scanned = pr.scan(scene, ids, options, stride, Progress(),
                                                os.path.join(a.out, "detections"))
    t2 = time.time()
    summary = []
    for sid, path in zip(ids, a.clips):
        tracks = [pr.smooth(t) for t in pr.merge(pr.link(results[sid]), int(3 * a.fps))]
        per_frame = [pr.fill(t, stride, lengths[sid] - 1) for t in tracks]
        name = os.path.splitext(os.path.basename(path))[0]
        if tracks:
            pr.write_shader("PlateCover_" + name, name, per_frame, lengths[sid])
        plates = [(min(p), max(p)) for p in per_frame]
        summary.append({"clip": name, "frames": lengths[sid], "plates": plates})
        print("%-18s %4d frames  %d plate(s) %s" % (name, lengths[sid], len(plates), plates), flush=True)
    t3 = time.time()
    timing = {"scene_setup_s": round(t1 - t0, 1), "scan_s": round(t2 - t1, 1), "frames_scanned": scanned,
              "ms_per_frame": round((t2 - t1) * 1000 / max(scanned, 1)), "failed": failed,
              "track_and_shaders_s": round(t3 - t2, 2), "stride": stride}
    print(json.dumps(timing), flush=True)
    json.dump({"timing": timing, "clips": summary}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    scene.release()
    conn.close()


if __name__ == "__main__":
    main()
