"""Probe test: temporary scene with two clips, the metadata-probe Flexi layer
on each shot, FrameAnalysis on a few frames per shot. Prints what the effect
received and what FrameAnalysis returned. Standalone, against the running app."""
import json, sys, time
import flapi

CLIPS = sys.argv[1:] or ["/Volumes/SSD/plate-redact/footage/pexels-37508953.mp4",
                         "/Volumes/SSD/plate-redact/footage/mixkit-4191.mp4"]
conn = flapi.Connection("localhost", 1985); conn.connect()
opts = flapi.NewSceneOptions(format="HD 1920x1080", colourspace="FilmLight_TLog_EGamut",
                             frame_rate=24.0, field_order=flapi.FIELDORDER_PROGRESSIVE)
scene = conn.Scene.temporary_scene(opts)
scene.start_delta("Probe setup")
for path in CLIPS:
    seq = conn.SequenceDescriptor.get_for_file(path)
    shot = scene.insert_sequence(seq, flapi.INSERT_END, None, None, None)
    layer = shot.insert_flexi_layer("com.fullstate.metadata_probe", 1, {})
    print("inserted probe layer", layer, "on shot", shot.get_id())
    shot.release(); seq.release()
scene.end_delta()
frames = []
for si in scene.get_shot_ids():
    frames += [si.StartFrame, si.StartFrame + 12, si.StartFrame + 24]
print("shots:", [(si.ShotId, si.StartFrame, si.EndFrame) for si in scene.get_shot_ids()], "frames:", frames)
cursor = conn.Cursor.create(scene)
fa = conn.FrameAnalysis.create()
t0 = time.time()
fa.add_frames(cursor, frames)
got = {}
while len(got) < len(frames) and time.time() - t0 < 120:
    time.sleep(0.1)
    for e in fa.get_completed_frames("probe", 1):
        got[int(e["frame"])] = e
print("FrameAnalysis: %d/%d frames in %.1fs" % (len(got), len(frames), time.time() - t0))
for f in sorted(got):
    e = got[f]
    r = e.get("result")
    print("frame", f, "failed" if e.get("failed") else "ok", e.get("error") or "",
          "| render_metadata:", (r or {}).get("render_metadata"), "| input metadata:",
          {k: v.get("metadata") for k, v in ((r or {}).get("inputs") or {}).items()})
cursor.release(); fa.release(); scene.release(); conn.close()
