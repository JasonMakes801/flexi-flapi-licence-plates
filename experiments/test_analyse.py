"""Smoke test: Plate Redact in analyse mode through FrameAnalysis, sparse frames."""
import json, sys, time
import flapi
clip, stride = sys.argv[1], int(sys.argv[2])
conn = flapi.Connection("localhost", 1985); conn.connect()
scene = conn.Scene.temporary_scene(flapi.NewSceneOptions(format="HD 1920x1080",
        colourspace="FilmLight_TLog_EGamut", frame_rate=24.0, field_order=flapi.FIELDORDER_PROGRESSIVE))
scene.start_delta("setup")
seq = conn.SequenceDescriptor.get_for_file(clip)
shot = scene.insert_sequence(seq, flapi.INSERT_END, None, None, None)
shot.insert_flexi_layer("com.fullstate.plate_redact", 1, {"mode": 0})
shot.release(); seq.release(); scene.end_delta()
si = scene.get_shot_ids()[0]
frames = list(range(si.StartFrame, si.EndFrame, stride))
cur = conn.Cursor.create(scene); fa = conn.FrameAnalysis.create()
t0 = time.time(); fa.add_frames(cur, frames); got = {}
while len(got) < len(frames) and time.time() - t0 < 600:
    time.sleep(0.05)
    for e in fa.get_completed_frames("plates", 1):
        got[int(e["frame"])] = e
dt = time.time() - t0
fails = [f for f, e in got.items() if e["failed"]]
hits = [f for f, e in got.items() if not e["failed"] and e["result"]]
print("%d frames in %.1fs (%.0f ms/frame), %d with plates, %d failed %s" % (len(got), dt, dt*1000/len(got), len(hits), len(fails), [got[f]["error"] for f in fails[:2]]))
for f in sorted(got)[:4]: print(f, got[f]["result"])
cur.release(); fa.release(); scene.release(); conn.close()
