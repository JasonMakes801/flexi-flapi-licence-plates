"""Cover Licence Plates: cover licence plates on the selected shots.

A Baselight App Script (UI). Adds "Cover Licence Plates" to the Shots view menu.

1. Scan    Copy the selected shots into a scratch scene with the Plate Finder
           Flexi effect on them, and run it with FrameAnalysis on about five
           frames per second (sparse, not every frame).
2. Track   Link each shot's detections into plates, drop one-off hits, smooth
           the boxes over time, and fill in the frames between samples.
3. Cover   For each shot with plates, write a shader with the track built in
           and insert it as a Shader layer: Baselight renders the mosaic.
           Shots without plates are left alone.
4. Report  A mark where each plate first appears, a summary dialog, and the
           tracks and a CSV report on disk.

Data stays data: the tracks are JSON next to the report; the shader is
generated from them, because a shader can't read files.
"""
import csv
import hashlib
import json
import os
import sys
import time

import flapi

EFFECT_ID, EFFECT_VERSION = "com.fullstate.plate_finder", 1
SAMPLES_PER_SECOND = 5          # scan density
MIN_SAMPLES = 3                 # a plate must appear in this many samples (~0.5 s): drops one-off signs
MAX_MISSES = 1                  # samples a plate may be missed and still be the same track
SHADER_DIR = "/vol/.support/shaders"
OUT_DIR = os.path.expanduser("~/PlateCover")
LAYER_KEY = "PlateCoverShaderLayer"

# Inside Baselight this runs as an App Script and registers its menu item (bottom).
# plate_cover_headless.py imports it as a library instead, with PLATE_COVER_LIBRARY=1.
AS_LIBRARY = os.environ.get("PLATE_COVER_LIBRARY") == "1"
conn = None if AS_LIBRARY else flapi.Connection.get()
app = None if AS_LIBRARY else conn.Application.get()


def log(*a):
    print("[plate-cover]", *a, flush=True)


# ------------------------------------------------------------ tracking

def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def near(qa, qb):
    """Same plate in the next sample: overlapping, or its centre moved less
    than one and a half plate widths."""
    a, b = box(qa), box(qb)
    if iou(a, b) > 0.1:
        return True
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    return ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5 < 1.5 * (a[2] - a[0])


def quad(plate):
    """The plate's four corners (TL, TR, BR, BL) as 8 numbers."""
    return [v for xy in plate["corners"] for v in xy]


def box(q):
    """Axis-aligned box of a quad, used only to link detections over time."""
    return [min(q[0::2]), min(q[1::2]), max(q[0::2]), max(q[1::2])]


def link(samples):
    """samples: [(frame, [box, ...])] in frame order. Returns tracks, each
    a list of (frame, box), one per sample the plate was seen in."""
    tracks, live = [], []                       # live: (track, sample index last seen)
    for si, (frame, boxes) in enumerate(samples):
        free = list(boxes)
        still = []
        for track, last in live:
            if si - last > MAX_MISSES + 1:
                continue                         # lost: the track ends
            prev = track[-1][1]
            match = next((b for b in free if near(prev, b)), None)
            if match is not None:
                free.remove(match)
                track.append((frame, match))
                last = si
            still.append((track, last))
        for b in free:                           # new plates
            t = [(frame, b)]
            tracks.append(t)
            still.append((t, si))
        live = still
    return [t for t in tracks if len(t) >= MIN_SAMPLES]


def smooth(track):
    """Centred median of 3 then mean of 3 over the samples, per coordinate.
    A sample with no evenly spaced neighbour on each side (the ends of a track
    and of an occlusion) keeps its value: averaging it with one side only would
    drag the cover off a moving plate."""
    frames = [f for f, _ in track]
    inside = [0 < i < len(frames) - 1 and frames[i] - frames[i - 1] == frames[i + 1] - frames[i]
              for i in range(len(frames))]

    def run(vals, fn):
        return [fn(vals[i - 1:i + 2]) if inside[i] else vals[i] for i in range(len(vals))]
    med = lambda w: sorted(w)[1]
    mean = lambda w: sum(w) / 3
    cols = [run(run([b[k] for _, b in track], med), mean) for k in range(8)]
    return [(f, [cols[k][i] for k in range(8)]) for i, f in enumerate(frames)]


def merge(tracks, max_gap_frames):
    """Join tracks that are the same plate seen again after an occlusion:
    one ends, the other starts within max_gap_frames, near where it ended."""
    tracks = sorted(tracks, key=lambda t: t[0][0])
    out = []
    for t in tracks:
        host = next((o for o in out if 0 < t[0][0] - o[-1][0] <= max_gap_frames
                     and near(o[-1][1], t[0][1])), None)
        if host is not None:
            host.extend(t)
        else:
            out.append(list(t))
    return out


def fill(track, stride, last_frame):
    """Per-frame boxes: linear between neighbouring samples. Where samples
    were missed (an occlusion), the gap stays empty: the shader's Hold
    Before and Hold After controls cover it if the colourist wants. Each run of samples is
    extended by one sample interval at both ends, since the plate may be
    there on frames the scan didn't look at."""
    out = {}
    # Lead-in: the plate appeared somewhere after the previous (missed) sample,
    # so cover one sample interval before each run of samples starts.
    starts = [track[0]] + [b for a, b in zip(track, track[1:]) if b[0] - a[0] > stride]
    for f_start, b_start in starts:
        for f in range(max(0, f_start - stride + 1), f_start):
            out[f] = b_start
    for (f0, b0), (f1, b1) in zip(track, track[1:]):
        if f1 - f0 <= stride:
            for f in range(f0, f1):
                t = (f - f0) / (f1 - f0)
                out[f] = [b0[k] + (b1[k] - b0[k]) * t for k in range(8)]
        else:
            for f in range(f0, min(f1, f0 + stride)):
                out[f] = b0
    f_end, b_end = track[-1]
    for f in range(f_end, min(last_frame, f_end + stride - 1) + 1):
        out[f] = b_end
    return out


# ------------------------------------------------------------ shader

SHADER_XML = """<ShaderNodePreset SupportsAdaptiveDegradation="0"
   Description="Covers the licence plates found by the Cover Licence Plates script ({title}). The track is built in. Offset moves the cover, Padding enlarges it, Hold Before and Hold After extend it in time, Overlay shows the tracked boxes."
   Name="Plate Cover {title}">
   <Shader OutputBitDepth="Output" Index="1">
      <Uniform Index="0" NoInput="Error" Tooltip="" DisplayName="front" Mipmaps="False" GL_TEXTURE_MAG_FILTER="GL_NEAREST" GL_TEXTURE_MIN_FILTER="GL_NEAREST" Type="sampler2D" Name="front">
      </Uniform>
      <Uniform ResDependent="None" Inc="0.5" Tooltip="Move the cover, in pixels" Row="0" Col="0" Page="0" DisplayName="Offset" Type="vec2" Name="offset">
         <SubUniform ResDependent="None" Max="400.0" Min="-400.0" Default="0.0"></SubUniform>
         <SubUniform ResDependent="None" Max="400.0" Min="-400.0" Default="0.0"></SubUniform>
      </Uniform>
      <Uniform ResDependent="None" Max="1.0" Min="0.0" Default="0.15" Inc="0.01" Tooltip="Extra cover around the plate, as a fraction of its size" Row="1" Col="0" Page="0" DisplayName="Padding" Type="float" Name="padding">
      </Uniform>
      <Uniform ResDependent="None" Max="20.0" Min="2.0" Default="12.0" Inc="0.5" Tooltip="Mosaic blocks across the plate's width, whatever its size" Row="2" Col="0" Page="0" DisplayName="Blocks Across" Type="float" Name="blocks">
      </Uniform>
      <Uniform ResDependent="None" Max="50.0" Min="0.0" Default="6.0" Inc="0.5" Tooltip="Soft edge width in pixels" Row="3" Col="0" Page="0" DisplayName="Feather" Type="float" Name="feather">
      </Uniform>
      <Uniform ResDependent="None" Max="1.0" Min="0.0" Default="1.0" Inc="0.01" Tooltip="Strength of the cover" Row="0" Col="1" Page="0" DisplayName="Opacity" Type="float" Name="opacity">
      </Uniform>
      <Uniform ResDependent="None" Max="240.0" Min="0.0" Default="0.0" Inc="1.0" Tooltip="Cover this many frames before each detection starts, at its first position" Row="1" Col="1" Page="0" DisplayName="Hold Before" Type="float" Name="hold_before">
      </Uniform>
      <Uniform ResDependent="None" Max="240.0" Min="0.0" Default="0.0" Inc="1.0" Tooltip="Keep the cover this many frames after each detection ends, at its last position" Row="2" Col="1" Page="0" DisplayName="Hold After" Type="float" Name="hold_after">
      </Uniform>
      <Uniform ResDependent="None" Default="false" Tooltip="Draw the tracked boxes" Row="4" Col="0" Page="0" DisplayName="Overlay" Type="bool" Name="overlay">
      </Uniform>
   </Shader>
   <Page Name="Plate Cover" Page="0">
   </Page>
</ShaderNodePreset>
"""

SHADER_GLSL = """// Plate Cover {title}: generated by the Cover Licence Plates script.
// {nplates} plate(s) over {nframes} frames. For frame f and plate k,
// Q[(f * NPLATES + k) * 2] is TL.xy TR.xy and the next entry BR.xy BL.xy,
// in pixels from the top left. x below -9000 means not detected.
uniform sampler2D front;
uniform vec2 offset;
uniform float padding, blocks, feather, opacity, hold_before, hold_after;
uniform bool overlay;

const int NFRAMES = {nframes};
const int NPLATES = {nplates};
const vec4 Q[{nvec}] = vec4[{nvec}](
{rows}
);

bool has(int f, int k) {{ return Q[(f * NPLATES + k) * 2].x > -9000.0; }}

// signed distance from p to the edge a->b, positive inside (corners clockwise on screen)
float side(vec2 p, vec2 a, vec2 b) {{
    vec2 e = b - a;
    return (e.x * (p.y - a.y) - e.y * (p.x - a.x)) / max(length(e), 0.001);
}}

void main(void)
{{
    vec2 dims = vec2(adsk_result_w, adsk_result_h);
    vec2 uv = gl_TexCoord[0].xy;
    vec4 val = texture2D(front, uv);
    int f = int(adsk_time) - 1;
    if (f < 0 || f >= NFRAMES) {{ gl_FragColor = val; return; }}
    vec2 p = vec2(uv.x * dims.x, (1.0 - uv.y) * dims.y);   // from the top left

    float m = 0.0;
    float block = 0.0;                                       // from the plate that covers this pixel most
    bool edge = false;
    for (int k = 0; k < NPLATES; k++) {{
        int src = f;
        if (!has(f, k)) {{
            // no detection: the nearest one within Hold After (earlier) or Hold Before (later)
            src = -1;
            for (int j = 1; j <= 240; j++) {{
                if (float(j) > max(hold_before, hold_after)) break;
                if (float(j) <= hold_after && f - j >= 0 && has(f - j, k)) {{ src = f - j; break; }}
                if (float(j) <= hold_before && f + j < NFRAMES && has(f + j, k)) {{ src = f + j; break; }}
            }}
            if (src < 0) continue;
        }}
        vec4 q0 = Q[(src * NPLATES + k) * 2];
        vec4 q1 = Q[(src * NPLATES + k) * 2 + 1];
        vec2 c0 = q0.xy, c1 = q0.zw, c2 = q1.xy, c3 = q1.zw;
        vec2 ctr = (c0 + c1 + c2 + c3) * 0.25;
        float g = 1.0 + 2.0 * padding;                      // grow about the centre
        c0 = ctr + (c0 - ctr) * g + offset; c1 = ctr + (c1 - ctr) * g + offset;
        c2 = ctr + (c2 - ctr) * g + offset; c3 = ctr + (c3 - ctr) * g + offset;
        float d = min(min(side(p, c0, c1), side(p, c1, c2)), min(side(p, c2, c3), side(p, c3, c0)));
        float fe = max(feather, 0.001);
        float mk = opacity * clamp(d / fe + 0.5, 0.0, 1.0);
        if (mk > m) {{
            m = mk;
            float width = 0.5 * (length(q0.zw - q0.xy) + length(q1.xy - q1.zw));   // plate width, unpadded
            block = max(4.0, width / max(blocks, 1.0));
        }}
        edge = edge || abs(d) < 2.0;
    }}
    if (m > 0.0) {{
        vec2 cell = floor(p / block) * block;                // screen-aligned block
        vec3 sum = vec3(0.0);
        for (int j = 0; j < 4; j++) {{
            for (int i = 0; i < 4; i++) {{
                vec2 s = cell + (vec2(float(i), float(j)) + 0.5) * block / 4.0;
                sum += texture2D(front, clamp(vec2(s.x / dims.x, 1.0 - s.y / dims.y), 0.0, 1.0)).rgb;
            }}
        }}
        val.rgb = mix(val.rgb, sum / 16.0, m);
    }}
    if (overlay && edge) val.rgb = vec3(1.0, 0.6, 0.0);
    gl_FragColor = val;
}}
"""


def write_shader(base, title, per_frame, nframes):
    """per_frame: one dict per plate, frame -> 8 corner values."""
    rows = []
    for f in range(nframes):
        for plate in per_frame:
            q = plate.get(f)
            if q:
                rows.append("    vec4(%.1f, %.1f, %.1f, %.1f), vec4(%.1f, %.1f, %.1f, %.1f)" % tuple(q))
            else:
                rows.append("    vec4(-9999.0), vec4(-9999.0)")
    with open(os.path.join(SHADER_DIR, base + ".xml"), "w") as fh:
        fh.write(SHADER_XML.format(title=title))
    with open(os.path.join(SHADER_DIR, base + ".glsl"), "w") as fh:
        fh.write(SHADER_GLSL.format(title=title, nframes=nframes, nplates=len(per_frame),
                                    nvec=2 * len(rows), rows=",\n".join(rows)))


# ------------------------------------------------------------ Baselight

def scene_options(scene):
    settings = scene.get_scene_settings()
    try:
        v = settings.get(["WorkingFormat", "WorkingColourSpace", "WorkingFrameRate", "WorkingFieldOrder"])
    finally:
        settings.release()
    return flapi.NewSceneOptions(format=v["WorkingFormat"], colourspace=v["WorkingColourSpace"],
                                 frame_rate=v["WorkingFrameRate"], field_order=v["WorkingFieldOrder"]), \
        float(v["WorkingFrameRate"])


def load_cache(path):
    try:
        with open(path) as fh:
            return {int(k): v for k, v in json.load(fh)["frames"].items()}
    except (OSError, ValueError, KeyError):
        return {}


def scan(scene, shot_ids, options, stride, progress, cache_dir):
    """Detections for the shots, sampled on a fixed grid of source frames
    (every stride-th), so a trimmed or cut shot reuses what earlier runs
    found. Only grid frames missing from the per-clip cache are analysed.
    Returns {shot id: [(frame within shot, [quad, ...])]}, shot lengths,
    failed count and frames analysed, or None for the first if cancelled."""
    shots, caches = {}, {}
    for si in scene.get_shot_ids():
        if si.ShotId not in shot_ids:
            continue
        shot = scene.get_shot(si.ShotId)
        op = shot.get_sequence_op(0, "")
        try:
            clip = os.path.basename(op.get_filename())
            src0 = int(shot.get_src_start_frame())
        finally:
            op.release(); shot.release()
        n = int(si.EndFrame - si.StartFrame)
        grid = [f for f in range(src0, src0 + n) if f % stride == 0]
        if not grid or grid[-1] != src0 + n - 1:
            grid.append(src0 + n - 1)
        shots[si.ShotId] = (clip, src0, n, grid)
        if clip not in caches:
            caches[clip] = load_cache(os.path.join(cache_dir, clip + ".json"))
    lengths = {sid: v[2] for sid, v in shots.items()}
    todo = {sid: [f for f in v[3] if f not in caches[v[0]]] for sid, v in shots.items()}
    total = sum(len(t) for t in todo.values())
    failed = done = 0
    if total:
        template = conn.Scene.temporary_scene(options)
        template.start_delta("Cover Licence Plates setup")
        blank = template.insert_blank(0.0, 0.0, 0.0, 24.0 * 3600.0, flapi.INSERT_END)
        blank.insert_flexi_layer(EFFECT_ID, EFFECT_VERSION, {})
        stack_id = blank.get_id()
        blank.release()
        template.end_delta()
        need = [sid for sid in shots if todo[sid]]
        scratch = conn.Scene.temporary_scene(options)
        scratch.start_delta("Cover Licence Plates copy")
        scratch.set_scene_container(scene.get_scene_container())
        pasted = scratch.paste_shots_from_scene(scene, need)
        scratch.paste_stack_to_shots(template, stack_id)
        scratch.end_delta()
        info = {si.ShotId: si for si in scratch.get_shot_ids()}
        owner = {}                                     # scratch-scene frame -> (clip, source frame)
        for sid in need:
            clip, src0, n, grid = shots[sid]
            start = int(info[pasted["ShotMapping"][str(sid)]].StartFrame)
            for f in todo[sid]:
                owner[start + f - src0] = (clip, f)
        cursor = conn.Cursor.create(scratch)
        analysis = conn.FrameAnalysis.create()
        t0 = time.time()
        try:
            analysis.add_frames(cursor, sorted(owner))
            while done < total:
                if progress.is_cancelled():
                    analysis.cancel()
                    return None, lengths, failed, done
                time.sleep(0.05)
                for e in analysis.get_completed_frames("plates", 1):
                    done += 1
                    clip, f = owner[int(e["frame"])]
                    if e["failed"] or not e["result"]:
                        failed += 1
                        log("frame", e["frame"], "failed:", e.get("error"))
                        continue
                    caches[clip][f] = [quad(p) for p in e["result"]["plates"]]
                progress.set_progress(done / total * 0.9, "Scanned %d of %d frames" % (done, total))
        finally:
            cursor.release(); analysis.release(); scratch.release(); template.release()
        log("scanned %d frames in %.1fs, %d failed" % (total, time.time() - t0, failed))
        for clip, frames in caches.items():
            with open(os.path.join(cache_dir, clip + ".json"), "w") as fh:
                json.dump({"clip": clip, "stride": stride, "frames": {str(k): v for k, v in sorted(frames.items())}}, fh)
    else:
        log("all %d shots already scanned: reusing detections" % len(shots))
    results = {sid: [(f - src0, caches[clip][f]) for f in grid if f in caches[clip]]
               for sid, (clip, src0, n, grid) in shots.items()}
    return results, lengths, failed, done


def on_menu(sender, signal, args):
    cursor = app.get_current_cursor()
    scene = cursor.get_scene()
    shot_ids = list(cursor.get_selected_shots() or [])
    if not shot_ids:
        app.message_dialog("Cover Licence Plates", "Select the shots to check first.", ["OK"])
        return
    options, fps = scene_options(scene)
    stride = max(1, round(fps / SAMPLES_PER_SECOND))
    tag = hashlib.sha1(scene.get_scene_pathname().encode()).hexdigest()[:6]
    out_dir = os.path.join(OUT_DIR, tag)
    os.makedirs(out_dir, exist_ok=True)
    log("%d shots, %.3f fps, every %d frames, output %s" % (len(shot_ids), fps, stride, out_dir))

    progress = conn.ProgressDialog.create("Cover Licence Plates", "", 1)
    progress.show(0.0)
    report, covered = [], 0
    try:
        cache_dir = os.path.join(out_dir, "detections")
        os.makedirs(cache_dir, exist_ok=True)
        results, lengths, failed, scanned = scan(scene, shot_ids, options, stride, progress, cache_dir)
        if results is None:
            app.message_dialog("Cover Licence Plates", "Cancelled. Nothing was changed.", ["OK"])
            return
        progress.set_progress(0.92, "Tracking and covering")
        scene.set_transient_write_lock_deltas(1)
        scene.start_delta("Cover licence plates")
        try:
            for orig in shot_ids:
                tracks = [smooth(t) for t in merge(link(results[orig]), int(3 * fps))]
                n = lengths[orig]
                per_frame = [fill(t, stride, n - 1) for t in tracks]
                data = {"shot": orig, "frames": n, "stride": stride,
                        "plates": [{"first": min(p), "last": max(p),
                                    "corners": {str(f): [round(v, 1) for v in q] for f, q in sorted(p.items())}}
                                   for p in per_frame]}
                with open(os.path.join(out_dir, "shot_%d.json" % orig), "w") as fh:
                    json.dump(data, fh)
                shot = scene.get_shot(orig)
                try:
                    for p in data["plates"]:
                        shot.add_mark(p["first"], "DefaultMark", "Licence plate, frames %d-%d" % (p["first"], p["last"]), "")
                        report.append([orig, p["first"], p["last"]])
                    if not tracks:
                        report.append([orig, "", ""])
                        continue
                    base = "PlateCover_%s_%d" % (tag, orig)
                    write_shader(base, "shot %d" % orig, per_frame, n)
                    layer = shot.get_custom_data(LAYER_KEY)
                    if layer is not None:
                        try:                                        # still there? (it may have been deleted)
                            shot.get_shader_layer_parameters(int(layer), 0)
                        except flapi.FLAPIException:
                            layer = None
                    if layer is None:
                        layer = shot.insert_shader_layer(base + ".xml", flapi.SHADERCONTEXT_GENERAL, {}, 1)
                        shot.set_custom_data(LAYER_KEY, layer)
                    covered += 1
                finally:
                    shot.release()
            scene.end_delta()
        except Exception:
            scene.cancel_delta()
            raise
        finally:
            scene.set_transient_write_lock_deltas(0)

        with open(os.path.join(out_dir, "report.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["shot", "plate first frame", "plate last frame"])
            w.writerows(report)
        progress.hide()
        none = len(shot_ids) - covered
        msg = "Covered plates in %d of %d shots." % (covered, len(shot_ids))
        if covered:
            msg += "\n\nEach plate has a mark where it first appears. To check them, press Shift+X to jump from mark to mark."
        if none:
            msg += "\n\nNo plates found in the other %s." % ("shot" if none == 1 else "%d shots" % none)
        if failed:
            msg += "\n\n%d frames could not be analysed. Check those shots by eye." % failed
        msg += "\n\nIf you trim or slip a shot, run this on it again."
        log("%d frames analysed, report: %s" % (scanned, os.path.join(out_dir, "report.csv")))
        log(msg)
        app.message_dialog("Cover Licence Plates", msg, ["OK"])
    except Exception as e:
        progress.hide()
        log("error:", repr(e))
        app.message_dialog("Cover Licence Plates", "Error: %s" % e, ["OK"])


if not AS_LIBRARY:
    menu_item = conn.MenuItem.create("Cover Licence Plates")
    menu_item.register(flapi.MENULOCATION_SHOT_VIEW)
    menu_item.connect("MenuItemSelected", on_menu)
