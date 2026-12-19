"""Render the lesson video.

  python render.py check                 validate markers/targets for every scene (no rendering)
  python render.py stills [i j ...]      final-state still of each scene -> stills/
  python render.py at i t1 t2 ...        stills of scene i at given times
  python render.py clip i [j ...]        render those scenes to clips/ (with audio) for review
  python render.py full OUT.mp4 [--workers N] [--resume]   render everything, concat, mux audio + chapters
"""
import importlib
import json
import os
import sys
import time
import wave
from multiprocessing import Pool
from pathlib import Path

import imageio_ffmpeg
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

VID = os.environ.get("VID", "v1")
WORK = HERE / "work" / VID
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
ASSETS = HERE / "assets"
SEGS = WORK / "segs"
STILLS = WORK / "stills"
CLIPS = WORK / "clips"
for d in (ASSETS, SEGS, STILLS, CLIPS):
    d.mkdir(parents=True, exist_ok=True)


def load():
    SCENES = importlib.import_module(VID).SCENES
    timings = json.loads((WORK / "tts" / "timings.json").read_text())
    assert len(timings) == len(SCENES), "timings out of date: re-run tts.py"
    starts, t = [], 0.0
    for tm in timings:
        starts.append(t)
        t += tm["dur"]
    # progress-bar ticks mark module/homework starts only; every chap still becomes an MP4 chapter
    chapters = [starts[i] for i, s in enumerate(SCENES) if s.get("kind") == "section" and i > 0]
    ctxs = []
    for i, s in enumerate(SCENES):
        ctxs.append({"gstart": starts[i], "gtotal": t, "chapters": chapters, "label": s.get("foot", ""),
                     "assets": ASSETS})
    return SCENES, None, timings, ctxs, starts, t


def make_assets():
    pass


def scene_obj(i):
    import engine
    SCENES, MODULES, timings, ctxs, starts, total = load()
    return engine.Scene(SCENES[i], timings[i], ctxs[i])


def cmd_check():
    import engine
    SCENES, MODULES, timings, ctxs, starts, total = load()
    bad = 0
    for i in range(len(SCENES)):
        try:
            sc = engine.Scene(SCENES[i], timings[i], ctxs[i])
            sc.close()
        except Exception as exc:
            bad += 1
            print("scene %d (%s): %s: %s" % (i, SCENES[i].get("title"), type(exc).__name__, exc))
    print("checked %d scenes, %d problems, total %.1f min" % (len(SCENES), bad, total / 60))


def _still(args):
    i, times = args
    import engine
    sc = scene_obj(i)
    outs = []
    for tt in times:
        t = sc.D - 0.05 if tt is None else float(tt)
        im = sc.compose(t, int(t * engine.FPS)).convert("RGB")
        p = STILLS / ("s%03d_%s.png" % (i, "end" if tt is None else ("%.1f" % t)))
        im.save(p)
        outs.append(str(p))
    sc.close()
    return outs


def _segment(i):
    import engine
    SCENES, MODULES, timings, ctxs, starts, total = load()
    out = SEGS / ("seg_%03d.mp4" % i)
    t0 = time.time()
    n = engine.render_segment(SCENES[i], timings[i], ctxs[i], out, FFMPEG)
    return i, n, time.time() - t0


def concat_audio(timings, out):
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        for tm in timings:
            with wave.open(tm["wav"], "rb") as r:
                w.writeframes(r.readframes(r.getnframes()))


def seg_ok(i, frames):
    """A finished segment exists and ffmpeg reads the expected duration (a killed write has no index)."""
    import re
    import subprocess
    p = SEGS / ("seg_%03d.mp4" % i)
    if not p.exists():
        return False
    info = subprocess.run([FFMPEG, "-hide_banner", "-i", str(p)], capture_output=True, text=True).stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    if not m:
        return False
    d = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    return abs(d - frames / 24) < 0.1


def cmd_full(out_path, indices=None, workers=6, resume=False):
    import subprocess
    SCENES, MODULES, timings, ctxs, starts, total = load()
    make_assets()
    idx = list(range(len(SCENES))) if indices is None else indices
    if resume:
        idx = [i for i in idx if not seg_ok(i, timings[i]["frames"])]
        print("resume: %d segments left to render" % len(idx), flush=True)
    t0 = time.time()
    order = sorted(idx, key=lambda i: -timings[i]["dur"])     # long scenes first
    with Pool(workers) as pool:
        for i, n, dt in pool.imap_unordered(_segment, order):
            print("seg %03d: %4d frames in %5.1fs" % (i, n, dt), flush=True)
    print("video segments: %.1f min" % ((time.time() - t0) / 60), flush=True)
    if indices is not None:
        return
    title = importlib.import_module(VID).TITLE
    lst = WORK / "segs.txt"
    lst.write_text("".join("file '%s'\n" % (SEGS / ("seg_%03d.mp4" % i)).as_posix() for i in range(len(SCENES))))
    wav = WORK / "narration.wav"
    concat_audio(timings, wav)
    meta = [";FFMETADATA1"]
    secs = [i for i, s in enumerate(SCENES) if s.get("chap")]
    for k, i in enumerate(secs):
        st = starts[i]
        en = starts[secs[k + 1]] if k + 1 < len(secs) else total
        meta += ["[CHAPTER]", "TIMEBASE=1/1000", "START=%d" % int(st * 1000), "END=%d" % int(en * 1000),
                 "title=%s" % SCENES[i]["chap"]]
    meta += ["", "[STREAM]"]
    mfile = WORK / "chapters.txt"
    mfile.write_text("\n".join(meta[:-2]) + "\n", encoding="utf8")
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(wav),
           "-i", str(mfile), "-map", "0:v", "-map", "1:a", "-map_metadata", "2", "-map_chapters", "2",
           "-c:v", "copy", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart",
           "-metadata", "title=%s" % title, str(out_path)]
    subprocess.run(cmd, check=True)
    lines = ["%s: chapters" % title, ""]
    for i in secs:
        s = int(starts[i])
        lines.append("%d:%02d:%02d  %s" % (s // 3600, s % 3600 // 60, s % 60, SCENES[i]["chap"]))
    Path(out_path).with_name(Path(out_path).stem + " - chapters.txt").write_text("\n".join(lines) + "\n",
                                                                              encoding="utf-8-sig")
    print("wrote %s (%.1f min of video) in %.1f min" % (out_path, total / 60, (time.time() - t0) / 60), flush=True)


def cmd_clip(indices):
    import subprocess
    SCENES, MODULES, timings, ctxs, starts, total = load()
    make_assets()
    cmd_full(None, indices=indices, workers=min(6, len(indices)))
    for i in indices:
        out = CLIPS / ("clip_%03d.mp4" % i)
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(SEGS / ("seg_%03d.mp4" % i)), "-i",
                        timings[i]["wav"], "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", str(out)],
                       check=True)
        print("clip", out)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        make_assets()
        cmd_check()
    elif mode == "stills":
        make_assets()
        SCENES = load()[0]
        idx = [int(a) for a in sys.argv[2:]] or list(range(len(SCENES)))
        with Pool(8) as pool:
            for outs in pool.imap(_still, [(i, [None]) for i in idx]):
                pass
        print("stills done:", len(idx))
    elif mode == "at":
        make_assets()
        i = int(sys.argv[2])
        print(_still((i, [float(a) for a in sys.argv[3:]])))
    elif mode == "clip":
        cmd_clip([int(a) for a in sys.argv[2:]])
    elif mode == "full":
        rest = sys.argv[3:]
        nw = int(rest[rest.index("--workers") + 1]) if "--workers" in rest else 6
        cmd_full(Path(sys.argv[2]), workers=nw, resume="--resume" in rest)
