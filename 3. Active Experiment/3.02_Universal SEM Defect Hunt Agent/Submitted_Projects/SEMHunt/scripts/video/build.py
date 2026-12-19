"""Build a submission video: narration timing, frame export, encode.

    .venv/bin/python scripts/video/build.py 3.2                      # draft with the macOS voice
    .venv/bin/python scripts/video/build.py 3.2 --tts elevenlabs     # draft with an ElevenLabs voice
    .venv/bin/python scripts/video/build.py 3.2 --serve              # teleprompter and recorder in the browser
    .venv/bin/python scripts/video/build.py 3.2 --webcam me.mov      # final: a recording sets the timing and the sound
    .venv/bin/python scripts/video/build.py 3.2 --stills 3,20,45     # single frames, to check a drawing

The video is drawn in JavaScript on one canvas (video.js): hand-drawn explanations around real frames of the
scored runs. The drawing code and this script follow the video tool of my entry for problem 1.22
(github.com/PEEKPerformer/find-it-measure-it, scripts/video), so the three videos look alike.

Steps: (1) the frames of the best scored run of each task are stretched to 8 bits and written with their settings
to runs/video/<n>/ (data.json, clips/); (2) each shot's length comes from its narration (a synthetic voice, or the
pauses in a recording), and each drawing cue from the moment its phrase is spoken; (3) a headless browser draws
every frame and posts it to this script's local server; (4) ffmpeg joins frames and sound.

Everything is written under runs/video/ (not tracked). Needs ffmpeg, the `agent-browser` CLI, the scored runs under
runs/hpc_scoring and runs/um-scored, and macOS for the handwriting font (Bradley Hand) and the `say` voice.
"""
from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
FPS = 30
SR = 48000
LEAD, TAIL, LAST_TAIL = 0.35, 0.55, 1.4       # silence before and after each shot's narration [s]
CAM = dict(x=1712, y=866, r=158)              # must match CAM in video.js
SPOT = Path.home() / "Library" / "Application Support" / "Spot"      # local Cohere Transcribe model, for word times
# how to write a few things so that a synthetic voice says them as a person would
SAY = [(r"\bSEM\b", "S E M")]

WHICH = "3.2"
OUT = BUILD = TAKES = SCRIPT = None
PORT = 8767

HUNT = [   # task; what is sought; tolerance; locate answer?
    ("particle-find", "loose particle: where is it?", "2 um", True),
    ("particle-size", "loose particle: its diameter", "4 %", False),
    ("patch-unetched", "metalens: side of the unetched square", "3 %", False),
    ("patch-etched", "metalens: the square without pillars", "3 um", True),
    ("pad-crack", "MEMS: slot through a bond pad", "1.5 um", True),
    ("track-short", "ASIC: particle bridging two lines", "0.6 um", True),
    ("track-crack", "ASIC: break in one line", "0.6 um", True),
    ("gap-particle", "MEMS: particle between comb fingers", "0.45 um", True),
    ("cone-angle", "metalens: sidewall angle of the pillars", "10 %", False),
]
METRO = [  # task; what is measured; tolerance
    ("lens-diameter", "metalens: diameter of the lens", "1 %"),
    ("lens-period", "metalens: lattice period", "1.5 %"),
    ("lens-pillar-diameter", "metalens: diameter of a pillar", "3 %"),
    ("mems-width", "MEMS comb: finger width", "2 %"),
    ("mems-gap", "MEMS comb: finger gap", "3 %"),
    ("mems-pitch", "MEMS comb: finger pitch", "1 %"),
    ("pic-grating-pitch", "photonic chip: grating pitch", "1 %"),
    ("pic-grating-duty", "photonic chip: duty cycle", "3 %"),
    ("pic-spiral-pitch", "photonic chip: buried spiral pitch", "2 %"),
    ("asic-pad", "ASIC: bond pad under passivation", "1.5 %"),
    ("asic-m1-width", "ASIC: metal 1 track width", "4 %"),
    ("asic-m2-width", "ASIC: metal 2 track width", "4 %"),
    ("asic-m3-width", "ASIC: metal 3 track width", "2.5 %"),
    ("asic-m4-width", "ASIC: metal 4 track width", "2 %"),
    ("pic-cladding", "photonic chip: cladding over block height", "4 %"),
    ("tilt-height", "MEMS: device-layer height, at a tilt", "3 %"),
]


def configure(which):
    global WHICH, OUT, BUILD, TAKES, SCRIPT, PORT
    WHICH = which
    OUT = PKG / "runs" / "video" / which
    BUILD, TAKES = OUT / "build", OUT / "takes"
    SCRIPT = HERE / f"script_{which.replace('.', '')}.json"
    PORT = 8767 if which == "3.2" else 8768


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def probe_duration(path) -> float:
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]).stdout.strip())


# ------------------------------------------------------------------ data for the drawings
def stretch(path):
    from PIL import Image
    a = np.asarray(Image.open(path)).astype(np.float32)
    lo, hi = np.percentile(a, [0.5, 99.7])
    a = np.clip((a - lo) / max(hi - lo, 1.0), 0, 1) ** 0.9
    return Image.fromarray((a * 255).astype(np.uint8))


def best_runs():
    """{task: (folder, run.json, trace rows)}: the scored run that counts for each task (the highest score)."""
    root, tag = (PKG / "runs" / "hpc_scoring", "SCORING-") if WHICH == "3.2" else (PKG / "runs" / "um-scored", "-UM-")
    out = {}
    for d in sorted(glob.glob(str(root / f"*{tag}*"))):
        task = d.split(tag)[1]
        r = json.load(open(os.path.join(d, "run.json")))
        s = (r.get("verdict") or {}).get("score") or 0
        if task not in out or s > out[task][1]["verdict"]["score"]:
            out[task] = (d, r, [json.loads(l) for l in open(os.path.join(d, "trace.jsonl"))])
    if not out:
        sys.exit(f"no scored runs under {root}")
    return out


def write_data():
    clips = OUT / "clips"
    tasks, images = {}, {}
    table = HUNT if WHICH == "3.2" else METRO
    runs = best_runs()
    for row in table:
        task, what, tol = row[:3]
        d, r, rows = runs[task]
        why = [str((q.get("detail") or {}).get("why") or "frame") for q in rows if q.get("kind") == "stream"]
        frames = []
        (clips / task).mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(sorted(glob.glob(os.path.join(d, "frames", "*.png")))):
            meta = json.load(open(f[:-4] + ".json"))
            ro, c = meta["readouts"], meta["controls"]
            jpg = clips / task / f"{i + 1}.jpg"
            if not jpg.exists():
                stretch(f).convert("RGB").save(jpg, quality=95)
            url = f"/clips/{task}/{i + 1}.jpg"
            images[f"{task}/{i + 1}"] = url
            frames.append(dict(url=url, why=why[i] if i < len(why) else "frame", mag=float(ro["mag"]), kv=float(ro["hv"]) / 1000,
                               det=str(ro["detector"]), hfw=float(ro["hfw"]) * 1e6, pix=float(ro["pixel"]) * 1e6,
                               stage=[float(ro["stage"]["x"]) * 1e6, float(ro["stage"]["y"]) * 1e6],
                               srot=float(c.get("srot", 0)), tilt=float(c.get("tilt", 0)), stig=[float(c["stigX"]), float(c["stigY"])]))
        ans = r.get("answer") or {}
        for fr in frames:                                  # where the reported position falls in each frame that is not turned
            fr["mark"] = ([(ans["x"] + fr["stage"][0]) / fr["pix"] + 512, (ans["z"] + fr["stage"][1]) / fr["pix"] + 384]
                          if "x" in ans and abs(fr["srot"]) < 1e-9 else None)
        value = ans.get("value") if "value" in ans else r.get("value")
        tasks[task] = dict(what=what, tol=tol, score=r["verdict"]["score"], time=r["budget"]["server_run"]["wall_used"],
                           frames=frames, value=value)
    data = dict(which=WHICH, order=[t[0] for t in table], tasks=tasks, images=images,
                total=round(sum(t["score"] for t in tasks.values()), 2))
    if WHICH == "3.2":
        v = json.loads((PKG / "tests" / "data" / "brief_variants.json").read_text())
        ex = next(x for x in v if x["task"] == "particle-find" and x["lang"] == "pt")
        data["reader"] = dict(n=len(v), example=ex["text"])
    else:
        data["stripes"] = stripes(clips, images)
        data["lens"] = lens_circle(runs["lens-diameter"][0], tasks["lens-diameter"])
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "data.json").write_text(json.dumps(data, indent=1))
    return data


def lens_circle(run_dir, task):
    """Center and radius, in pixels of the run's last frame, of the lens whose diameter was reported."""
    from PIL import Image
    a = np.asarray(Image.open(sorted(glob.glob(os.path.join(run_dir, "frames", "*.png")))[-1])).astype(float)
    r = task["value"] / 2 / task["frames"][-1]["pix"]
    yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
    cx, cy = a.shape[1] / 2, a.shape[0] / 2
    bright = a > (np.percentile(a, 20) + np.percentile(a, 90)) / 2
    for _ in range(6):
        m = bright & ((xx - cx) ** 2 + (yy - cy) ** 2 < (1.03 * r) ** 2)
        cx, cy = float(xx[m].mean()), float(yy[m].mean())
    return dict(cx=cx, cy=cy, r=r)


def stripes(clips, images):
    """The three frames of the stripe finding (submission/3.3/data/stripes.npz) and where the stripes of the trench's
    two faces lie, as scripts/fig_stripes.py works them out."""
    from PIL import Image
    D = np.load(PKG / "submission" / "3.3" / "data" / "stripes.npz")
    (clips / "stripes").mkdir(parents=True, exist_ok=True)

    def save(name, a):
        lo, hi = np.percentile(a, [0.5, 99.7])
        Image.fromarray((np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).convert("RGB").save(clips / "stripes" / f"{name}.jpg", quality=95)
        images[f"stripes/{name}"] = f"/clips/stripes/{name}.jpg"

    crop = (slice(184, 584), slice(280, 760))
    save("a", D["page"][crop].astype(float))
    save("b", D["server"][crop].astype(float))
    tr = D["trench"].astype(float)
    r0, c0 = 124, 200
    save("c", tr[r0:644, c0:824])
    Q, srot, tilt, tD = 1.0 / 16.0, math.radians(2.0), math.radians(20.0), 2.9
    pix = 127.0 / 12000 / 1024 * 1000
    h, w = tr.shape
    uu = np.arange(150, 874) - w / 2
    sv = np.arange(h)[:, None] - math.tan(srot) * uu[None, :]
    lo = math.floor(sv.min())
    b = np.floor((sv - lo) * 4).astype(int)
    n = np.bincount(b.ravel())
    s = np.bincount(b.ravel(), tr[:, 150:874].ravel())
    ok = np.nonzero(n > 0.97 * n.max())[0]
    p = s[ok[0]:ok[-1] + 1] / n[ok[0]:ok[-1] + 1]
    u = (lo + (ok[0] + np.arange(len(p)) + 0.5) / 4 - (h - 1) / 2 - 0.5) * math.cos(srot) * pix
    period = Q / math.tan(tilt)
    vt, vlead = -tD * math.sin(tilt), 3.0 * math.cos(tilt) - tD * math.sin(tilt)
    top, floor = (vt - 0.3 - 1.8, vt - 0.3), (0.15, vlead - 0.22 - 0.25 * math.sin(tilt))
    m = (u > top[0]) & (u < top[1])
    z = np.sum(np.hanning(m.sum()) * (p[m] - p[m].mean()) * np.exp(-2j * np.pi * u[m] / period))
    ph = np.angle(z) / (2 * np.pi)
    shift = (tD / (Q * math.cos(tilt))) % 1.0
    cy = (h - 1) / 2 + 0.5 - r0                         # row of the frame's center in the crop
    row = lambda v: cy + v / pix
    ticks_top = [row((k - ph) * period) for k in range(-60, 60) if top[0] < (k - ph) * period < top[1]]
    cont = [row((k - ph) * period) for k in range(-60, 60) if floor[0] < (k - ph) * period < floor[1]]
    ticks_floor = [row((k - ph + shift) * period) for k in range(-60, 60) if floor[0] < (k - ph + shift) * period < floor[1]]
    return dict(size=[824 - c0, 644 - r0], slope=math.tan(srot), period_px=period / pix, shift=shift,
                top=[max(8.0, row(top[0])), row(top[1])], floor=[row(floor[0]), row(floor[1])], wall=[row(vt), row(0.0)],
                ticks_top=ticks_top, ticks_cont=cont, ticks_floor=ticks_floor, period_nm=period * 1000, height_um=tD,
                pix_wall_nm=127.0 / 20000 / 1024 * 1e6, pix_trench_nm=pix * 1000)


# ------------------------------------------------------------------ sound and timing
def read_wav(path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def write_wav(path, x: np.ndarray):
    with wave.open(str(path), "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(x.astype(np.int16).tobytes())


def spoken(text: str) -> str:
    for a, b in SAY:
        text = re.sub(a, b, text)
    return text


def cue_chars(sh) -> dict:
    """{cue: index into the spoken narration where its phrase starts}. A phrase that is not in the narration is an error."""
    text, out = spoken(sh["narration"]), {}
    for name, phrase in (sh.get("cues") or {}).items():
        i = text.find(spoken(phrase))
        if i < 0:
            sys.exit(f"shot {sh['id']}: cue {name!r} has a phrase that is not in the narration: {phrase!r}")
        out[name] = i
    return out


def tts_say(script, i):
    """One shot's narration with the macOS `say` voice named in the script. No word times: cues go by character count."""
    sh = script["shots"][i]
    aiff, wav = BUILD / f"say_{sh['id']}.aiff", BUILD / f"say_{sh['id']}.wav"
    run(["say", "-v", script["voice"], "-r", str(script["rate_wpm"]), "-o", str(aiff), spoken(sh["narration"])])
    run(["ffmpeg", "-v", "error", "-y", "-i", str(aiff), "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(wav)])
    aiff.unlink()
    x = read_wav(wav)
    n = max(1, len(spoken(sh["narration"])))
    return x, {k: c / n * len(x) / SR for k, c in cue_chars(sh).items()}


def _eleven(path, body=None):
    """Call the ElevenLabs API. The key comes from ELEVENLABS_API_KEY or ~/.config/elevenlabs/api_key and is never printed."""
    kf = Path.home() / ".config" / "elevenlabs" / "api_key"
    key = os.environ.get("ELEVENLABS_API_KEY") or (kf.read_text().strip() if kf.exists() else "")
    if not key:
        sys.exit("no ElevenLabs key: set ELEVENLABS_API_KEY or put it in ~/.config/elevenlabs/api_key")
    req = urllib.request.Request("https://api.elevenlabs.io/v1/" + path, data=json.dumps(body).encode() if body else None,
                                 headers={"xi-api-key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=180) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"ElevenLabs refused the request ({e.code}): {e.read()[:300].decode(errors='replace')}")


def tts_elevenlabs(script, i, voice, model):
    """One shot's narration from ElevenLabs, trimmed to the speech, and when each cue's phrase starts in it. Clips are
    cached by text, voice and model, so a rebuild with the same script spends no credits."""
    shots = script["shots"]
    sh, text = shots[i], spoken(shots[i]["narration"])
    cache = PKG / "runs" / "video" / "voice"
    cache.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha1(f"{voice}|{model}|{text}".encode()).hexdigest()[:12]
    mp3, meta, wav = cache / f"el_{tag}.mp3", cache / f"el_{tag}.json", BUILD / f"el_{sh['id']}.wav"
    if not (mp3.exists() and meta.exists()):
        vid = next((v["voice_id"] for v in _eleven("voices")["voices"] if v["name"].lower().startswith(voice.lower())), None)
        if vid is None:
            sys.exit(f"no ElevenLabs voice whose name starts with {voice!r}")
        body = {"text": text, "model_id": model}
        if i > 0:
            body["previous_text"] = spoken(shots[i - 1]["narration"])
        if i < len(shots) - 1:
            body["next_text"] = spoken(shots[i + 1]["narration"])
        r = _eleven(f"text-to-speech/{vid}/with-timestamps?output_format=mp3_44100_128", body)
        mp3.write_bytes(base64.b64decode(r["audio_base64"]))
        meta.write_text(json.dumps(r["alignment"]))
    al = json.loads(meta.read_text())
    run(["ffmpeg", "-v", "error", "-y", "-i", str(mp3), "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(wav)])
    x = read_wav(wav)
    st = al["character_start_times_seconds"]
    t0 = max(0.0, st[0] - 0.03)
    t1 = min(len(x) / SR, al["character_end_times_seconds"][-1] + 0.15)
    cues = {k: st[min(c, len(st) - 1)] - t0 for k, c in cue_chars(sh).items()}
    return x[int(t0 * SR):int(t1 * SR)], cues


def placeholder_voice(script, tts="say", voice=None, model=None) -> dict:
    """One synthetic clip per shot; each shot lasts as long as its clip plus a short pause."""
    parts, shots, t = [], [], 0.0
    for i, sh in enumerate(script["shots"]):
        x, cues = tts_elevenlabs(script, i, voice, model) if tts == "elevenlabs" else tts_say(script, i)
        tail = LAST_TAIL if i == len(script["shots"]) - 1 else TAIL
        seg = np.concatenate([np.zeros(int(LEAD * SR), np.int16), x, np.zeros(int(tail * SR), np.int16)])
        dur = round(len(seg) / SR * FPS) / FPS
        seg = np.concatenate([seg, np.zeros(max(0, int(dur * SR) - len(seg)), np.int16)])[: int(dur * SR)]
        parts.append(seg)
        shots.append(dict(id=sh["id"], start=round(t, 4), dur=dur, cues={k: round(v + LEAD, 3) for k, v in cues.items()}))
        t += dur
    write_wav(BUILD / "narration.wav", np.concatenate(parts))
    return dict(shots=shots, total=round(t, 4), audio="narration.wav", webcam=False)


def transcribe_words(audio):
    """[(start, end, word)] from the local Cohere Transcribe model, or None if it is not installed."""
    tool, model = SPOT / "Tools" / "transcribe-cli", SPOT / "Models" / "cohere-transcribe-2.0-nano-BF16.gguf"
    if not (tool.exists() and model.exists()):
        return None
    BUILD.mkdir(parents=True, exist_ok=True)
    wav = BUILD / "asr16k.wav"
    run(["ffmpeg", "-v", "error", "-y", "-i", str(audio), "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)])
    out = subprocess.run([str(tool), "-m", str(model), "-l", "en", "-q", "--timestamps", "word", "--style", "verbatim",
                          "--vocabulary", "SEM,API,backscatter,metalens,stigmator,astigmatism,Claude", str(wav)], capture_output=True, text=True).stdout
    wav.unlink()
    words = [(float(a), float(b), w.strip()) for a, b, w in re.findall(r"\[\s*([\d.]+)\s*->\s*([\d.]+)\]\s*(.+)", out)]
    words = [x for x in words if len(x[2].split()) == 1]             # the tool also prints each segment as one line
    return words or None


def _norm(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def _hear(inside, a, phrase, before, guess, reach=4.0):
    """When a cue's phrase is heard in a shot: seconds from the shot's start. A speaker does not read word for word
    and a transcript writes numbers as digits, so the phrase is looked for in weaker and weaker forms: its first three
    words; any two neighboring words of its first four; one long word of those; then the words just before it in the
    script, in which case the cue is the word that follows them. Among several places the one nearest `guess` wins."""
    def at(want, after=False):
        n = len(want)
        hits = [k for k in range(len(inside) - n + 1) if [w for _, w in inside[k:k + n]] == want]
        hits = [k for k in hits if k + n < len(inside)] if after else hits          # nothing follows: the phrase was not said
        times = [inside[k + n if after else k][0] - a for k in hits]
        times = [h for h in times if abs(h - guess) <= reach]            # a like word far from where the phrase belongs is another sentence
        return min(times, key=lambda h: abs(h - guess)) if times else None
    w = [x for x in (_norm(v) for v in phrase.split()[:4]) if x]
    p = [x for x in (_norm(v) for v in before.split()[-2:]) if x]
    tries = [(w[:3], False)] + [(w[k:k + 2], False) for k in range(len(w) - 1)] + [([x], False) for x in w if len(x) >= 5]
    tries += [(p, True)] if len(p) == 2 else []
    tries += [(p[-1:], True)] if p and len(p[-1]) >= 3 else []
    for want, after in tries:
        h = at(want, after) if want else None
        if h is not None:
            return h
    return guess


def cues_from_recording(audio, script, shots):
    """Fill each shot's cues from a recording: the moment the first words of each cue's phrase are heard inside the
    shot, and where they are not found, the phrase's share of the shot by character count."""
    words = transcribe_words(audio) or []
    for sh, t in zip(script["shots"], shots):
        a, b = t["start"], t["start"] + t["dur"]
        inside = [(s, _norm(w)) for s, e, w in words if a - 0.2 <= s < b]
        text, cues = sh["narration"], {}
        for name, phrase in (sh.get("cues") or {}).items():
            i = text.find(phrase)
            if i < 0:
                sys.exit(f"shot {sh['id']}: cue {name!r} has a phrase that is not in the narration: {phrase!r}")
            guess = LEAD + i / max(1, len(text)) * max(0.5, t["dur"] - LEAD - TAIL)
            cues[name] = round(_hear(inside, a, phrase, text[:i], guess), 3)
        t["cues"] = cues


def silences(path, noise_db=None, min_len=0.35):
    """Quiet stretches as (start, end). The threshold is 30 dB below the loudest moment, so a quiet microphone still works."""
    if noise_db is None:
        err = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-vn", "-af", "volumedetect", "-f", "null", "-"],
                             capture_output=True, text=True).stderr
        m = re.search(r"max_volume: (-?[\d.]+) dB", err)
        noise_db = min(-25.0, max(-55.0, float(m.group(1)) - 30.0)) if m else -32.0
    err = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-vn", "-af", f"silencedetect=noise={noise_db}dB:d={min_len}", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    if len(starts) > len(ends):
        ends.append(probe_duration(path))
    return list(zip(starts, ends))


def auto_cuts(path, script, total):
    """Guess where each shot starts in a recording: the pauses nearest to where the word counts say they should be."""
    sil = silences(path)
    words = [len(s["narration"].split()) for s in script["shots"]]
    speech_start = sil[0][1] if sil and sil[0][0] < 0.3 else 0.0
    speech_end = sil[-1][0] if sil and sil[-1][1] > total - 0.3 else total
    inner = [(a, b) for a, b in sil if a > speech_start + 1 and b < speech_end - 1]
    cuts, used = [speech_start], set()
    for i in range(1, len(words)):
        want = speech_start + (speech_end - speech_start) * sum(words[:i]) / sum(words)
        best = min((k for k in range(len(inner)) if k not in used),
                   key=lambda k: abs((inner[k][0] + inner[k][1]) / 2 - want) - 0.8 * (inner[k][1] - inner[k][0]), default=None)
        if best is None:
            sys.exit("could not find enough pauses in the recording; pass --cuts t1,t2,... (seconds where each shot's narration starts)")
        used.add(best)
        cuts.append(inner[best][1])
    if cuts != sorted(cuts):
        sys.exit(f"pause detection gave out-of-order cuts {cuts}; pass --cuts by hand")
    return cuts, speech_end


def recording_timing(path, script, cuts_arg, end_arg) -> dict:
    """Timing from a recording made elsewhere (sound only, or video with sound)."""
    total = probe_duration(path)
    if cuts_arg == "auto":
        cuts, speech_end = auto_cuts(path, script, total)
    else:
        cuts = [float(x) for x in cuts_arg.split(",")]
        speech_end = total
    if len(cuts) != len(script["shots"]):
        sys.exit(f"need {len(script['shots'])} cut times, got {len(cuts)}")
    end = min(total, (end_arg if end_arg else speech_end + LAST_TAIL))
    t0 = max(0.0, cuts[0] - LEAD)
    bounds = [t0] + [c - 0.15 for c in cuts[1:]] + [end]      # switch pictures just before the next sentence starts
    shots, t = [], 0.0
    for sh, a, b in zip(script["shots"], bounds[:-1], bounds[1:]):
        dur = round((b - a) * FPS) / FPS
        shots.append(dict(id=sh["id"], start=round(t, 4), dur=dur))
        t += dur
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.3f}", "-t", f"{t:.3f}", "-i", str(path), "-vn", "-ar", str(SR), "-ac", "1",
         "-af", "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11", "-c:a", "pcm_s16le", str(BUILD / "narration.wav")])
    cues_from_recording(BUILD / "narration.wav", script, shots)
    has_video = bool(run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)]).stdout.strip())
    return dict(shots=shots, total=round(t, 4), audio="narration.wav", webcam=has_video, webcam_offset=round(t0, 3),
                cuts=[round(c, 2) for c in cuts])


# ------------------------------------------------------------------ a take recorded on the teleprompter page
STATUS = dict(state="idle", msg="")


def take_segments(marks, sil, total):
    """One (start, length) per shot: the speech between the two key presses that framed it, with a short pause each side.

    marks: [{start, end}] in seconds of the recording, one per shot (the last attempt at that shot).
    The 0.12 s inside each press keeps the key click out of the sound.
    """
    speech, t = [], 0.0
    for a, b in sil:
        if a > t + 1e-3:
            speech.append((t, a))
        t = max(t, b)
    if t < total - 1e-3:
        speech.append((t, total))
    segs = []
    for i, m in enumerate(marks):
        a, b = m["start"] + 0.12, min(total, m["end"]) - 0.12
        sp = [(max(x, a), min(y, b)) for x, y in speech if y > a and x < b]
        sp = [(x, y) for x, y in sp if y - x >= 0.2 or (x - a > 0.5 and b - y > 0.5)]      # drop blips next to a key press
        if sp:
            s, e = max(a, sp[0][0] - LEAD), min(b, sp[-1][1] + (LAST_TAIL if i == len(marks) - 1 else TAIL))
        else:
            s, e = a, b
        segs.append((round(s, 3), max(1, round((e - s) * FPS)) / FPS, bool(sp)))
    return segs


def build_from_take(take_id, workers=3):
    """Raw recording plus key-press times -> the finished video. Progress goes to STATUS for the page to show."""
    def say(msg):
        STATUS.update(state="building", msg=msg)
    try:
        marks = json.loads((TAKES / f"{take_id}.json").read_text())
        raw = TAKES / f"{take_id}.{marks['ext']}"
        script = json.loads(SCRIPT.read_text())
        if [m["id"] for m in marks["shots"]] != [sh["id"] for sh in script["shots"]]:
            raise RuntimeError("the take does not have one part per shot")
        say("reading the recording")
        cfr = TAKES / f"{take_id}_cfr.mp4"                 # browsers record with an uneven frame rate; make it a steady 30
        run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-vf", f"fps={FPS},scale=-2:720", "-af", "aresample=async=1:first_pts=0",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
             "-ar", str(SR), "-ac", "1", str(cfr)])
        total = probe_duration(cfr)
        segs = take_segments(marks["shots"], silences(cfr, min_len=0.25), total)
        quiet = [script["shots"][i]["id"] for i, g in enumerate(segs) if not g[2]]
        say("cutting your takes together")
        fc, lab = [], ""
        for k, (st, d, _) in enumerate(segs):
            fc.append(f"[0:v]trim=start={st}:duration={d},setpts=PTS-STARTPTS[v{k}];"
                      f"[0:a]atrim=start={st}:duration={d},asetpts=PTS-STARTPTS,afade=t=in:d=0.03,afade=t=out:st={max(0, d - 0.04):.3f}:d=0.04[a{k}]")
            lab += f"[v{k}][a{k}]"
        cut = TAKES / f"{take_id}_cut.mp4"
        run(["ffmpeg", "-v", "error", "-y", "-i", str(cfr), "-filter_complex", ";".join(fc) + f";{lab}concat=n={len(segs)}:v=1:a=1[v][a]",
             "-map", "[v]", "-map", "[a]", "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", str(cut)])
        cfr.unlink()
        shots, t = [], 0.0
        for sh, (st, d, _) in zip(script["shots"], segs):
            shots.append(dict(id=sh["id"], start=round(t, 4), dur=d))
            t += d
        hold = 0.8                                           # keep the last picture up a moment after the last word
        shots[-1]["dur"] = round((shots[-1]["dur"] + hold) * FPS) / FPS
        t = round(sum(x["dur"] for x in shots), 4)
        run(["ffmpeg", "-v", "error", "-y", "-i", str(cut), "-vn", "-ar", str(SR), "-ac", "1",
             "-af", "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11,apad", "-t", f"{t:.3f}", "-c:a", "pcm_s16le", str(BUILD / "narration.wav")])
        say("finding when each phrase is said")
        cues_from_recording(BUILD / "narration.wav", script, shots)
        timing = dict(shots=shots, total=t, audio="narration.wav", webcam=True, webcam_offset=0.0, take=take_id,
                      segments=[[st, d] for st, d, _ in segs])
        (BUILD / "timing.json").write_text(json.dumps(timing, indent=1))
        (TAKES / f"{take_id}_timing.json").write_text(json.dumps(timing, indent=1))
        n = int(np.ceil(t * FPS))
        export_frames(n, workers, progress=lambda have, want: say(f"drawing the pictures to your timing: frame {have} of {want}"))
        say("encoding")
        out = OUT / f"semhunt_{WHICH}_{take_id}.mp4"
        encode(timing, out, cut)
        note = f" I could not hear speech in: {', '.join(quiet)}; those shots use the whole time between key presses." if quiet else ""
        STATUS.update(state="done", msg=f"{int(t // 60)}:{int(t % 60):02d} long.{note}", out=out.name, path=str(out))
    except BaseException as e:                               # includes the timeout exit in export_frames
        detail = (getattr(e, "stderr", "") or str(e)).strip().splitlines()[-1:] or [type(e).__name__]
        STATUS.update(state="error", msg=f"{detail[0]} The raw recording is kept in {TAKES}.")


# ------------------------------------------------------------------ local server (pages, frames of the runs, frame upload)
class Handler(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        path = path.split("?", 1)[0].split("#", 1)[0]
        if path == "/script.json":
            return str(SCRIPT)
        for prefix, base in (("/build/", BUILD), ("/clips/", OUT / "clips"), ("/out/", OUT)):
            if prefix == "/out/" and not re.fullmatch(r"/out/[\w.-]+\.mp4", path):
                continue
            if path.startswith(prefix):
                p = (base / path[len(prefix):]).resolve()
                return str(p) if str(p).startswith(str(base.resolve())) else str(HERE / "missing")
        p = (HERE / path.lstrip("/")).resolve()
        return str(p) if str(p).startswith(str(HERE)) else str(HERE / "missing")

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/take-status":
            body = json.dumps(STATUS).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        t = re.fullmatch(r"/take/(\d{8}_\d{6})\.(webm|mp4|json)", self.path)
        if t:
            TAKES.mkdir(parents=True, exist_ok=True)
            (TAKES / f"{t.group(1)}.{t.group(2)}").write_bytes(body)
            if t.group(2) == "json" and STATUS["state"] != "building":
                STATUS.update(state="building", msg="starting", out="", path="")
                threading.Thread(target=build_from_take, args=(t.group(1),), daemon=True).start()
            self.send_response(204)
            self.end_headers()
            return
        if self.path == "/reveal" and STATUS.get("path"):
            subprocess.run(["open", "-R", STATUS["path"]])
            self.send_response(204)
            self.end_headers()
            return
        m = re.fullmatch(r"/([a-z]{1,12})/(\d{5})\.jpg", self.path)
        if not m:
            self.send_error(404)
            return
        d = OUT / m.group(1)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{m.group(2)}.jpg").write_bytes(body)
        self.send_response(204)
        self.end_headers()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass


def serve():
    # every export page asks for every image at once; with the default backlog of 5 some of those connections were refused
    ThreadingHTTPServer.request_queue_size = 256
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# ------------------------------------------------------------------ frame export and encode
def ab(session, *args, timeout=60):
    return subprocess.run(["agent-browser", "--session", session, *args], capture_output=True, text=True, timeout=timeout).stdout.strip()


def export_frames(n_frames, workers, tag="frame", step=1, only=None, progress=None):
    d = OUT / tag
    if d.exists():
        for f in d.glob("*.jpg"):
            f.unlink()
    lo, hi = only if only else (0, n_frames)
    stamp = int(time.time()) % 100000
    edges = np.linspace(lo, hi, workers + 1).astype(int)
    sessions = []
    for w in range(workers):
        s = f"semvideo{WHICH.replace('.', '')}w{w}x{stamp}"      # a new name each build: a page left hanging by an earlier one cannot block this one
        ab(s, "set", "viewport", "1920", "1080")
        ab(s, "open", f"http://127.0.0.1:{PORT}/video.html?export=1&from={edges[w]}&to={edges[w + 1]}&step={step}&tag={tag}")
        sessions.append(s)
    want = sum(len(range(edges[w], edges[w + 1], step)) for w in range(workers))
    t0, redo = time.time(), 0
    while True:
        time.sleep(3)
        have = len(list(d.glob("*.jpg"))) if d.exists() else 0
        print(f"\r  frames {have}/{want}  {time.time() - t0:.0f} s", end="", flush=True)
        if progress:
            progress(have, want)
        done = all(ab(s, "eval", "String(!!window.__done)").strip('"') == "true" for s in sessions)
        if have >= want and done:
            break
        if done and redo < 3:
            # every page has finished and frames are missing: their uploads failed. Draw just those again.
            redo += 1
            gone = sorted(set(range(lo, hi, step)) - {int(f.stem) for f in d.glob("*.jpg")})
            for k, i in enumerate(gone[:8]):
                s = f"semvideo{WHICH.replace('.', '')}r{redo}{k}"
                ab(s, "set", "viewport", "1920", "1080")
                ab(s, "open", f"http://127.0.0.1:{PORT}/video.html?export=1&from={i}&to={i + 1}&step=1&tag={tag}")
                sessions.append(s)
        if time.time() - t0 > 3600:
            sys.exit("\nframe export timed out")
    print()
    missing = sorted({k for s in sessions for k in json.loads(json.loads(ab(s, "eval", "JSON.stringify(window.__missing || [])") or '"[]"'))})
    for s in sessions:
        ab(s, "close")
    if missing:
        sys.exit(f"frame export: these images did not load, so their frames are blank: {', '.join(missing)}. Run the build again.")


def circle_mask(path, size):
    from PIL import Image, ImageDraw
    k = 4
    im = Image.new("L", (size * k, size * k), 0)
    ImageDraw.Draw(im).ellipse((0, 0, size * k - 1, size * k - 1), fill=255)
    im.resize((size, size), Image.LANCZOS).save(path)


def encode(timing, out_path, webcam=None):
    frames = str(OUT / "frame" / "%05d.jpg")
    audio = str(BUILD / "narration.wav")
    x264 = ["-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart"]
    if webcam is None or not timing.get("webcam"):
        run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", frames, "-i", audio, *x264,
             "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_path)])
        return
    size = 2 * CAM["r"]
    mask = BUILD / "cam_mask.png"
    circle_mask(mask, size)
    x, y = CAM["x"] - CAM["r"], CAM["y"] - CAM["r"]
    fc = (f"[1:v]crop='min(iw,ih)':'min(iw,ih)',scale={size}:{size},fps={FPS},format=rgb24[cam];"
          f"[2:v]format=gray[m];[cam][m]alphamerge[camc];[0:v][camc]overlay={x}:{y}:shortest=0[v]")
    run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", frames,
         "-ss", f"{timing['webcam_offset']:.3f}", "-t", f"{timing['total']:.3f}", "-i", str(webcam),
         "-loop", "1", "-i", str(mask), "-i", audio, "-filter_complex", fc, "-map", "[v]", "-map", "3:a",
         "-t", f"{timing['total']:.3f}", *x264, "-c:a", "aac", "-b:a", "192k", str(out_path)])


def write_script_doc(script, timing):
    words = sum(len(s["narration"].split()) for s in script["shots"])
    lines = [f"# Narration, challenge {WHICH}", "",
             f"What to say, shot by shot. Generated from `scripts/video/{SCRIPT.name}` by `scripts/video/build.py`; edit the",
             "JSON, not this file.", "",
             f"Total {words} words. The draft with the synthetic voice runs "
             f"{int(timing['total'] // 60)}:{int(timing['total'] % 60):02d}.", "",
             "- Leave about one second of silence between shots, and no long pause inside one.",
             "- Keep the order of ideas inside each shot: the drawings appear when their phrase is spoken.",
             "- If a sentence does not sound like you, change it in the JSON, and keep each cue phrase somewhere in its shot.", ""]
    for i, (sh, t) in enumerate(zip(script["shots"], timing["shots"]), 1):
        lines += [f"## Shot {i}: {sh['id']} (about {t['dur']:.0f} s in the draft)", "", sh["narration"], ""]
        if sh.get("screen"):
            lines += [f"*On screen, in order: {sh['screen']}*", ""]
    (PKG / "submission" / WHICH / "narration.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["3.2", "3.3"])
    ap.add_argument("--webcam", type=Path, help="your recording (sound, or video with sound); sets the timing; a video goes in the circle")
    ap.add_argument("--cuts", default="auto", help="seconds in the recording where each shot's narration starts, comma-separated (default: find the pauses)")
    ap.add_argument("--end", type=float, help="second in the recording where the last sentence ends (default: last sound plus a pause)")
    ap.add_argument("--words", type=Path, help="print when each word is said in a recording (local Cohere Transcribe)")
    ap.add_argument("--tts", choices=["say", "elevenlabs"], default="say", help="voice for the draft: the macOS voice (default) or ElevenLabs")
    ap.add_argument("--tts-voice", default="Will", help="ElevenLabs voice, by the start of its name")
    ap.add_argument("--tts-model", default="eleven_multilingual_v2", help="ElevenLabs model id")
    ap.add_argument("--timing-only", action="store_true", help="make the narration and timing, then stop")
    ap.add_argument("--serve", action="store_true", help="only serve the preview and teleprompter page")
    ap.add_argument("--stills", help="render only these times in seconds (comma-separated) to runs/video/<n>/still/")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--keep-timing", action="store_true", help="reuse runs/video/<n>/build/timing.json")
    ap.add_argument("-o", "--out", type=Path)
    a = ap.parse_args()
    configure(a.which)

    if a.words:
        for t0, t1, w in transcribe_words(a.words) or sys.exit("no local transcription model found"):
            print(f"{t0:7.2f} {t1:7.2f}  {w}")
        return
    script = json.loads(SCRIPT.read_text())
    write_data()
    if a.keep_timing and (BUILD / "timing.json").exists():
        timing = json.loads((BUILD / "timing.json").read_text())
    elif a.webcam:
        timing = recording_timing(a.webcam, script, a.cuts, a.end)
    else:
        timing = placeholder_voice(script, a.tts, a.tts_voice, a.tts_model)
    (BUILD / "timing.json").write_text(json.dumps(timing, indent=1))
    for s in timing["shots"]:
        print(f"  {s['id']:9s} start {s['start']:6.2f}  length {s['dur']:5.2f} s")
    print(f"  total {timing['total']:.1f} s")
    if not a.webcam:
        write_script_doc(script, timing)
    if a.timing_only:
        return

    srv = serve()
    if a.serve:
        print(f"teleprompter and recorder: http://127.0.0.1:{PORT}/video.html   (space bar plays the draft; Record makes a take; Ctrl-C here to stop)")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            return
    n = int(np.ceil(timing["total"] * FPS))
    if a.stills:
        idx = sorted(int(round(float(t) * FPS)) for t in a.stills.split(","))
        d = OUT / "still"
        d.mkdir(exist_ok=True)
        for f in d.glob("*.jpg"):
            f.unlink()
        s = f"semvideo{WHICH.replace('.', '')}still"
        ab(s, "set", "viewport", "1920", "1080")
        for i in idx:
            ab(s, "open", f"http://127.0.0.1:{PORT}/video.html?export=1&from={i}&to={i + 1}&tag=still")
            for _ in range(80):
                time.sleep(0.5)
                if (d / f"{i:05d}.jpg").exists():
                    break
        ab(s, "close")
        print("stills in", d)
        return
    export_frames(n, a.workers)
    out = a.out or OUT / (f"semhunt_{WHICH}.mp4" if a.webcam else f"draft_{WHICH}.mp4")
    encode(timing, out, a.webcam)
    print(f"wrote {out}  ({probe_duration(out):.1f} s)")
    srv.shutdown()


if __name__ == "__main__":
    main()
