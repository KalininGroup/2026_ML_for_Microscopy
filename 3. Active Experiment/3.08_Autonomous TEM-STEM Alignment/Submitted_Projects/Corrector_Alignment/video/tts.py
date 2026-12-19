"""Synthesize each scene's narration with edge-tts and time-stamp its {markers}.

Output per scene i: tts/scene_XXX.wav (lead + speech + pauses + tail, frame-aligned)
and tts/timings.json with duration, marker times and pause intervals.
Chunks are cached by content hash, so re-running only re-synthesizes changed text.
"""
import asyncio
import bisect
import difflib
import hashlib
import importlib
import json
import math
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

import edge_tts
import imageio_ffmpeg
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
VID = os.environ.get("VID", "v1")
MOD = importlib.import_module(VID)
SCENES = MOD.SCENES

# c1 kept the old slow defaults; later scripts set their own pace
VOICE = getattr(MOD, "VOICE", "en-US-GuyNeural")
RATE = getattr(MOD, "RATE", "-5%")
SR = 24000
FPS = 24
LEAD, TAIL, TAIL_SECTION = getattr(MOD, "PAD", (0.45, 0.75, 0.5))
OUT = HERE / "work" / VID / "tts"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = HERE / "work" / "tts_cache"
CACHE.mkdir(parents=True, exist_ok=True)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
MARK_RE = re.compile(r"\{([A-Za-z_]\w*)(?::([\d.]+))?\}")
SAY_FIX = []


def split_chunks(say):
    """-> [{'text', 'marks': [(name, charpos)]}], with pause seconds between chunks."""
    for rx, rep in SAY_FIX:
        say = rx.sub(rep, say)
    chunks, pauses = [], []
    cur, marks, pos = "", [], 0
    for m in MARK_RE.finditer(say):
        cur += say[pos:m.start()]
        pos = m.end()
        if m.group(1) == "pause":
            chunks.append({"text": cur, "marks": marks})
            pauses.append(float(m.group(2) or 2.0))
            cur, marks = "", []
        else:
            marks.append((m.group(1), len(cur)))
    cur += say[pos:]
    chunks.append({"text": cur, "marks": marks})
    for c in chunks:                      # strip, shifting marks
        lead = len(c["text"]) - len(c["text"].lstrip())
        c["text"] = c["text"].strip()
        c["text"] = re.sub(r"\s+", " ", c["text"])
        c["marks"] = [(n, max(0, p - lead)) for n, p in c["marks"]]
    return chunks, pauses


async def synth(text, sem):
    key = hashlib.sha1(f"{VOICE}|{RATE}|{text}".encode("utf8")).hexdigest()[:16]
    mp3, js = CACHE / f"{key}.mp3", CACHE / f"{key}.json"
    if mp3.exists() and js.exists():
        return mp3, json.loads(js.read_text())
    async with sem:
        for attempt in range(5):
            try:
                comm = edge_tts.Communicate(text, VOICE, rate=RATE, boundary="WordBoundary")
                audio, bounds = bytearray(), []
                async for ch in comm.stream():
                    if ch["type"] == "audio":
                        audio += ch["data"]
                    elif ch["type"] == "WordBoundary":
                        bounds.append([ch["offset"] / 1e7, ch["duration"] / 1e7, ch["text"]])
                if not audio:
                    raise RuntimeError("no audio")
                want = sum(ch.isalnum() for ch in text)
                got = sum(ch.isalnum() for b in bounds for ch in b[2])
                if got < 0.9 * want:          # stream ended early (network drop): never cache partial audio
                    raise RuntimeError("incomplete audio (%d of %d chars)" % (got, want))
                last = re.findall(r"[A-Za-z0-9]+", text)[-1].lower()
                tail = "".join(re.sub(r"[^a-z0-9]", "", b[2].lower()) for b in bounds[-2:])
                if last[-3:] not in tail:     # the last words were dropped
                    raise RuntimeError("incomplete audio (ends before %r)" % last)
                mp3.write_bytes(bytes(audio))
                js.write_text(json.dumps(bounds))
                return mp3, bounds
            except Exception as exc:  # network hiccup: back off and retry
                print(f"  retry {attempt + 1} ({exc})", flush=True)
                await asyncio.sleep(2 + 3 * attempt)
    raise RuntimeError(f"TTS failed for: {text[:60]}")


def decode(mp3):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(mp3), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16)


def marker_times(text, marks, bounds, speech_end):
    s_chars, s_map = [], []
    for i, ch in enumerate(text):
        if ch.isalnum():
            s_chars.append(ch.lower()); s_map.append(i)
    b_chars, b_map = [], []
    for bi, (_, _, w) in enumerate(bounds):
        for ch in w:
            if ch.isalnum():
                b_chars.append(ch.lower()); b_map.append(bi)
    sm = difflib.SequenceMatcher(None, "".join(s_chars), "".join(b_chars), autojunk=False)
    s2b = {}
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            s2b[a + k] = b + k
    out = {}
    for name, cpos in marks:
        j = bisect.bisect_left(s_map, cpos)
        t = None
        for jj in range(j, len(s_chars)):
            if jj in s2b:
                t = bounds[b_map[s2b[jj]]][0]
                break
        out[name] = speech_end if t is None else t
    return out


async def main():
    sem = asyncio.Semaphore(5)
    plans = []
    for i, sc in enumerate(SCENES):
        chunks, pauses = split_chunks(sc.get("say", ""))
        plans.append((i, sc, chunks, pauses))
    jobs = []
    for i, sc, chunks, pauses in plans:
        for c in chunks:
            if c["text"]:
                jobs.append(synth(c["text"], sem))
    print(f"{len(jobs)} chunks to synthesize/cached", flush=True)
    results = await asyncio.gather(*jobs)
    it = iter(results)

    timings = []
    for i, sc, chunks, pauses in plans:
        tail = TAIL_SECTION if sc["kind"] in ("section",) else TAIL
        pieces = [np.zeros(int(LEAD * SR), np.int16)]
        t = LEAD
        markers, pause_iv = {}, []
        for k, c in enumerate(chunks):
            if c["text"]:
                mp3, bounds = next(it)
                pcm = decode(mp3)
                end = len(pcm) / SR
                for name, tm in marker_times(c["text"], c["marks"], bounds, end).items():
                    markers[name] = round(t + tm, 3)
                pieces.append(pcm)
                t += end
            else:
                for name, _ in c["marks"]:
                    markers[name] = round(t, 3)
            if k < len(pauses):
                pieces.append(np.zeros(int(pauses[k] * SR), np.int16))
                pause_iv.append([round(t, 3), round(t + pauses[k], 3)])
                t += pauses[k]
        if not sc.get("say"):
            t = max(t, sc.get("dur") or 4.0)
            pieces.append(np.zeros(int((t - LEAD) * SR), np.int16))
        else:
            pieces.append(np.zeros(int(tail * SR), np.int16))
        pcm = np.concatenate(pieces)
        n_frames = math.ceil(len(pcm) / SR * FPS)
        total = int(round(n_frames / FPS * SR))
        pcm = np.pad(pcm, (0, max(0, total - len(pcm))))[:total]
        wav = OUT / f"scene_{i:03d}.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
        timings.append({"dur": n_frames / FPS, "frames": n_frames, "markers": markers, "pauses": pause_iv,
                        "wav": str(wav)})
    (OUT / "timings.json").write_text(json.dumps(timings, indent=1))
    total = sum(t["dur"] for t in timings)
    print(f"done: {len(timings)} scenes, {total / 60:.1f} min", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
