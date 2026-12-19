"""Assemble the presentation video: 1080p slides + AI voice-over, exactly 1 s between slides.

Two ways to provide the audio (e.g. from ElevenLabs, see docs/video_script.md):

  per-slide clips (recommended):
      python scripts/build_video.py --audio-dir path/to/clips
      clips named slide_01.mp3 ... slide_08.mp3 (any format ffmpeg reads). Leading/trailing
      silence is trimmed and exactly --gap seconds are inserted between slides.

  one file, ANY model (e.g. Eleven v4), generated from docs/elevenlabs/full_plain.txt:
      python scripts/build_video.py --audio narration.mp3 --align
      the audio is transcribed locally with Whisper (faster-whisper, word timestamps), matched
      to docs/narration.md, cut at the quietest point between the last word of one slide and
      the first word of the next, and reassembled with exactly --gap seconds between slides.

  one file generated from docs/elevenlabs/full_with_breaks.txt (models that honour <break>):
      python scripts/build_video.py --audio narration.mp3
      the slide changes are placed in the middle of the 7 longest pauses.

The slide changes in the middle of each pause. Output: video/can-we-trust-the-atoms.mp4
(H.264 + AAC, 1920x1080, 30 fps). Requires ffmpeg on PATH.
"""

import argparse
import difflib
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SR = 48000
LEAD_S, TAIL_S = 0.5, 1.5


def decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def frame_db(x, win=0.01):
    n = int(SR * win)
    m = len(x) // n
    rms = np.sqrt(np.mean(x[: m * n].reshape(m, n) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms), n


def trim(x, rel_db=-40.0):
    db, n = frame_db(x)
    loud = np.nonzero(db > np.percentile(db, 95) + rel_db)[0]
    if len(loud) == 0:
        return x
    return x[max(0, loud[0] * n - int(0.03 * SR)): min(len(x), (loud[-1] + 1) * n + int(0.08 * SR))]


def pauses(x, k, rel_db=-35.0, min_s=0.35):
    """Centres (s) of the k longest pauses, excluding leading/trailing silence."""
    db, n = frame_db(x)
    quiet = db < np.percentile(db, 95) + rel_db
    runs, start = [], None
    for i, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if start > 0 and i < len(quiet) and (i - start) * n / SR >= min_s:
                runs.append((i - start, start, i))
            start = None
    if len(runs) < k:
        sys.exit(f"found only {len(runs)} pauses, need {k}: generate per-slide clips instead (--audio-dir)")
    best = sorted(sorted(runs, reverse=True)[:k], key=lambda r: r[1])
    return [(s + e) / 2 * n / SR for _, s, e in best]


def norm_words(text):
    return [w for w in (re.sub(r"[^a-z0-9]", "", t.lower()) for t in text.split()) if w]


def align_cuts(x, path, model_name):
    """Cut times (s) between slides, from Whisper word timestamps matched to docs/narration.md."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_narration
    from faster_whisper import WhisperModel

    slides = [t for _, t in make_narration.load()]
    ref, first = [], []
    for t in slides:
        first.append(len(ref))
        ref += norm_words(t)
    try:
        model = WhisperModel(model_name, device="cuda", compute_type="float16")
        segs, _ = model.transcribe(str(path), language="en", word_timestamps=True, beam_size=5)
        segs = list(segs)
    except Exception as e:  # no GPU / CUDA libs: fall back to CPU
        print(f"(Whisper on GPU failed: {type(e).__name__}; using CPU)")
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        segs = list(model.transcribe(str(path), language="en", word_timestamps=True, beam_size=5)[0])
    hyp, times = [], []
    for seg in segs:
        for w in seg.words:
            for t in norm_words(w.word):
                hyp.append(t)
                times.append((w.start, w.end))
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    r2h = {}
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            r2h[a + k] = b + k
    print(f"aligned {len(r2h)}/{len(ref)} narration words to the transcript")
    db, n = frame_db(x)
    cuts = []
    for s_i in first[1:]:
        before = [r2h[i] for i in range(s_i) if i in r2h]
        after = [r2h[i] for i in range(s_i, len(ref)) if i in r2h]
        if not before or not after:
            sys.exit("alignment failed: is this the narration of docs/narration.md?")
        lo, hi = times[before[-1]][1], times[after[0]][0]
        if hi - lo < 0.05:  # Whisper glued the words: search a small window around them
            lo, hi = lo - 0.25, hi + 0.25
        f0, f1 = max(0, int(lo * SR / n)), min(len(db), int(hi * SR / n) + 1)
        cuts.append((f0 + int(np.argmin(db[f0:f1]))) * n / SR)
    if np.any(np.diff([0.0] + cuts) < 3.0):
        sys.exit(f"implausible slide cuts {cuts}: check the audio follows docs/narration.md")
    return cuts


def assemble(clips, gap):
    parts, t, switch = [np.zeros(int(LEAD_S * SR), np.float32)], LEAD_S, []
    for i, c in enumerate(clips):
        parts.append(c)
        t += len(c) / SR
        if i < len(clips) - 1:
            switch.append(t + gap / 2)
            parts.append(np.zeros(int(gap * SR), np.float32))
            t += gap
    parts.append(np.zeros(int(TAIL_S * SR), np.float32))
    return np.concatenate(parts), switch


def write_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def render_slides(out_dir):
    """Slide images exported from the PowerPoint deck (docs/slides/deck.pptx, built by docs/slides/build_deck.js)."""
    paths = sorted((ROOT / "docs" / "slides").glob("slide_*.png"))
    if not paths:
        sys.exit("no docs/slides/slide_NN.png: export docs/slides/deck.pptx to 1920x1080 PNG first")
    return paths


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--audio-dir", type=Path, help="folder with slide_01.* ... slide_NN.* clips")
    g.add_argument("--audio", type=Path, help="single narration file with pauses between slides")
    ap.add_argument("--align", action="store_true",
                    help="with --audio: find slide boundaries by speech recognition (works with any TTS model)")
    ap.add_argument("--whisper-model", default="small.en")
    ap.add_argument("--gap", type=float, default=1.0, help="seconds of silence between slides (per-slide / --align)")
    ap.add_argument("--out", type=Path, default=ROOT / "video" / "can-we-trust-the-atoms.mp4")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="trustvideo_"))
    slides = render_slides(tmp / "slides")
    n = len(slides)

    if args.audio_dir:
        clips = []
        for i in range(1, n + 1):
            found = sorted(args.audio_dir.glob(f"slide_{i:02d}.*"))
            if not found:
                sys.exit(f"missing clip for slide {i}: expected {args.audio_dir}/slide_{i:02d}.mp3")
            clips.append(trim(decode(found[0])))
        audio, switch = assemble(clips, args.gap)
    elif args.align:
        x = decode(args.audio)
        cuts = [int(c * SR) for c in align_cuts(x, args.audio, args.whisper_model)]
        if len(cuts) != n - 1:
            sys.exit(f"narration has {len(cuts) + 1} slides but the deck has {n}")
        clips = [trim(c) for c in np.split(x, cuts)]
        audio, switch = assemble(clips, args.gap)
    else:
        audio = trim(decode(args.audio))
        switch = [LEAD_S + s for s in pauses(audio, n - 1)]
        audio = np.concatenate([np.zeros(int(LEAD_S * SR), np.float32), audio, np.zeros(int(TAIL_S * SR), np.float32)])

    total = len(audio) / SR
    bounds = [0.0] + switch + [total]
    wav = tmp / "narration.wav"
    write_wav(wav, audio)
    lst = tmp / "slides.txt"
    with open(lst, "w", encoding="utf-8") as fh:
        for p, a, b in zip(slides, bounds[:-1], bounds[1:]):
            fh.write(f"file '{p.as_posix()}'\nduration {b - a:.3f}\n")
        fh.write(f"file '{slides[-1].as_posix()}'\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(wav),
                    "-vf", "scale=1920:1080:flags=lanczos,fps=30,format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                    "-tune", "stillimage", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                    "-t", f"{total:.3f}", str(args.out)], check=True)
    print("slide timeline (s):")
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:]), 1):
        print(f"  slide {i}: {a:6.2f} - {b:6.2f}  ({b - a:5.2f} s)")
    m, s = divmod(total, 60)
    print(f"total {int(m)}:{s:05.2f} -> {args.out}")
    if total > 140:
        print("WARNING: longer than 2:20 - raise the ElevenLabs speed slightly (e.g. 1.05) and regenerate")


if __name__ == "__main__":
    main()
