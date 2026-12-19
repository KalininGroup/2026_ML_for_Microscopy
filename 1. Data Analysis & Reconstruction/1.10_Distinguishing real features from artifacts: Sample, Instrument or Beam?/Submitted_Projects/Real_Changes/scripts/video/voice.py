"""Speak the narration with the Kokoro-82M voice model and put it on the video. Two steps around a render:

    python scripts/video/voice.py speak [voice]     speak every scene of VIDEO_SCRIPT.md at one speed, so that all
                                                    of it fits in two minutes; writes reports/video/voice/*.wav and
                                                    durations.json, which explainer.py then uses for scene lengths
    pixi run --manifest-path scripts/video/pixi.toml video          render, with each scene as long as its speech
    python scripts/video/voice.py mix [ffmpeg]      put the speech on the rendered explainer.mp4, each scene's speech
                                                    at that scene's start (the picture is not re-encoded)

Needs: pip install kokoro soundfile en_core_web_sm (Python 3.10-3.12); the model downloads on first use.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

VIDEO = Path(__file__).resolve().parents[2] / "reports" / "video"
VOICE = VIDEO / "voice"
RATE = 24000
LIMIT = 119.0            # seconds: the whole video
GAP = 0.6                # seconds of quiet at the end of each scene
EXTRA = {"Recap": 2.0}   # scenes whose pictures need more time than their speech
SAY = {"macro-F1": "macro F one", "0.92": "zero point nine two", ";": ","}   # how the voice should read these


def scenes() -> list[tuple[str, float, str]]:
    """(name, start in seconds, spoken text) of every scene, from VIDEO_SCRIPT.md."""
    found = re.findall(r"\*\*(\d+):(\d+) ([^*]+)\.\*\* (.+)", (VIDEO / "VIDEO_SCRIPT.md").read_text())
    return [(name, int(m) * 60 + int(s), text.strip()) for m, s, name, text in found]


def spoken(pipe, voice: str, text: str, speed: float) -> np.ndarray:
    for a, b in SAY.items():
        text = text.replace(a, b)
    parts = [np.asarray(audio) for _, _, audio in pipe(text, voice=voice, speed=speed)]
    audio = np.concatenate([np.concatenate([p, np.zeros(int(0.1 * RATE), np.float32)]) for p in parts])
    loud = np.flatnonzero(np.abs(audio) > 1e-3)
    return audio[: loud[-1] + int(0.08 * RATE)] if len(loud) else audio


def speak(voice: str = "af_heart", start: str = "1.0"):
    """The slowest speed, in steps of 0.02, at which the whole narration fits in LIMIT seconds; tries `start` first."""
    from kokoro import KPipeline

    pipe, parts = KPipeline(lang_code=voice[0]), scenes()
    def fit(speed):
        audio = {name: spoken(pipe, voice, text, speed) for name, _, text in parts}
        total = sum(len(a) / RATE + GAP + EXTRA.get(n, 0) for n, a in audio.items())
        print(f"speed {speed:.2f}: {total:.1f} s")
        return audio, total <= LIMIT

    audio, fits = fit(float(start))
    low, high = float(start), 1.4                            # bisection: speech gets shorter as the speed goes up
    while not fits:
        audio = None
        while high - low > 0.02:
            speed = round((low + high) / 2, 2)
            tried, fits = fit(speed)
            if fits:
                high, audio = speed, tried
            else:
                low = speed
        if audio is None:
            audio, fits = fit(high)
        fits = True
    VOICE.mkdir(exist_ok=True)
    for name, a in audio.items():
        sf.write(VOICE / f"{name}.wav", a, RATE)
    durations = {n: round(len(a) / RATE + GAP + EXTRA.get(n, 0), 2) for n, a in audio.items()}
    (VOICE / "durations.json").write_text(json.dumps(durations, indent=1) + "\n")


def mix(ffmpeg: str = "ffmpeg"):
    video = VIDEO / "explainer.mp4"
    info = subprocess.run([ffmpeg, "-i", str(video)], capture_output=True, text=True).stderr
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info).groups()
    length = 3600 * int(h) + 60 * int(m) + float(s)
    track = np.zeros(int((length + 1) * RATE), np.float32)
    lengths, start = json.loads((VOICE / "durations.json").read_text()), 0.0
    for name, _, _ in scenes():        # exact scene starts from the durations; the script's m:ss are rounded
        audio, _ = sf.read(VOICE / f"{name}.wav", dtype="float32")
        at = int((start + 0.25) * RATE)
        start += lengths[name]
        track[at:at + len(audio)] += audio[: len(track) - at]
    track = track[: int(length * RATE)] / max(1e-6, np.abs(track).max()) * 0.9
    with tempfile.TemporaryDirectory() as tmp:
        wav, out = Path(tmp) / "voice.wav", Path(tmp) / "voiced.mp4"
        sf.write(wav, track, RATE)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(video), "-i", str(wav), "-map", "0:v",
                        "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", str(out)],
                       check=True)
        video.write_bytes(out.read_bytes())
    print("written", video, f"({length:.1f} s)")


if __name__ == "__main__":
    {"speak": speak, "mix": mix}[sys.argv[1]](*sys.argv[2:])
