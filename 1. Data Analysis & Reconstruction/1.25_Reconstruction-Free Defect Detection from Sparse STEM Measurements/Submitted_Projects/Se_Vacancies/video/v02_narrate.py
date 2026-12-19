import json
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

# --- settings ---
MODEL = "/home/claude/tts/kokoro-v1.0.onnx"
VOICES = "/home/claude/tts/voices-v1.0.bin"
OUT = "work/video/"
VOICE = "am_michael"
SPEED = 1.22
LEAD_S = 0.5        # silence before speech in each scene
TAIL_S = 0.7        # silence after speech before the cut
MIN_S = [7, 10, 11, 14, 14, 13, 9]
LINES = [
    "Hi, I'm Sakibul Islam Sazzad. For challenge one point two five, I find atomic defects in "
    "tungsten diselenide directly from sparse STEM scans, without reconstructing the image.",
    "I use all one hundred seven labelled frames: train on the first thirty five, and test once on "
    "seventy two held-out frames. Both pipelines get exactly the same measured pixels.",
    "First, I fit the periodic lattice to the measured pixels only; its maxima are the atomic "
    "columns. At each column I measure the intensity deficit, either from the raw samples, or "
    "from a harmonic reconstruction. The same classifier decides for both.",
    "With twenty percent of pixels, direct detection reaches F one of point seven eight five, "
    "with eleven picometre error. Reconstruction gives point seven seven seven, and is slower. "
    "A row-skip scan with the same dose only reaches point four nine.",
    "And the physics. The lattice gives a pixel size of twenty point five picometres. Blue-labelled "
    "defects sit on selenium columns at exactly half intensity, a single selenium vacancy. Green "
    "ones are dark: both selenium atoms are gone.",
    "Double vacancies are found almost perfectly; the faint single vacancies cause the misses. "
    "And one in five false alarms looks vacancy-dark in the full frame, so the labels miss defects.",
    "So: reconstruction is not needed, scan geometry matters most, and the defects are identified "
    "physically. Everything reruns with one command. The code is on GitHub. Thanks!",
]

# --- synthesize each scene, pad, record the scene length ---
kok = Kokoro(MODEL, VOICES)
plan = []
for i, text in enumerate(LINES):
    audio, sr = kok.create(text, voice=VOICE, speed=SPEED, lang="en-us")
    speech_s = len(audio) / sr
    scene_s = max(MIN_S[i], round(LEAD_S + speech_s + TAIL_S, 2))
    pad_head = np.zeros(int(LEAD_S * sr), np.float32)
    pad_tail = np.zeros(int(scene_s * sr) - len(audio) - len(pad_head), np.float32)
    clip = np.concatenate([pad_head, audio.astype(np.float32), pad_tail])
    sf.write(OUT + "voice%02d.wav" % i, clip, sr)
    plan.append({"scene": i, "speech_s": round(speech_s, 2), "scene_s": scene_s})
    print(plan[-1])
total = sum(p["scene_s"] for p in plan)
json.dump(plan, open(OUT + "voice_plan.json", "w"), indent=1)
print("total seconds:", round(total, 1))
