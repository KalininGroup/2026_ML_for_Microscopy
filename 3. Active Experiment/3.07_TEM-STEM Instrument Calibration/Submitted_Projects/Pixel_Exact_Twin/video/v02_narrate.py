import json
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

# --- settings ---
MODEL = "tts/kokoro-v1.0.onnx"   # kokoro-onnx GitHub release files
VOICES = "tts/voices-v1.0.bin"
OUT = "work/video/"
VOICE = "am_michael"
SPEED = 1.22
LEAD_S = 0.5        # silence before speech in each scene
TAIL_S = 0.7        # silence after speech before the cut
MIN_S = [8, 14, 14, 12, 14, 13, 8]
LINES = [
    "Hi, I'm Sakibul Islam Sazzad. For challenge three point seven, I recover the hidden settings "
    "of the TEM view mystery instrument from its three recorded images.",
    "The key observation: the twin renders exactly the same atoms every time. So instead of "
    "summary statistics, I compare every pixel with the twin, using the exact Poisson likelihood, "
    "in three small fits: diffraction, then STEM, then the TEM focal series.",
    "The fitted twin explains the mystery data down to shot noise. The residuals are white, with "
    "unit spread.",
    "The Thon rings match across the whole focal series, which fixes the spherical aberration, the "
    "convergence and the focal spread.",
    "On twelve synthetic instruments with known answers, the organizers' scorer gives eighty three "
    "point five, against thirteen point five for the default instrument.",
    "The only weak point is physics, not the fit: these images see chromatic aberration and energy "
    "spread only through their product, the focal spread, which we measure within one percent.",
    "A zero loss EELS spectrum would separate the two. Everything runs from one script on GitHub. Thanks!",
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
