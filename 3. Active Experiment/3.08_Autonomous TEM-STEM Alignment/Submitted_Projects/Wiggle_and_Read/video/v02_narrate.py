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
MIN_S = [8, 14, 13, 13, 9]
LINES = [
    "Hi, I'm Sakibul Islam Sazzad. For challenge three point eight, I tune a drifted probe corrector "
    "from its Ronchigram, where the public baseline scores zero.",
    "The idea is to wiggle a knob by a known amount. Each patch of the Ronchigram moves by the inverse "
    "Hessian of the aberration function times that change, so one linear fit measures all ten "
    "aberration coefficients at once.",
    "The first measurement already reads the hidden misalignment. Damped corrections, and averaging over "
    "the last cycles, grow the flat region from two to twenty six milliradians.",
    "Over thirty seeds the corrector scores ninety eight point four, and TEM focus and stigmation "
    "ninety nine, using a CTF bias I found in challenge one point nine.",
    "Wiggle a known knob and read the shifts. Code on GitHub. Thanks!",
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
