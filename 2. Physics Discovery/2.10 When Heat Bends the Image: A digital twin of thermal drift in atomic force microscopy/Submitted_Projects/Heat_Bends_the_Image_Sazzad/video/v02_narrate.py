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
MIN_S = [8, 14, 14, 14, 15, 8]
LINES = [
    "Hi, I'm Sakibul Islam Sazzad. For challenge two point one zero, I built a digital twin that "
    "turns a stage heating programme into tip sample drift and the distorted AFM image it causes.",
    "The twin has seven thermal parts, a PI controlled heater and four noisy holder sensors. The "
    "slow parts, the scanner, head and frame, keep warming long after the stage reaches its "
    "plateau, so drift continues into the hold.",
    "During the ramp, half a micron of drift inside one frame shears the lattice. In the hold it "
    "falls from forty to four nanometres per frame, while the warm scanner adds a one percent scale error.",
    "Faster heating gets to temperature sooner but drifts more there. A slipping clamp makes the "
    "first cycle different; after that, cycles repeat to a fraction of a nanometre.",
    "On a programme never used for tuning, an uncalibrated twin is far off. One calibration run "
    "lets four sensors predict y and z drift to a few nanometres, and one drift fix per frame "
    "catches the clamp slip.",
    "Slow parts set the drift. Calibrate once, and correct live. The code is on GitHub. Thanks!",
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
