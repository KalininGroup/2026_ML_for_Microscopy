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
    "Hi, I'm Sakibul Islam Sazzad. For challenge three point nine, I audited the TEM-view twin and found "
    "four problems, each reproduced in a few lines.",
    "First, recorded images carry no shot noise at any dose, even in the realistic view. Second, the "
    "Ronchigram is identical for every specimen, thickness and stage position.",
    "Third, the restricted microscope reports the hidden calibration: the true pixel size, camera length "
    "and ellipticity reach every acquisition.",
    "Fourth, the built in CTF fitter reads about one nanometre too far underfocus and fails only near focus. "
    "Removing that bias raised my alignment score to ninety nine.",
    "Each finding comes with a suggested fix in TEM-view's code. Scripts are on GitHub. Thanks!",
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
