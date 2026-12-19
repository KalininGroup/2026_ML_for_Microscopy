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
MIN_S = [8, 13, 13, 15, 14, 14, 8]
LINES = [
    "Hi, I'm Sakibul Islam Sazzad. For challenge one point one eight, I ask whether denoising a "
    "STEM image reveals atom columns, or invents and deletes them.",
    "I keep the starter atom finder fixed and change only its input: raw, two Gaussian filters, "
    "non-local means, and total variation. For trust, I re-detect each image twenty four times with "
    "extra noise, and I audit every column the filter adds or removes. All settings were frozen on "
    "synthetic validation data.",
    "On the simulated noise ladder, smoothing works. A one pixel Gaussian lifts F1 from point eight "
    "four to point nine seven, and the columns it adds are almost all real.",
    "On the real particles, it does not transfer. The filters add almost nothing, and the columns "
    "they remove are nearly ninety percent real. Every enhanced pipeline scores below the raw image.",
    "Noise-stress stability ranks columns better than the starter confidence on all five pipelines. "
    "Keeping the most stable half of raw images cuts the failure rate from twenty one percent to two.",
    "Its limits: stable false positives on the border look like real but unlabelled columns, and on "
    "smoothed input, stability saturates. It measures smoothness, not truth.",
    "So, audit enhanced results against the raw detections. The code is on GitHub. Thanks!",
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
