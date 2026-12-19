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
MIN_S = [8, 14, 14, 15, 13, 12, 8]
LINES = [
    "Hi, I'm Sakibul Islam Sazzad. For challenge three point two one, I design electron dose maps "
    "that print exactly the target nanostructure, and test what happens when the process drifts.",
    "The starter solver fits the exposure to a fixed level by least squares, so thin features never "
    "cross the threshold. I optimise the printed pattern itself: a logistic loss on a sigmoid "
    "development model, made sharper in three stages. A robust version averages over sampled "
    "process errors, and a small ridge model gives a fast warm start.",
    "With the starter's own simulator and scoring, held-out IoU goes from point three two to point "
    "nine nine nine, and unseen bowties from point eight to one.",
    "Under process shift, the robust plan fixes gain and blur errors, but an unknown one nanometre "
    "drift caps any fixed plan, even an oracle. One calibration exposure recovers gain, blur and "
    "drift, and IoU returns to almost one.",
    "In the digital twin, a high beam current makes each dwell tick a big dose step. Planning "
    "through that quantisation brings executed IoU from point six four back to one.",
    "The hardest case is rings under drift: they print, but displaced.",
    "So: optimise what you print, and measure drift before you trust a plan. The code is on GitHub. Thanks!",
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
