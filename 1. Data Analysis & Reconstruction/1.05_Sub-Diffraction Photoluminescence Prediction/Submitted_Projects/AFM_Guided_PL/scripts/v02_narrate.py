import json
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

# --- settings ---
MODEL = "tts/kokoro-v1.0.onnx"
VOICES = "tts/voices-v1.0.bin"
OUT = "video/"
VOICE = "am_michael"
SPEED = 1.22
LEAD_S = 0.5        # silence before speech in each scene
TAIL_S = 0.7        # silence after speech before the cut
MIN_S = [7, 9, 10, 10, 12, 9, 12, 11, 8]
LINES = [
    "Hi, I'm Sakibul Islam Sazzad. For challenge one point five, I predict perovskite "
    "photoluminescence below the diffraction limit from correlated A F M, with error bars.",
    "The same region was measured with A F M, time-resolved E F M, Kelvin probe and P L. "
    "A F M resolves single wrinkles; the P L is blurred into half-micron pixels.",
    "I register the raw P L onto the A F M frame: a flip, a two hundred seventy five degree "
    "rotation, and unit scale. Each P L pixel becomes a known footprint, with a P S F of point "
    "six microns.",
    "That footprint is a forward operator. True P L is A F M features plus a smooth residual, "
    "and it must reproduce the measured P L once blurred. The mean and uncertainty are exact.",
    "Deconvolution alone gives a smooth map. The A F M guided reconstruction resolves "
    "one-micron bright bands on individual wrinkle ridges, and passes through the measured pixels.",
    "On held-out blocks, R squared is point seven one, versus point four one without A F M, "
    "and the error bars are calibrated.",
    "P L is brighter on ridges, where E F M photo-charging is faster and deeper. Lifetimes of "
    "eleven to fourteen nanoseconds, and the slow ion-like recovery, are uniform. So ridges "
    "generate or emit more light.",
    "It is robust. Nested cross-validation gives the same score, quarter-micron registration "
    "errors barely change it, and synthetic tests recover sub-diffraction detail at point nine "
    "eight.",
    "A physics-first pipeline: seventy one percent of held-out P L from A F M, with honest "
    "uncertainty, on a laptop. The code is on GitHub. Thanks!",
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
