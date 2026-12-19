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
MIN_S = [7, 11, 13, 14, 12, 11, 8]
LINES = [
    "Hi, I'm Sakibul Islam Sazzad. For challenge one point two seven, I fill in missing parts of "
    "AFM, PFM, KPFM and STEM images, and give an uncertainty you can trust.",
    "Each image teaches its own model. Scan lines, streaks, holes, dropped pixels and stopped scans: "
    "the middle row is my fill, and the bottom row shows where I am guessing.",
    "I measure each image's spatial covariance from its known pixels only, so scan-line anisotropy "
    "and the STEM lattice come for free. Kriging then gives a fill and a variance for every pixel. "
    "For a stopped scan, the fill relaxes to the mean at the image's own decorrelation rate.",
    "On the official server, against a harmonic fill, the CRPS drops by ten to forty one percent, "
    "and the ninety percent intervals now cover eighty eight to ninety one percent of the truth.",
    "The calibration never saw the answers. I hide known pixels with the same mask, fill them, "
    "and set the error bars so their coverage is honest. It held on the hidden truth.",
    "The server's error maps show where it fails: large holes and stopped scans stay hardest, and "
    "STEM is limited by shot noise. But the error bars stay honest.",
    "Each image's own covariance, plus honest calibration, beats a smooth fill. Everything reruns with "
    "one command. The code is on GitHub. Thanks!",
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
