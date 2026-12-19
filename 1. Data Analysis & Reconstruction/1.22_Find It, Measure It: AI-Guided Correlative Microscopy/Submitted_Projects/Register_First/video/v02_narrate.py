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
    "Hi, I'm Sakibul Islam Sazzad. For challenge one point twenty two, I combine SE, BSD, EDS and AFM "
    "on brass, a polymer blend and a superconducting wire.",
    "First lesson: the stored coordinates were micrometres off. Re-registered, the BSD height matches AFM "
    "at zero point nine two. BSD contrast is relief, the phases come from EDS K lines, and the pit is X-ray shadowing.",
    "On the polymer, EDS only sees the silicon substrate, but dark BSD disks are eighty percent compliant "
    "in FIRE, as LDPE droplets in polystyrene should be.",
    "On the wire, filaments stand a hundred forty nanometres above the copper, the tantalum map is not in "
    "the spectra, and Sn to Nb outliers among six hundred subelements are queued for detailed scans.",
    "Register on shared physics first, and let every recommendation name its evidence. Code on GitHub. Thanks!",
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
