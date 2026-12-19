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
MIN_S = [8, 14, 14, 13, 15, 8]
LINES = [
    "Hi, I'm Sakibul Islam Sazzad. For challenge three point two zero, I decide when an electron "
    "hologram phase measurement can be trusted, and when more frames are worth taking.",
    "I sum the sideband waves over all pairs before taking the phase, so noise wraps only once. "
    "The error bar comes from a photon noise bootstrap through the same aperture, with the noise "
    "level measured in an empty part of the Fourier plane. Each look also checks fringe strength, "
    "stability between the two halves, and whether the budget can still succeed.",
    "On held out scenes, we accept forty five correctly with no wrong accepts, using about half "
    "the frames of the starter's quality gate.",
    "Most of the saving comes from stopping hopeless scenes early: no fringes, or too little signal "
    "for the budget.",
    "The error bars are calibrated: on synthetic truth the normalised error has unit spread, and on "
    "thirty eight real vacuum holograms the noise model matches within nine percent, on both detectors.",
    "A biased reference still fools every method, so that needs a second reference. The code is on GitHub. Thanks!",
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
