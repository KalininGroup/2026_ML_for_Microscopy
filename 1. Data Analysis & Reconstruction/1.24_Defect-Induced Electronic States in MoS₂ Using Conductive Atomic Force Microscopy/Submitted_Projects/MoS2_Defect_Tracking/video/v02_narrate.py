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
MIN_S = [7, 12, 11, 12, 14, 8]
LINES = [
    "Hi, I'm Sakibul Islam Sazzad. For challenge one point two four, I track individual defects in "
    "molybdenum disulfide through a full bias sweep of conductive AFM, with no prior knowledge.",
    "The topography is featureless, so I align the scans on the defects themselves, using contrast "
    "that ignores sign. Drift is up to four nanometres per sweep. Frames where no defect is visible "
    "get interpolated positions, and a flag.",
    "A defect is a blob that recurs across the sweep. For each bias I compare it with the same scan "
    "rows around it, which cancels line streaks, and use four repeats for an error bar.",
    "The background turns on at plus point six volts, as expected for n-type material. The two strong "
    "defects pass up to two nanoamps less, and vanish into the background across the gap.",
    "But inside the gap, the same defects carry extra current: an occupied in-gap state. It peaks at "
    "minus point four volts sweeping down, and minus point six sweeping up. The ten nanometre scans "
    "show the same point two volt shift.",
    "Two defect classes, one in-gap level, and every unreliable bias flagged. The code is on GitHub. "
    "Thanks!",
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
