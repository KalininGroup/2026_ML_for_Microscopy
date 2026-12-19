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
MIN_S = [8, 13, 15, 13, 12, 8]
LINES = [
    "Hi, I'm Sakibul Islam Sazzad. For challenge three point one nine, I measure the carbide "
    "fraction in cast iron from S E M images, and decide when to stop imaging.",
    "A gradient boosted pixel classifier on multiscale texture features is trained on two "
    "specimens and tested on the third. It handles most regions, but one giant as cast carbide is "
    "unlike anything in training.",
    "The main finding: a second cheap detector beats more dwell time. Adding low dwell secondary "
    "electrons lowers the error, while high dwell costs twenty to thirty times more and does not "
    "help. The limit is the specimen, not the noise.",
    "The gap between the backscatter and secondary electron estimates predicts the error, so the "
    "policy accepts when they agree and abstains when they do not.",
    "It works on the quenched specimens and fails visibly on the as cast one. A plausibility check, "
    "added afterwards and reported separately, catches that case.",
    "Ask for a second detector before more dwell. The code and notebook are on GitHub. Thanks!",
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
