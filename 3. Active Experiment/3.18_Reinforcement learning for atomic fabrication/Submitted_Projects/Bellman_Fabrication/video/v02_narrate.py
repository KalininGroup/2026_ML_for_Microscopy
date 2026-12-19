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
MIN_S = [8, 14, 15, 13, 9]
LINES = [
    "Hi, I'm Sakibul Islam Sazzad. For challenge three point one eight, I control an electron beam "
    "that moves silicon atoms through graphene into a target structure.",
    "Every observation already contains the exchange, miss and damage probabilities. So instead of "
    "learning by trial and error, I solve the Bellman equation exactly over every reachable "
    "configuration, at every decision.",
    "On two hundred paired episodes per task, it ties the library's best planner and clearly beats "
    "greedy and dose aware control. The starter's Q learners finish nine or four of sixteen.",
    "It uses eight percent less exposure than the planner on the trimer, and its value function "
    "forecasts the success rate before the first beam command.",
    "When the model is known, compute the optimal policy. It is the ceiling for any learned agent. "
    "Code on GitHub. Thanks!",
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
