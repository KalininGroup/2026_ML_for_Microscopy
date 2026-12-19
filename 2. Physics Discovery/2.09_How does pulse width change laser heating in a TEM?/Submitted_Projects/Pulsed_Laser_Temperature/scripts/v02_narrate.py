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
MIN_S = [8, 12, 15, 12, 14, 12, 10]
LINES = [
    "Hi, I'm Sakibul Islam Sazzad. For challenge two point nine, I model laser heating of a "
    "tungsten selenide precursor on suspended graphene and on molybdenum diselenide, and ask "
    "whether a shorter pulse is worth testing.",
    "First, calibration. Converting the published EELS exciton shifts to temperature gives "
    "fifteen kelvin per milliwatt, close to the published seventeen. Geometry alone predicts "
    "about a hundred, so only about fifteen percent of the nominal absorbed power heats the "
    "film. I fit that factor and carry it through.",
    "The radial model shows two timescales. The suspended hole heats in under a microsecond, "
    "but the silicon nitride membrane keeps heating for milliseconds, which a one-temperature "
    "model misses. A three hundred microsecond pulse reaches seventy four percent of the "
    "ten millisecond rise, under both calibration hypotheses.",
    "For the stretch goal: across a molybdenum diselenide hole, the centre is one hundred fifty "
    "to five hundred fifty kelvin hotter than the edge. That gradient forms in microseconds, "
    "so it is the same for both pulse widths.",
    "Both movies crystallise from about ten milliwatts, and on molybdenum diselenide the "
    "nine point two milliwatt frame already shows a point two six nanometre lattice. Equal "
    "onsets mean the model overheats molybdenum diselenide; the movies put it near eight "
    "hundred sixty kelvin for ten milliseconds, and seven hundred fifteen for three hundred "
    "microseconds.",
    "Recommendation: test three hundred microseconds on molybdenum diselenide as a power ladder "
    "up to fourteen milliwatts. About twelve point four milliwatts matches the ten millisecond "
    "temperature, with twenty five times less energy per pulse.",
    "One measurement could change this: a pulse-gated temperature. If the short and long pulses "
    "heat equally, test at nine point two milliwatts instead. The notebook is on GitHub. Thanks!",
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
