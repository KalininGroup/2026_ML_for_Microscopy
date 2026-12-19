"""Transcribe a voice recording with word times (faster-whisper, CPU), for timing the video to the voice.

    python transcribe.py <audio or video file> <output folder> [--model medium.en] [--models <folder for model files>]

Writes words.json (every word with start and end in seconds) and segments.txt (one line per spoken segment) into the
output folder. Nothing is sent anywhere; the model files are downloaded once into the models folder.
"""
import json
import sys
from pathlib import Path


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    source, out = Path(argv[1]), Path(argv[2])
    model_name = argv[argv.index("--model") + 1] if "--model" in argv else "medium.en"
    models = Path(argv[argv.index("--models") + 1]) if "--models" in argv else out / "models"
    out.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)

    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, device="cpu", compute_type="int8", download_root=str(models))
    segments, info = model.transcribe(str(source), language="en", word_timestamps=True, vad_filter=False,
                                      beam_size=5, condition_on_previous_text=False)
    words, lines = [], []
    for seg in segments:
        lines.append(f"{seg.start:7.2f} {seg.end:7.2f}  {seg.text.strip()}")
        for w in seg.words or []:
            words.append({"start": round(w.start, 2), "end": round(w.end, 2), "word": w.word.strip(), "p": round(w.probability, 2)})
    (out / "words.json").write_text(json.dumps({"duration": info.duration, "words": words}, indent=1), encoding="utf-8")
    (out / "segments.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(words)} words, {len(lines)} segments, audio {info.duration:.2f} s")
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
