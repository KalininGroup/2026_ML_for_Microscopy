# Video script — "Can we trust the atoms?" (target ≈ 2:10, hard limit 2:20)

**Repository:** https://github.com/Jesus-OP/can-we-trust-the-atoms

The voice-over is generated with a text-to-speech voice (ElevenLabs). The narration text, one
section per slide, lives in `docs/narration.md`. It is written for TTS: numbers appear the way
they should be read, and there are no symbols such as "%" or "→". The video is assembled
automatically from the slides (`docs/slides/deck.pptx`, built by `docs/slides/build_deck.js` and exported to `docs/slides/slide_NN.png`) and the audio by `scripts/build_video.py`, with
exactly 1 s of silence between slides. Numbers match `outputs/RESULTS.md` (frozen method,
official scorer).

| Approx. time | Slide | On screen |
|---|---|---|
| 0:00–0:13 | 1. Title | Raw vs misspecified-denoised experimental image |
| 0:13–0:27 | 2. Cleaner ≠ more correct | Three bullet points |
| 0:27–0:44 | 3. Trust layer | Five-step list |
| 0:44–1:07 | 4. Results | Enhancer comparison figure |
| 1:07–1:29 | 5. Erased atoms | Erasure figure (blue diamonds = erased flags) |
| 1:29–1:47 | 6. Invented columns, uncertainty | Audit figure (a, b, c) |
| 1:47–2:02 | 7. Where it fails | Single overlay row |
| 2:02–2:12 | 8. Take-home | Take-home + QR code |

The timings come from a dry run with a local TTS voice (306 spoken words, 2:12 including the
gaps). ElevenLabs voices usually speak at 140–160 words/min, which gives 2:05–2:20.

## Step 1 — generate the text files

```
python scripts/make_narration.py
```

This writes to `docs/elevenlabs/`:
* `full_plain.txt`: the whole narration, one paragraph per slide, no tags. **This is the one we
  use** (works with any ElevenLabs model);
* `full_with_breaks.txt`: the same text with `<break time="1.0s" />` between slides (only for
  models that honour breaks: Multilingual v2, Flash/Turbo v2.5);
* `slide_01.txt` … `slide_08.txt`: one clip per slide (fallback).

## Step 2 — generate the voice in ElevenLabs (one export)

* **Model:** Eleven v4 (any model works with `full_plain.txt`). **Voice:** Roger. Speed 1.0;
  if the final video is longer than 2:20, use speed 1.05–1.10 and regenerate.
* Paste `full_plain.txt` in one go, generate, and save the file as `audio/full.mp3`.

## Step 3 — build the video

```
pip install faster-whisper            # once; only needed for --align
python scripts/build_video.py --audio audio/full.mp3 --align
```

`--align` transcribes the audio locally with Whisper (word timestamps; GPU if available, CPU
otherwise, about one minute). It matches the words to `docs/narration.md` and cuts the audio at
the quietest point between the last word of one slide and the first word of the next. It then
reassembles the audio with exactly 1.0 s of silence between slides, and each slide changes in the
middle of that silence. The output is `video/can-we-trust-the-atoms.mp4` (1920×1080, H.264 + AAC,
30 fps). The script prints the slide timeline and warns if the video is longer than 2:20.

Other modes:
* `--audio-dir audio` with per-slide clips `slide_01.mp3` … `slide_08.mp3`;
* `--audio audio/full.mp3` without `--align` for audio made from `full_with_breaks.txt` (the
  slides switch at the 7 longest pauses).

Dry run with a local Windows voice and no special pauses: `--align` matched 281 of 298 words,
gave the same slide timeline as the per-slide clips (within 0.4 s), and a total of 2:11.

## Checks before uploading
* Watch the whole video once: does each slide change when its sentence starts?
* Total length ≤ 2:20.
* The voice says "pixels", never nanometres: the data have no per-image calibration.
