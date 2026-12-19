# Video: Perturb · Fit · Expose (Challenge 3.24)

[`MIC-challenge-3-24_Video.mp4`](MIC-challenge-3-24_Video.mp4) (in the repository and the submission archive): 121.2 s, 1920×1080, 30 fps, H.264 + AAC 48 kHz, narrated, with an English subtitle track (switch on in the player).

Subtitles: [MIC-challenge-3-24_Video.srt](MIC-challenge-3-24_Video.srt) (also embedded in the mp4), cue times from [scenes.json](scenes.json).

## Scenes and narration

Structure: opening (title, task) · schematic of the approach, one stage highlighted per line (~43 s) · live operator screen of one scored run (~53 s) · next steps (~11 s). Microscopist language; every abbreviation spelled out on screen and in the voice.

Each scene lasts as long as its narration clip plus 0.35 s before and 0.5 s after; live scenes hold 1–2 s longer so the image change can be seen. Slides: [slides/](slides/); voice clips: [voice/](voice/); timing: [scenes.json](scenes.json); script: [script.py](script.py), [narration.txt](narration.txt).

| # | Part | Scene | Slide title | Start (s) | Length (s) | Narration |
|--:|:--|:--|:--|--:|--:|:--|
| 1 | Opening | title | (title slide) | 0.0 | 7.3 | Perturb. Fit. Expose. Scanning electron microscope, SEM, setup in one simulated second. |
| 2 | Opening | task | The problem: unknown focus → one sharp frame | 7.3 | 8.9 | The task: from a defocused, astigmatic start, one sharp frame at a contrast-to-noise ratio, CNR, of five, fast. |
| 3 | Schematic | schem_perturb | Perturb: known focus steps | 16.2 | 8.6 | No search. Perturb: image pairs at known working-distance offsets; in an SEM, working distance sets focus. |
| 4 | Schematic | schem_fit | Fit: optical model on the spectra | 24.8 | 10.4 | Fit: the probe optical transfer function, OTF, fitted to the power spectra, gives defocus and astigmatism. A guard adds a pair if uncertain. |
| 5 | Schematic | schem_correct | Correct: focus and stigmator | 35.2 | 3.6 | Correct: focus, then one stigmator step. |
| 6 | Schematic | schem_expose | Expose: Rose-criterion dose | 38.8 | 7.6 | Expose: the Rose criterion, signal five times the noise, sets the dose and the fastest allowed scan. |
| 7 | Schematic | schem_profiles | Profiles: one YAML per instrument | 46.4 | 12.3 | Held-out on the twin simulator: all 390 pass, score 0.981. With real currents: all 390 pass, 0.967. |
| 8 | Live run | perturb | 1 · Perturb: through-focus pairs, known ΔWD | 58.7 | 11.9 | Now the live run on the twin. Coarse pair at plus and minus six micrometers. Fine pair at plus and minus zero point six, centred on the coarse estimate. |
| 9 | Live run | fit | 2 · Fit: OTF model on the power spectra | 70.6 | 14.4 | The power spectra of the fine pair: the long axis turns between the two frames. That is two-fold astigmatism. The OTF fit returns focus and astigmatism. No focus sweep. |
| 10 | Live run | focus | 3 · Correct: working distance to focus | 85.0 | 6.5 | Working distance to the fitted focus. Residual two-fold astigmatism. |
| 11 | Live run | stig | 4 · Correct: one stigmator step | 91.5 | 5.5 | One stigmator step from the response matrix. Corrected. |
| 12 | Live run | expose | 5 · Expose: Rose-criterion dose | 96.9 | 13.7 | Rose criterion: thirty nanoamps at scan rate two. Final frame: zero point seven nanometers, under the two-nanometer target. One second of simulated instrument time. |
| 13 | Next steps | outlook | Next steps | 110.6 | 10.6 | Next: a full probe model, in-situ contrast measurement, real-tool settle times and hysteresis-safe focusing, then the real Gemini SEM. |

The settings panel follows the real call log of the run: [call_log.txt](call_log.txt) (every SmartSEM call with the instrument clock and the twin's answer).

## Live screen

The live scenes show the scored run (S1-a seed 0, twin profile) as an operator would see it: the four focus frames the controller grabbed, then the live view at the final pixel size after each decision (focus set, stigmator set) and the scored final image. The intermediate live views come from `live.py`, which replays the run's settings on a fresh session; they are display frames, not part of the scored run. The settings panel shows the values sent through SmartSEM; the instrument clock follows the run's command costs (0.05 s per WD or stigmator change, 0.2 s per current change, frame time per grab), shown in the decision order focus → stigmator → current.

## Build

```sh
python docs/video/capture.py CAP.npz                      # scored S1-a seed-0 run on the harness, with the SmartSEM call log
python docs/video/live.py CAP.npz LIVE.npz                 # operator-screen frames after each decision (display only)
SEM_S1_TTS=/path/to/speak python docs/video/make_video.py voice OUTDIR   # narration -> one WAV per scene (Kokoro af_heart); optional, build reuses voice/*.wav
python docs/video/make_video.py build CAP.npz LIVE.npz OUTDIR docs/video/MIC-challenge-3-24_Video.mp4   # also writes the .srt
ffmpeg -i docs/video/MIC-challenge-3-24_Video.mp4 -i docs/video/MIC-challenge-3-24_Video.srt -map 0 -map 1 -c copy -c:s mov_text OUT.mp4   # embed subtitles
python docs/video/make_video.py micrographs CAP.npz docs/figures/micrographs.png
```

Results numbers in the slides and the narration are read from `results/*.csv` (held-out seeds 70–199). `build` refuses to run if the narration no longer matches the CSVs. It also checks every slide for text outside the frame or overlapping other text or plots.

## Tools

| Tool | Version | Use |
|:--|:--|:--|
| Python | 3.13.18 | slides, live-screen animation, timing, audio track |
| Matplotlib | 3.11.2 | slide rendering (1920×1080) |
| NumPy | 2.5.5 | data, audio concatenation |
| FFmpeg | 5.1.9 | per-scene H.264 clips with 0.3 s fades, concat demuxer, AAC mux (video stream copied, not re-encoded) |
| Kokoro TTS | v1.0 FP16 ONNX, kokoro-onnx 0.6.1, ONNX Runtime 1.23.2 | voice `af_heart`, American English, speed 1.0, 24 kHz mono |

Kokoro assets (SHA-256): `kokoro-v1.0.fp16.onnx` c1610a85…0204, `voices-v1.0.bin` bca610b8…f7d.
Live scenes: Matplotlib frames at 15 fps (raster-scan reveal, settings panel, decisions), up-sampled to 30 fps by FFmpeg. Other slides: static frames with FFmpeg fades.
