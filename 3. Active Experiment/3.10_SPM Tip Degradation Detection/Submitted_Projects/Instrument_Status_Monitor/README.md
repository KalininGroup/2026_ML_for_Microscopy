# Instrument Status Monitor (Team AhnKen)

Online detection of AFM tip degradation, one scan line after onset.
Machine Learning for Microscopy Hackathon 3, Challenge 3.10 (SPM Tip Degradation Detection).

[![Two-minute project video](https://img.youtube.com/vi/RIAvFc-bmN8/maxresdefault.jpg)](https://youtu.be/RIAvFc-bmN8)

*Two-minute project video (click to play on YouTube)*

- **Video:** https://youtu.be/RIAvFc-bmN8
- **Project page:** https://jongguk.github.io/instrument-status-monitor/
- **Two-page summary:** [`docs/TeamAhnKen_Challenge3.10_summary.pdf`](docs/TeamAhnKen_Challenge3.10_summary.pdf)
- **Detector code:** [`code/`](code/) (`tipsentinel.detector:TipSentinelDetector`)
- **Blind test predictions:** [`code/predictions_blind.csv`](code/predictions_blind.csv) (50 scans)

## Result (public validation split, official `score.py`, τ = 0.5)

| Detector | Post-onset time lost | Mean / median delay (lines) | Timely / premature / missed | Macro-F1 |
|---|---|---|---|---|
| Organizer baseline | 66.0% | 283 / 184 | 16 / 1 / 23 | 0.25 |
| Codex GPT-6.3 Astra | 37.3% | 160 | 28 / 2 / 10 | |
| Gemini 4 Neon | 32.5% | 140 | 30 / 2 / 8 | |
| Claude Opus 5.5 | 63.4% | 272 | 16 / 3 / 21 | |
| **Merged model (submitted)** | **32.4%** | **139 / 2** | **30 / 2 / 8** | **0.69** |

All detectors are calibrated to the same false-alarm threshold (at most 5% of the 40 pooled clean train and validation scans).

## Run it

The detector runs in the organizers' participant runtime (CPython 3.12, numpy and scipy only; no GPU or network) and takes about 11 s per 1,024-line scan on one CPU core. Outputs are bit-identical between runs.

Windows:

```powershell
cd code
powershell -ExecutionPolicy Bypass -File run_blind.ps1 -Package <extracted blind-test package> -Out predictions.csv
```

Linux or macOS:

```sh
cd code
sh run_blind.sh <extracted blind-test package>
```

To stream and score the validation split with the organizers' harness, put `code/` on `PYTHONPATH` and run, from inside the challenge package:

```sh
python -B code/evaluation/score.py run --detector tipsentinel.detector:TipSentinelDetector \
  --manifest data/gated/val/manifest.json --scans data/gated/val --out runs/val --workers 4
python code/evaluation/score.py score --pred runs/val --labels data/release/val/manifest_val.json --tau 0.5
```

## How it was built

We gave three AI coding agents (Codex GPT-6.3 Astra, Gemini 4 Neon in Google Antigravity, and Claude Opus 5.5) the same challenge in separate workspaces, evaluated their detectors with the official scorer, and merged the parts that held up:

- **Per-line features, physics-based detectors and the five-class classifier** from the Gemini 4 Neon detector.
- **A neural change-point detector** (ensemble of 12 small networks), the idea from Codex GPT-6.3 Astra.
- **480 additional simulated scans** for training, cross-validation and packaging from Claude Opus 5.5. The onset network was retrained on 150 real training scans and 600 simulated scans; the validation split was not used for training.

Caveat: the channel scales inherited from the Gemini 4 Neon detector were tuned partly on validation, so the validation numbers may be somewhat optimistic. The model files were frozen on December 16, 2026, before the blind test set was released.

## Repository layout

```
index.html, assets/      project page (GitHub Pages)
code/tipsentinel/        detector code and model files
code/run_blind.*         blind-test scripts
code/predictions_blind.csv
docs/                    two-page summary
```

## Team

Jong-Guk Ahn and Yuya Kaneko (Team AhnKen). The detector builds on the organizers' challenge package (data, simulator, baseline and scoring code).
