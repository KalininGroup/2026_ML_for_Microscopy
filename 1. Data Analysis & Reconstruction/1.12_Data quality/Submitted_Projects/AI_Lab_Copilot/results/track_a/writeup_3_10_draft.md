# Draft: noticing tip damage during the scan (challenge 3.10)

Status: second draft, 2026-12-16 evening, for Thursday 08:00, track A. Wording and layout are the users' decision. For the 2-page report; the figure also for
the results slide of the video.

## Short form

**Noticing tip damage during the scan (Auburn, 3.10).** A damaged tip draws a wrong image. Our alarm reads the scan line by
line: it compares the image's sharpness with earlier lines, and a model trained on simulated scans turns this into
one alarm score. On the 50 official validation scans, with the alarm level set the organisers' way (no false alarm), it finds 30
of 40 tip changes; their baseline finds 2. The median delay is 51 scan lines instead of 358. With our own single level,
set on simulated undamaged scans for 5 false alarms in 100, it misses 5 changes and comes too early in 4, with 2 false alarms on 10
undamaged scans. After the alarm, a neural network estimates the new tip, and we remove its effect from the image:
radius error 7.8 nm (baseline 12.1), image error 2.7 nm (3.6).

**Run it on the blind scans.** One command, `python -m copilot.detect.blind`, writes the organisers' `predictions.csv` in under a minute for
50 scans, on an ordinary processor. Their own `blind_submit.py` gives the same file at its default level of 0.5, because our score is scaled
so that 0.5 is our own single level. Guide: `copilot/detect/README.md`.

*Limits:*
- *All results are from simulated scans; nothing was tested on a real instrument.*
- *On mostly empty samples about half of the damage stays unseen.*
- *Ten undamaged scans cannot prove 5 in 100. On 3000 new simulated ones the rate was 4.7; both false alarms here are bacteria scenes
  made with an outside program.*
- *The final model first failed one of our 14 conditions; a larger check, fixed beforehand, cleared it.*
- *The network beats a constant radius clearly on 102 new scans, not yet on the 20 official ones.*
- *The kind of damage is less reliable than the alarm: macro-F1 0.70 over the five classes (baseline 0.10).*
- *The blind run was tested on an imitation made from the 50 validation scans, on Windows only. Blind results are not known to us. They
  would correspond to our own single level (second set of numbers above), not to the first.*

**Figure, `official_figure.png`:** "Our alarm against the organisers' baseline on the 50 official validation scans. Top: level set the
organisers' way. Bottom: tip radius and repaired image after the alarm. Black lines: 95 % range."

## For the video slide (about 40 s)
Show `official_figure_slide.png` (the top row alone). To say: "We tested on the organisers' 50 validation scans. Their baseline notices 2 of 40 tip changes, ours 30,
typically after 51 lines instead of 358, and without a false alarm on the ten good scans. On nearly empty samples we still miss about
half."

## Where the numbers come from
Harness of the organisers with causality audit; per-scan results in `official_table.json`, figure and ranges by `official_figure.py`
(`--score` runs the harness again). Own single level: [track page](../../knowledge_base/plans/track-a-tip.md), "State". 3000 undamaged scans:
`d15_organisers_clean.py`. 102 scans for the radius: `d16_tip_table.py`. Sparse scans: `d12_combined.py`. All scans behind these numbers
were kept out of the fitting of the alarm; the official level is set on the validation scans themselves, as the organisers do.
Blind command: compared byte for byte with the organisers' unmodified script; val scores unchanged (`python -m copilot.detect.submission`).

## Track A files for the public repo (proposal; nothing is published until the users say so)
**Program:**
- `copilot/__init__.py`, `copilot/contracts.py` (shared with the other tracks)
- `copilot/detect/`: `__init__.py`, `README.md`, `environment-cpu.yml`, `blind.py`, `submission.py`, `tip_event.py`, `segment_tip.py`, `estimator.py`,
  `midline.py`, `train.py`, `model_v3.npz` (the alarm), `model_v1.npz` (the tracker's detector for a second change)
- `copilot/features/`: `__init__.py`, `lines.py`, `build.py`; `copilot/tip/`: `__init__.py`, `villarrubia.py`; `copilot/tracker/`: `__init__.py`, `tracker.py`
- `copilot/official/`: `__init__.py`, `scoring.py`, `datasets.py`, `sparse.py`; `scripts/auburn_fast.py` (used by the last two)
- from track T, for radius and surface: the files in its own list (`results/track_t/report_text_track_t.md`)

**Evidence:** `results/track_a/official_table.json`, `official_figure.py`, `official_figure.png`, `official_figure_slide.png`.

**Leave out:** `copilot/detect/model_v2.npz` (earlier model, used only by older tests) and all other scripts in `results/track_a/`.

**To decide:** the script that fitted the final model (`d12_combined.py`) is not in the list. It builds on `d7_sparse.py`, `d2_mixed.py` and `n1_refit_ci.py`, and
`d2_mixed.py` names the knowledge base, so the leak scan would stop it. Without it the model file can be used and checked, but not fitted again
from the public repo. `train.py` fits only the first model. Recommendation: say so in the README rather than rework the chain on Thursday.

**To change before publishing** (small, not done yet):
- `copilot/official/scoring.py` line 34 names a knowledge-base page: the leak scan would stop on it.
- `estimator.py`, `tracker.py` and `official_figure.py` show `F:/Anaconda/...` in their usage lines; "track A/B/T" in a few comments.
