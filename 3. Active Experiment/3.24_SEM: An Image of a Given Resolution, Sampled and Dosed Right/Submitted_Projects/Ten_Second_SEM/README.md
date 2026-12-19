# GeminiSEM: an image of a given resolution, sampled and dosed right (MIC Hackathon 3, challenge 3.24, S1)

A tool that takes one image of the gold-on-carbon specimen with three properties:
- the probe d50 (defocus and astigmatism included) is at or below the target;
- the pixel lies between target / 3 and target / 2;
- the gold / carbon CNR is at least 5.

It does this in 6–10 s of instrument time, against 110–170 s for the template.

Team: Sakibul Islam Sazzad (solo student team), University of Central Florida, Electrical and Computer Engineering.

## Results (option A, SEM twin, stage errors and drift on, fresh twin per seed, practice seeds 3, 7, 12)

| Task | Template score | This solution | Instrument time | Probe d50 (target) | CNR |
|---|---|---|---|---|---|
| S1-a 15 kV, 2 nm | 0.234 (1 of 3 failed) | **0.882** (3 of 3 pass) | 7.0–9.6 s | 1.31–1.45 nm (2) | 7.9–9.1 |
| S1-b 5 kV, 4 nm | 0.352 | **0.890** (3 of 3) | 6.4–8.6 s | 1.27–2.80 nm (4) | 9.7–12.8 |
| S1-c 15 kV, 10 nm | 0.173 (1 of 3 failed) | **0.869** (3 of 3) | 8.5–10.4 s | 1.32–2.26 nm (10) | 11.4–12.1 |

Scores are from `sem_resolution_dose/evaluate.py` exactly as the organisers run it (`results/`, and the
template's in `results/baseline/`). The mean over the three tasks is 0.880, against 0.253 for the template.

![scores](figures/fig1_scores.png)

## Method

The score is 1 / (1 + t / 60 s), so once an image passes, time is all that counts. The template spends about
110 s, mostly on slow frames (50 pA, 1–5 s per frame) and a 20 s scored frame. Three choices remove that time:

1. **Pick the probe in advance from the instrument model (allowed: `TwinColumn`).** A survey over apertures and
   condenser settings looked for a probe well inside the target, with a wide focus window and a large current:
   - 15 kV, 2 nm: the 10 µm aperture at 1.9 nA gives d50 1.3 nm and a focus window of about 1 µm.
   - 5 kV: the 20 µm aperture at 3.8 nA.
   - 15 kV, 10 nm: the 20 µm aperture at 7.7 nA.

   A large current makes every frame informative at the shortest dwell. The model also shows that the
   astigmatism at start (several 100 nm of line focus) must be corrected at every setting: no probe passes
   without stigmation.
2. **Fast frames only for the search:** 512 × 384 pixels at 62 ns dwell, about 0.08 s each. Every search step is
   one entry in a list of passes, each a knob, a window and a pixel size:
   - coarse focus (±12 µm), then fine focus (±1.6 µm);
   - stigmator X and Y (±4 %), then focus;
   - stigmator X and Y (±1 %), then focus;
   - stigmator X and Y (±0.4 %), then focus (±0.3 µm).

   The score of each frame is specimen power at low and middle spatial frequencies over the shot-noise floor. A
   parabola through the three best points sets the knob. If the best point lies on the edge of the window, the
   window moves there and the pass runs again (up to 3 times). Seed 7 starts with about 6 % of stigmator Y error,
   so this step matters.
3. **Just enough dose for the scored frame.** The CNR grows as √(current × dwell). Calibrated once (CNR 1.68 at
   1.9 nA and 62 ns), the tool picks the shortest scan rate whose expected CNR reaches 7–9. The pixel is target / 2.5.

## Run

```sh
git clone https://github.com/christophys/MLM3_Challenges && git clone https://github.com/ben-mengz/EDMORE
pip install -r MLM3_Challenges/requirements.txt
export EDMORE=$PWD/EDMORE OMP_NUM_THREADS=1
cd MLM3_Challenges
python sem_resolution_dose/evaluate.py --solution ../mic3-sem-dose/solution.py --task S1-a --seeds 3 7 12 --stage-errors --fresh-twin
```

`solution.py` uses only SmartSEM calls on `session.twin`: no truth, no `TwinProbe`, no auto functions. The probe
choices are constants from the `TwinColumn` survey. Hardware: 2 CPU cores, 8 GB of memory, no GPU; about 6–10 s
of wall time per seed. No trained weights.

## Limits

- Three practice seeds per task. Probe choices and the dose calibration were tuned on these seeds, but the
  focus/stigmation search uses no seed-specific information.
- The CNR margin is set to be safe (measured 7.9–12.8 against 5). A tighter margin would save about 0.5 s more.
- S2 and S3 were not attempted.

All work was done during the official hackathon window (December 15–17, 2026).
