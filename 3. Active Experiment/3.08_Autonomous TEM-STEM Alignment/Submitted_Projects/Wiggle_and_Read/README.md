# Wiggle and read: closed-loop corrector tuning from the Ronchigram

**Microscopy Hackathon 3, challenge 3.8** (TEM-view kit challenge 02, *automatic alignment*).
Solo student entry by Sakibul Islam Sazzad, University of Central Florida, Department of Electrical and Computer Engineering.

- 2-page summary: https://docs.google.com/document/d/17bWN1qUJuxVRfyXeS0S8Q_iwuIzIZOr3JkhB8-HbQtk/edit?usp=sharing
- Video (about 1 minute): https://drive.google.com/file/d/1YHMzVzfxjs61VrSlfMWp5ZYP0o27E5CJ/view?usp=sharing (also in `video/`)

The microscope starts misaligned and its knob readings do not show the true optics. `submission.py` defines
`align(tem, task)` for both tasks and uses only the restricted microscope (`set`, `aberrations`, `acquire`,
`analyze`, `state`).

## Results (the challenge's own `evaluate.py`, true optics)

| Task | This work, seeds 1–30 | Public baseline |
|---|---|---|
| `corrector-ronch` | **98.4** (97.0 on seeds 1–10, 99.2 on 11–30; 29 of 30 succeed) | 0 |
| `tem-focus-stig` | **99.1** (99.0 / 99.1; 30 of 30 succeed; 12 acquisitions on average) | 93.6 |
| **Leaderboard (mean of the two)** | **98.8** | 46.8 |

![Scores per seed](figures/fig1_scores.png)

## How the corrector is tuned: wiggle a known knob and read the Ronchigram

In the geometric (shadow-image) picture, the Ronchigram at angle θ shows the specimen point x = ∇W(θ), where W
is the aberration function. If a knob is changed by a known small amount δ (defocus, or stigmator A1), W changes
by δ·P(θ), and every patch of the Ronchigram moves by u(θ) = H(θ)⁻¹ · δ ∇P(θ), where H is the Hessian of W.
So

**H(θ) · u(θ) = δ · ∇P(θ)**

and H(θ) is a known polynomial in θ whose coefficients are the ten aberration components C1, A1 (2), B2 (2),
A2 (2), C3 and A3 (2). Each patch therefore gives two linear equations, and one weighted least-squares fit over
127 patches measures every aberration at once. No model of the specimen is needed: the amorphous film
only has to have texture, as a real one does.

Per cycle: 4 Ronchigrams (defocus ±δ and stigmator ±δ), patch registration by phase correlation with an
iterated window, a robust fit, and a damped correction (80 % of the estimate for the first 4 cycles, then
30 %). The wiggle δ adapts so that patches move by about 3 pixels. After 34 cycles (136 of the 150
acquisitions), the knobs are set to the mean of the last 14 cycles, which averages out the measurement noise.

The very first measurement on seed 1 already reads the hidden misalignment closely: C1 9.5 nm (true 2.1),
A1 113 nm (114), B2 1604 nm (1591), A2 1191 nm (1142), C3 60.5 µm (59.0), A3 6.5 µm (6.8).

![One episode](figures/fig2_episode.png)

## TEM focus and stigmation

The same steps as the public baseline: TEM-view's CTF fit, with the defocus sign checked by a known 20 nm step,
stigmation at −80 nm, and then the move to Scherzer focus. Two changes take it from 93.6 to 99.1:
the defocus is read 4 times and the median is used, and a **0.5 nm bias of TEM-view's CTF fit** is removed.
I found this bias first in challenge 1.9 (analysis against known truth), where the fit read about 1 nm too far
underfocus; here its size was set on dev seeds 1–10 and checked on seeds 11–30 (99.1).

## Files

| File | What it is |
|---|---|
| `submission.py` | The entry: `align(tem, task)` |
| `check_wiggle_sign.py` | Development check on a known pure-defocus state: measured patch shifts against the predicted u = θδ/C1, which fixed the sign convention |
| `s02_figures.py` | The two figures (re-runs seed 1 for the episode figure) |
| `results/` | `evaluate.py` outputs for seeds 1–30, and the baseline's |
| `notebook.ipynb` | Scores 3 seeds of each task with the challenge's evaluator and shows the figures |

```bash
git clone https://github.com/Advanced-EM/TEM-view-hackathon-2026
pip install numpy scipy scikit-image matplotlib
python TEM-view-hackathon-2026/challenges/02-auto-alignment/evaluate.py submission.py --seeds 1-30
```

## Limits

- Real Ronchigrams have noise, a finite source size and specimen drift; the twin's are noise-free. Registration
  with larger patches or more averaging would be needed on a real instrument.
- Near perfect alignment the centre of the Ronchigram has no texture, so the outer patches carry the
  measurement and the per-cycle noise floor is tens of nm in B2 and A2; the final averaging is what brings the
  residuals down to a few nm.
- One seed of 30 (seed 10) ends at 72, with C1 and A1 residuals near 1 nm.

All work was done during the official hackathon window (December 15–17, 2026).
