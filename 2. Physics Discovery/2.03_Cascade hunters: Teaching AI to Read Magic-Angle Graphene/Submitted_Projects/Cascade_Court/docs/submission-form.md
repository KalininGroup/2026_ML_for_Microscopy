# Submission form answers (challenge 2.3, Cascade Hunters)

Paste these into the form at https://forms.gle/fUJh65WQHAHHuTGy5 and, for the hackathon, into the general submission form.

**Team:** <your team name>

**Challenge:** 2.3 Cascade Hunters: Teaching AI to Read Magic-Angle Graphene (Ustyuzhanin, Wehling, Lichtenstein, Crippa)

**Project title:** Cascade Court: calibrated verdicts on magic-angle graphene

**Test CSV (public link):** https://github.com/tammy357/microscopychallenge-2.3/blob/<commit>/submission/test_predictions.csv (240 rows: id, theta, eps, w0w1 and their sigmas)

**Public repository (required):** https://github.com/tammy357/microscopychallenge-2.3/tree/<commit>

**Results page:** https://tammy357.github.io/microscopychallenge-2.3/

**Short description of the method:**
An exact likelihood inversion of the organisers' microscope model, not a learned regressor. Every grid cascade is rendered as the
forward model would show it (four resolution levels, bias shifts in 0.3 mV steps) and correlated with every measured spectrum in one
matrix product; the evidence of a spectrum is −log(1 − ρ²), the likelihood with free scale, offset and noise. For each cascade an exact,
bounded search in C finds the gate calibration (offset, lever arm, non-linearity) and bias shift (offset, tip gating) that explain the
map best. A posterior over the 86 cascades uses one temperature calibrated on 120 fresh maps from the official generator (our seeds),
and the answer is the Bayes decision for the challenge's near-hit rule; each sigma is the posterior root-mean-square distance
of that parameter from the answer. Dev: 1.000
weighted near-hit score (exact hits 1.00 / 1.00 / 1.00 for easy / medium / hard); fresh synthetic maps: 1.000; truth inside 2σ:
1.00 on dev. Nothing is trained on the answers; everything runs on a laptop CPU.

**Real experiments (Task 3), best-matching parameters and how sure:**

| Panel | θ (blind) | ε | w0/w1 | θ published | mean column ρ, data vs replicates | e/h halves agree | CT-QMC vs best IPT (log-evidence: unstrained / strained) |
|---|---|---|---|---|---|---|---|
| Wong 2020, Fig. 1c | 1.04° ± 0.030 | 6.0 ± 1.7 | 0.7 | 1.06° | 0.36 vs 0.99 | **no** | +4.5 / +9.0 |
| Oh 2021, Fig. 1c | 1.02° ± 0.031 | 8.0 ± 1.6 | 0.7 | 1.13° | 0.36 vs 0.98 | **no** | -9.8 / -6.3 |
| Wong 2020, Fig. 1c high-res (hole side) | 1.00° ± 0.036 | 6.0 ± 1.8 | 0.7 | 1.06° | 0.44 vs 0.98 | – (one side only) | -0.5 / +16.7 |
| Choi 2021, Fig. 4a (AB site) | 1.10° ± 0.035 | 8.0 ± 1.6 | 0.9 | 1.06° | 0.33 vs 0.97 | **no** | +2.0 / +0.8 |

Uncertainty on real maps comes from a block bootstrap over fillings, because the likelihood is misspecified there.
- **The theory-plus-microscope model fails on every real map, and the failure is significant.** Mean column correlation with the best grid cascade stays far below what the same model reaches on its own replicates (40 replicates per panel, through the organisers' forward model with the noise they calibrated on Wong et al. 2020).
- **Electron and hole sides want different parameters on 3 of the 3 panels that cover both** when fitted on their own; the IPT grid is particle-hole symmetric, so a correct theory would not need two answers (on fresh synthetic maps the two halves agree in 100 % of 30 cases).
- **CT-QMC with 0.15 % heterostrain explains 2 of 4 whole maps better than every one of the 86 IPT grid points and better than unstrained CT-QMC**, within the same instrument search; the preference survives resampling of the fillings (≥ 95 % of bootstrap draws) on 0 of them, so it is a lead, not yet a measurement. It points to the two gaps Crippa et al. name: the IPT solver and the missing strain. The CT-QMC references are single parameter points of the THF model, so they can compete only on samples close to their parameters.
- **The pinned windows are the feature that separates the theories:** the main peak sits within 4 meV of E_F over 0–22 % of fillings in the data, against 46–61 % for the best IPT cascade, 61–68 % for unstrained CT-QMC and 28–38 % for strained CT-QMC; the order is the same with a 10 meV high-pass on data and theory alike (`results/features_highpass.json`). IPT pins less than unstrained CT-QMC on every panel, as the organisers warn, but the data pin less than both, so ε read off an IPT fit is biased; strain moves the theory towards the data.

**Beyond the leaderboard (on the results page and in the README):**
- *Self-driving STS (agent-driven instrument):* on the organisers' forward model as a virtual instrument, the Court picks each next gate
  voltage where the plausible cascades disagree and stops at a 0.95 probability of a near hit. On 24 fresh pseudo-experiments with an
  unknown gate calibration it stopped after a median of 1 spectrum (mean 1.5; a full map has about 75), and 100 % of
  its verdicts were near hits. An operator's console shows each next gate and why, and a stopping knob lets the human set the
  reward (how sure before stopping) while the agent picks the action.
- *What to measure next:* on every real sample the plausible cascades disagree most at filling +3 to +3.9, where the data stop; energy
  resolution is not the bottleneck (94 % of the strain contrast survives 4.2 K and 1 mV rms lock-in modulation). The prescription
  is given in lock-in settings.
- *One twist, three views:* each blind twist angle becomes the moiré period (STM) and diffraction-spot splitting (TEM/4D-STEM) it implies;
  Wong 2020: 13.6 ± 0.4 nm from spectra against 13.3 nm published.
- *Ask the Court:* Claude answers visitors from the computed results through a Vercel function that keeps the API key off the page.

**Sponsor technology used:** Constructor Labs' Cascade Hunters kit (forward model, virtual instrument, replicates, scorer); Anthropic's
Claude (the coding and analysis agent, and the page's question answering); Vercel (key-safe function); GitHub Pages (the page).

**Video:** <link to the 2-minute video>

**Write-up:** https://github.com/tammy357/microscopychallenge-2.3/blob/<commit>/docs/summary.pdf
