# Cascade Court: calibrated verdicts on magic-angle graphene

Our entry to **challenge 2.3, Cascade Hunters**, of the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/).
It answers five questions for every scanning tunnelling spectroscopy (STS) map of magic-angle twisted bilayer graphene (MATBG):
which theory cascade made it, how sure we can be, where the theory fails, what to measure next, and how few spectra a self-driving
microscope needs to reach the same verdict.

**Interactive results page:** `docs/index.html` (the same file as `site/index.html`). Press **▶ Play the case** at the top, or open the page with `?tour=1`, for a captioned two-minute guided tour that drives every demo. Open it in any browser, or publish it with
GitHub Pages: Settings > Pages > Deploy from a branch, branch `main`, folder `/docs`. **Write-up:** `docs/summary.pdf`.

## Results at a glance

| | |
|---|---|
| Scored task, 60 dev maps (official scorer) | weighted near-hit score **1.000** (easy / medium / hard near hits 1.00 / 1.00 / 1.00; exact hits 1.00 / 1.00 / 1.00) |
| Same pipeline, 120 fresh maps from the official generator (our seeds) | weighted near-hit score **1.000** (exact hits 1.00 / 1.00 / 1.00) |
| Calibration | truth inside our stated 2σ in θ and ε: 1.00 on dev, 1.00 on fresh maps; one temperature, T = 19.9, set on 120 other fresh maps (they showed no error, so we take the most cautious value the rule of three allows) |
| Test submission | `submission/test_predictions.csv`, 240 rows with σ for θ, ε and w0/w1; the posterior expects a near-hit rate of 0.996 |
| Baseline (organisers) | 0.833 on dev, 0.842 on test |

**Real samples (Task 3), fitted blind:**

| Panel | θ (blind) | ε | w0/w1 | θ published | mean column ρ, data vs replicates | e/h halves agree | CT-QMC vs best IPT (log-evidence: unstrained / strained) |
|---|---|---|---|---|---|---|---|
| Wong 2020, Fig. 1c | 1.04° ± 0.030 | 6.0 ± 1.7 | 0.7 | 1.06° | 0.36 vs 0.99 | **no** | +4.5 / +9.0 |
| Oh 2021, Fig. 1c | 1.02° ± 0.031 | 8.0 ± 1.6 | 0.7 | 1.13° | 0.36 vs 0.98 | **no** | -9.8 / -6.3 |
| Wong 2020, Fig. 1c high-res (hole side) | 1.00° ± 0.036 | 6.0 ± 1.8 | 0.7 | 1.06° | 0.44 vs 0.98 | – (one side only) | -0.5 / +16.7 |
| Choi 2021, Fig. 4a (AB site) | 1.10° ± 0.035 | 8.0 ± 1.6 | 0.9 | 1.06° | 0.33 vs 0.97 | **no** | +2.0 / +0.8 |

θ, ε and w0/w1 are the best grid cascade; ± is its spread over 2000 bootstrap draws of the fillings. The published twist angle was read
only after the fit. Oh 2021's 1.13° lies outside the grid (1.00–1.10°). Where the theory grid can reach the published angle, it lies within our stated 2σ on 3 of 3 panels (0.7σ, 1.7σ, 1.1σ away).

- **The theory-plus-microscope model fails on every real map, and the failure is significant.** Mean column correlation with the best grid cascade stays far below what the same model reaches on its own replicates (40 replicates per panel, through the organisers' forward model with the noise they calibrated on Wong et al. 2020).
- **Electron and hole sides want different parameters on 3 of the 3 panels that cover both** when fitted on their own; the IPT grid is particle-hole symmetric, so a correct theory would not need two answers (on fresh synthetic maps the two halves agree in 100 % of 30 cases).
- **CT-QMC with 0.15 % heterostrain explains 2 of 4 whole maps better than every one of the 86 IPT grid points and better than unstrained CT-QMC**, within the same instrument search; the preference survives resampling of the fillings (≥ 95 % of bootstrap draws) on 0 of them, so it is a lead, not yet a measurement. It points to the two gaps Crippa et al. name: the IPT solver and the missing strain. The CT-QMC references are single parameter points of the THF model, so they can compete only on samples close to their parameters.
- **The pinned windows are the feature that separates the theories:** the main peak sits within 4 meV of E_F over 0–22 % of fillings in the data, against 46–61 % for the best IPT cascade, 61–68 % for unstrained CT-QMC and 28–38 % for strained CT-QMC; the order is the same with a 10 meV high-pass on data and theory alike (`results/features_highpass.json`). IPT pins less than unstrained CT-QMC on every panel, as the organisers warn, but the data pin less than both, so ε read off an IPT fit is biased; strain moves the theory towards the data.

## Beyond the leaderboard

**Self-driving STS (agent-driven instrument).** The organisers' forward model becomes a virtual instrument: one measurement is one
dI/dV spectrum at one gate voltage. After every spectrum the Court refits all 86 cascades and measures next where the plausible ones
disagree most (posterior-weighted spread of their predicted spectra, the small-noise expected information), and stops once its own
probability of a near hit reaches 0.95. Its gate calibration is not given (only the nominal lever arm, within the challenge's error
ranges). On 24 fresh pseudo-experiments (8 easy, 8 medium, 8 hard; seed 303) it stopped after a median of **1 spectrum**
(mean 1.5; a full gate map has about 75, so about **52× fewer**), and **100 %** of those verdicts are near
hits. A single spectrum at the window centre gives a near hit on 100 % of maps, one at the band edge (where a standard sweep
starts) on 92 %. The exact cascade stays on top in every map from 6 / 8 / 4 spectra (the Court / a fixed even spread /
a sweep): once a few spectra are in, where to measure matters less than knowing when to stop. On the page, an operator's console shows each next gate with its reason and the leading hypotheses, and a stopping knob replays all sessions under any threshold from 0.5 to 0.99, with a 95 % lower bound on accuracy (24 of 24 right still only proves at least 88 %). Probabilities on partial maps use their own
temperature (0.34 and 0.42), cross-fitted on half of the sessions and applied to the other half. This is on the simulator, where the theory is
exactly right; on real samples it is not (above), so a real session needs those tests as well. **Replayed on a real map** (Wong 2020, Fig. 1c, 71 measured spectra; model-free stop: the same answer 3 times in a row, since the theory is misspecified there): an even spread of gates settles after 5 spectra at θ 1.02°, within a near hit of the full-map verdict, a standard sweep from the band edge settles after 3 spectra at θ 1.08°, outside a near hit of the full-map verdict; the answer keeps moving inside the bootstrap's spread afterwards, so on real samples a fast verdict is a starting point (`scripts/real_replay.py`, `results/real_replay.json`). Code: `court/autonomy.py`,
`scripts/self_driving.py`, `scripts/sd_summary.py`.

**What to measure next, in instrument settings.** For each real sample, the plausible cascades (bootstrap probability) and the two
CT-QMC references are compared filling by filling in the theory's frame. They disagree most where the samples have least data: Wong 2020 ν +3.0 to +3.9; Oh 2021 ν +3.0 to +3.9; Wong 2020 ν +2.8 to +3.7; Choi 2021 ν +3.0 to +3.9.
Energy resolution is not the bottleneck: with the organisers' own thermal and lock-in kernels, strained and unstrained CT-QMC keep
94 % of their separation at 4.2 K and 1 mV rms modulation, and 64 % even at 12 K and 4 mV rms; every panel's two
leading IPT cascades keep at least 75 %. The prescription is written in lock-in units (peak = √2 × rms; sinusoidal modulation
widens a sharp feature to √3 V<sub>peak</sub> ≈ 2.45 V<sub>rms</sub> FWHM; temperature adds about 3.5 k<sub>B</sub>T). Code: `scripts/prescribe.py`.

**One twist, three views (electron-microscopy cross-check).** The page's θ slider shows the moiré a tunnelling microscope sees, the
split diffraction spots an electron microscope sees (the quantity 4D-STEM Bragg interferometry maps locally, with heterostrain:
Kazmierczak et al., Nat. Mater. 20, 956 (2021)), and the cascade at the nearest grid angle. Each blind θ becomes a moiré period: Wong 2020
gives 13.6 ± 0.4 nm from spectra alone, against 13.3 nm from the published angle. Code: `scripts/twist_views.py`.

**Ask the Court.** A chat on the page where Claude (Anthropic) answers visitors from the computed results (`docs/court-facts.json`,
written by `scripts/build_site.py`), through `api/ask.js`, a Vercel function that keeps the API key off the page. Without the server the
page answers its suggested questions from the same numbers. To switch it on: import the repository in Vercel (no build step;
`vercel.json` serves `docs/`), set `ANTHROPIC_API_KEY` in the project's environment variables, and open the Vercel URL; for the GitHub
Pages copy, also set `ALLOWED_ORIGIN=https://<you>.github.io` there and put the function's URL in the `ask-endpoint` meta tag of
`docs/index.html`. `node --test tests/ask.test.js` checks the function against a local stand-in for the API.

## Built with (sponsor technology)

| | What it does here |
|---|---|
| Constructor Labs: Cascade Hunters kit | forward model for every synthetic map, the self-driving virtual instrument and the replicates of every failure test; official scorer |
| Anthropic: Claude | the coding and analysis agent that built and audited the pipeline; Claude answers visitors in Ask the Court |
| Vercel | hosts `api/ask.js`, so the API key never reaches the page; can serve the page too |
| GitHub Pages | serves `docs/` at the submitted commit |
| Lock-in amplifiers (e.g. Zurich Instruments MFLI) | the measurement prescription is stated in lock-in settings (modulation in mV rms) |
| Electron microscopy (4D-STEM) | one twist, three views converts each spectroscopic θ into what TEM and 4D-STEM measure |
| Valency MCP | re-checked every outside source; results in docs/valency-source-check.md |

## Method

1. **Bank every theory.** All 86 IPT grid cascades (plus two CT-QMC references of L. Crippa, with and without 0.15 % heterostrain) are
   rendered as the organisers' forward model would show them, at four resolution levels (thermal, lock-in and Gaussian broadening,
   c weight at the tip, filling inhomogeneity: the challenge's own `warm-broad` family at levels 0, ½, 1 and 2), and shifted in bias in
   0.3 mV steps. Every template is centred and normalised.
2. **Correlate every column.** One matrix product gives the Pearson correlation ρ of every measured spectrum with every template. The
   evidence of a column is −log(1 − ρ²): the profile log-likelihood of a Gaussian model with free column scale, offset and noise,
   so column jitter, tip glitches and set-point normalisation drop out exactly.
3. **Search the instrument.** For each cascade, an exact search in C over the organisers' axis distortions: 34 481 gate maps (offset,
   lever arm, non-linearity) and 435 bias-shift models (offset + tip gating), visited in decreasing order of an upper bound and stopped
   when the bound falls below the best score, so the maximum is exact. For pseudo-experiments the published gate range itself is used:
   the forward model drops every gate outside the theory's filling range, so only gate maps that keep exactly the published columns
   are allowed.
4. **Give a calibrated verdict.** p(cascade | map) ∝ exp(L / T) with one temperature T fitted by maximum likelihood on fresh maps from
   the official generator (never on dev or test). The answer is the Bayes decision for the challenge's own rule: the point that
   maximises the posterior probability of a near hit (|Δθ| ≤ 0.02°, |Δε| ≤ 1, same w0/w1), plus 0.1 × the probability of an exact hit as
   a tie-breaker; each σ is the posterior root-mean-square distance of that parameter from the answer.

**Where theory fails (Tasks 1 and 3).** For each real map we (a) replicate the fitted model 40 times through the organisers' own
microscope model with the noise they calibrated on Wong et al. 2020, giving the range of column misfit a correct theory would show;
(b) fit the electron side (ν > 0) and the hole side (ν < 0) on their own, since the IPT grid is particle-hole symmetric; (c) fit the
CT-QMC references with the same instrument search, to separate solver error (IPT vs CT-QMC) from missing physics (strain); and
(d) average what is left over against energy in the theory's frame, to look for the filling-independent ±10 meV peak that Crippa et al.
attribute to heterostrain; and (e) compare the cascade features themselves (pinned windows, resets) between data and each theory.
Uncertainties on real maps come from 2000 block-bootstrap draws of the fillings (blocks of five columns), not from the likelihood. Real maps carry a smooth background the theory lacks (tip density of states, remote bands), so for them
data and templates are high-pass filtered alike (10 meV) in a ±50 mV window, and the nuisance ranges are wider
(bias offset ±6 meV, tip gating ±4 meV per unit filling, gate offset ±0.32 in filling, lever arm ±12 %).

## What is new here

- **An exact likelihood inversion of the organisers' microscope model**, not a learned regressor: nothing is trained on the answers,
  and every fitted map comes with its gate calibration, bias offset and tip gating.
- **Probabilities that mean what they say:** calibrated on independent synthetic draws and checked with a reliability diagram and 2σ
  coverage.
- **A decision rule matched to the challenge's loss** (near-hit-optimal), rather than a plain best match.
- **Misfit tested, not eyeballed:** posterior-predictive replicates through the organisers' forward model turn "the fit looks
  worse" into a per-filling and per-energy significance map.

## Reproduce

```bash
# 1. install (Python 3.10+, a C compiler; no GPU)
git clone <this repository> && cd cascade-court
pip install -r requirements.txt
export CASCADE_HUNTERS_DATA=/path/to/cascade-hunters      # or leave unset: the starter kit downloads it (~300 MB)

# 2. fit every map: evidence of all 86 grid cascades per map (about 7 s per map on one core)
python scripts/fit_set.py --split dev   --out runs/dev.json
python scripts/fit_set.py --split test  --out runs/test.json
python scripts/fit_set.py --split synth --n 40 --seed 101 --out runs/synth_cal.json   # calibration, our seed
python scripts/fit_set.py --split synth --n 40 --seed 202 --out runs/synth_val.json   # validation, our seed

# 3. calibrate, decide, write the CSVs and scores
python scripts/make_submission.py --cal runs/synth_cal.json --val runs/synth_val.json \
       --dev runs/dev.json --test runs/test.json --out submission
python -m cascade_hunters.score submission/dev_predictions.csv          # official scorer on dev

# 4. real samples, tests of where theory fails, and the web page
python scripts/real_analysis.py --temperature $(python -c "import json;print(json.load(open('submission/metrics.json'))['temperature'])") --out results/real.json
python scripts/build_site.py                                            # -> site/index.html

# 5. beyond the leaderboard: self-driving STS, what to measure next, one twist in three views (about 15 min)
python scripts/self_driving.py --calibrate --known-window --n 6 --seed 404 --budget 20 --out runs/partial_cal.json
python scripts/self_driving.py --n 8 --seed 303 --budget 10 --init 1 --shard 0/2 --out runs/sd_a.json
python scripts/self_driving.py --n 8 --seed 303 --budget 10 --init 1 --shard 1/2 --out runs/sd_b.json
python scripts/sd_summary.py runs/sd_a.json runs/sd_b.json --out results/self_driving.json
python scripts/prescribe.py --out results/prescription.json
python scripts/twist_views.py --out results/twist_views.json
python scripts/real_replay.py --panel wong2020/fig1c_low_res --budget 16 --out results/real_replay.json
python scripts/build_site.py                                            # -> site/index.html, docs/index.html, docs/court-facts.json
node --test tests/ask.test.js                                           # Ask the Court function, against a local stand-in API
```

Everything runs on a laptop CPU (no GPU). The fits of the 60 dev and 240 test maps take about 7 s per map on one core; the
self-driving sessions about 25 s per map for all three policies.

## Files

| Path | What |
|---|---|
| `court/library.py` | template bank (the organisers' broadening, filling smear and c weight; bias shifts) |
| `court/match.py`, `court/kernel.c` | per-column evidence and the exact bounded search over gate maps and tip shifts |
| `court/posterior.py` | temperature calibration, posterior, near-hit-optimal decision, σ's |
| `court/synth.py` | fresh pseudo-experiments drawn exactly like the organisers' set, with our own seeds |
| `court/real.py`, `court/qmc.py` | real panels in the pseudo-experiment frame, posterior-predictive replicates, CT-QMC loaders |
| `scripts/` | the commands above |
| `submission/test_predictions.csv` | the scored submission (240 rows) |
| `submission/dev_predictions.csv`, `submission/metrics.json` | dev predictions and every number quoted here |
| `results/real.json` | real-sample fits and tests |
| `court/autonomy.py`, `scripts/self_driving.py`, `scripts/sd_summary.py` | self-driving STS sessions on the virtual instrument |
| `scripts/prescribe.py`, `results/prescription.json` | what to measure next and the energy-resolution budget per real sample |
| `scripts/twist_views.py`, `results/twist_views.json` | data for "One twist, three views" |
| `api/ask.js`, `vercel.json`, `tests/ask.test.js`, `docs/court-facts.json` | Ask the Court: the Vercel function, its config, its test, its facts |
| `results/self_driving.json` | every self-driving session, step by step |
| `docs/sources.md` | every outside source and the claim it supports, ready to re-check |
| `site/index.html` | the interactive results page (self-contained) |

## Limitations

- The grid is discrete (86 points), so the posterior is over grid cascades; θ, ε and w0/w1 summaries are its moments.
- The temperature is calibrated on the organisers' forward model, where every calibration map was right; we therefore take the most
  cautious temperature the rule of three allows. On real maps the model is misspecified (that is the finding), so there the posterior
  is replaced by a block bootstrap over fillings, which does not trust the likelihood.
- The real-map bootstrap keeps each cascade's instrument nuisances at their full-map optimum instead of refitting them per draw.
- The CT-QMC references are single parameter points; a strained grid would be needed to fit strain quantitatively.
- Real-sample nuisance ranges are wider than the pseudo-experiments' and searched on a coarser grid.
- Self-driving sessions run on the organisers' simulator, where the theory holds exactly; the agent's working temperature (used only to
  choose the next gate) comes from sessions that were given the accessible gate window (`runs/partial_cal.json`), while every probability
  reported is cross-fitted on the sessions themselves. A fixed even spread of gates does almost as well as the adaptive choice here.
- The measurement prescription compares theories in their own frame; it says where they differ, not that the data will follow either.

## Credits and licences

Code: MIT. Data: the Cascade Hunters dataset (organisers: Andrey Ustyuzhanin, Tim Wehling, Alexander Lichtenstein, Lorenzo Crippa);
experiments Wong et al., Nature 582, 198 (2020); Oh et al., Nature 600, 240 (2021); Choi et al., Nat. Phys. 17, 1375 (2021), all CC BY 4.0;
CT-QMC references by L. Crippa. Theory: G. Rai, L. Crippa et al., Phys. Rev. X 14, 031045 (2024); D. Călugăru et al., arXiv:2303.03429;
L. Crippa et al., arXiv:2509.19436 (Phys. Rev. B, 2026). Forward model and starter kit: github.com/omniscale-ai/cascade-hunters (MIT).
