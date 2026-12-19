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
| Scored task, 60 dev maps (official scorer) | weighted near-hit score **{dev_overall}** (easy / medium / hard near hits {dev_near}; exact hits {dev_exact}) |
| Same pipeline, {n_val} fresh maps from the official generator (our seeds) | weighted near-hit score **{syn_overall}** (exact hits {syn_exact}) |
| Calibration | truth inside our stated 2σ in θ and ε: {cov_dev} on dev, {cov_syn} on fresh maps; one temperature, T = {T}, set on {n_cal} other fresh maps (they showed no error, so we take the most cautious value the rule of three allows) |
| Test submission | `submission/test_predictions.csv`, 240 rows with σ for θ, ε and w0/w1; the posterior expects a near-hit rate of {exp_near} |
| Baseline (organisers) | 0.833 on dev, 0.842 on test |

**Real samples (Task 3), fitted blind:**

{real_table}

θ, ε and w0/w1 are the best grid cascade; ± is its spread over 2000 bootstrap draws of the fillings. The published twist angle was read
only after the fit. Oh 2021's 1.13° lies outside the grid (1.00–1.10°). {pub_cover}

{real_findings}

## Beyond the leaderboard

**Self-driving STS (agent-driven instrument).** The organisers' forward model becomes a virtual instrument: one measurement is one
dI/dV spectrum at one gate voltage. After every spectrum the Court refits all 86 cascades and measures next where the plausible ones
disagree most (posterior-weighted spread of their predicted spectra, the small-noise expected information), and stops once its own
probability of a near hit reaches 0.95. Its gate calibration is not given (only the nominal lever arm, within the challenge's error
ranges). On {sd_maps} fresh pseudo-experiments ({sd_levels}; seed {sd_seed}) it stopped after a median of **{sd_median} spectrum**
(mean {sd_mean}; a full gate map has about {sd_full}, so about **{sd_fold}× fewer**), and **{sd_near_stop}** of those verdicts are near
hits. A single spectrum at the window centre gives a near hit on {sd_near1_agent} of maps, one at the band edge (where a standard sweep
starts) on {sd_near1_sweep}. The exact cascade stays on top in every map from {sd_first_exact} spectra (the Court / a fixed even spread /
a sweep): once a few spectra are in, where to measure matters less than knowing when to stop. On the page, an operator's console shows each next gate with its reason and the leading hypotheses, and a stopping knob replays all sessions under any threshold from 0.5 to 0.99, with a 95 % lower bound on accuracy (24 of 24 right still only proves at least 88 %). Probabilities on partial maps use their own
temperature ({sd_T}), cross-fitted on half of the sessions and applied to the other half. This is on the simulator, where the theory is
exactly right; on real samples it is not (above), so a real session needs those tests as well.{real_replay} Code: `court/autonomy.py`,
`scripts/self_driving.py`, `scripts/sd_summary.py`.

**What to measure next, in instrument settings.** For each real sample, the plausible cascades (bootstrap probability) and the two
CT-QMC references are compared filling by filling in the theory's frame. They disagree most where the samples have least data: {rx_windows}.
Energy resolution is not the bottleneck: with the organisers' own thermal and lock-in kernels, strained and unstrained CT-QMC keep
{rx_strain_42} of their separation at 4.2 K and 1 mV rms modulation, and {rx_strain_corner} even at 12 K and 4 mV rms; every panel's two
leading IPT cascades keep at least {rx_ipt_min}. The prescription is written in lock-in units (peak = √2 × rms; sinusoidal modulation
widens a sharp feature to √3 V<sub>peak</sub> ≈ 2.45 V<sub>rms</sub> FWHM; temperature adds about 3.5 k<sub>B</sub>T). Code: `scripts/prescribe.py`.

**One twist, three views (electron-microscopy cross-check).** The page's θ slider shows the moiré a tunnelling microscope sees, the
split diffraction spots an electron microscope sees (the quantity 4D-STEM Bragg interferometry maps locally, with heterostrain:
Kazmierczak et al., Nat. Mater. 20, 956 (2021)), and the cascade at the nearest grid angle. Each blind θ becomes a moiré period: Wong 2020
gives {tw_wong} from spectra alone, against {tw_wong_pub} from the published angle. Code: `scripts/twist_views.py`.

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

**Where theory fails (Tasks 1 and 3).** For each real map we (a) replicate the fitted model {n_rep} times through the organisers' own
microscope model with the noise they calibrated on Wong et al. 2020, giving the range of column misfit a correct theory would show;
(b) fit the electron side (ν > 0) and the hole side (ν < 0) on their own, since the IPT grid is particle-hole symmetric; (c) fit the
CT-QMC references with the same instrument search, to separate solver error (IPT vs CT-QMC) from missing physics (strain); and
(d) average what is left over against energy in the theory's frame, to look for the filling-independent ±10 meV peak that Crippa et al.
attribute to heterostrain; and (e) compare the cascade features themselves (pinned windows, resets) between data and each theory.
Uncertainties on real maps come from 2000 block-bootstrap draws of the fillings (blocks of five columns), not from the likelihood. Real maps carry a smooth background the theory lacks (tip density of states, remote bands), so for them
data and templates are high-pass filtered alike ({highpass} meV) in a ±{emax_real} mV window, and the nuisance ranges are wider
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
{reproduce}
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
