# Submission form answers (challenge 2.3, Cascade Hunters)

Paste these into the form at https://forms.gle/fUJh65WQHAHHuTGy5 and, for the hackathon, into the general submission form.

**Team:** <your team name>

**Challenge:** 2.3 Cascade Hunters: Teaching AI to Read Magic-Angle Graphene (Ustyuzhanin, Wehling, Lichtenstein, Crippa)

**Project title:** Cascade Court: calibrated verdicts on magic-angle graphene

**Test CSV (public link):** {repo_url}/blob/<commit>/submission/test_predictions.csv (240 rows: id, theta, eps, w0w1 and their sigmas)

**Public repository (required):** {repo_url}/tree/<commit>

**Results page:** {pages_url}

**Short description of the method:**
An exact likelihood inversion of the organisers' microscope model, not a learned regressor. Every grid cascade is rendered as the
forward model would show it (four resolution levels, bias shifts in 0.3 mV steps) and correlated with every measured spectrum in one
matrix product; the evidence of a spectrum is −log(1 − ρ²), the likelihood with free scale, offset and noise. For each cascade an exact,
bounded search in C finds the gate calibration (offset, lever arm, non-linearity) and bias shift (offset, tip gating) that explain the
map best. A posterior over the 86 cascades uses one temperature calibrated on 120 fresh maps from the official generator (our seeds),
and the answer is the Bayes decision for the challenge's near-hit rule; each sigma is the posterior root-mean-square distance
of that parameter from the answer. Dev: {dev_overall}
weighted near-hit score (exact hits {dev_exact} for easy / medium / hard); fresh synthetic maps: {syn_overall}; truth inside 2σ:
{cov_dev} on dev. Nothing is trained on the answers; everything runs on a laptop CPU.

**Real experiments (Task 3), best-matching parameters and how sure:**

{real_table}

Uncertainty on real maps comes from a block bootstrap over fillings, because the likelihood is misspecified there.
{real_findings}

**Beyond the leaderboard (on the results page and in the README):**
- *Self-driving STS (agent-driven instrument):* on the organisers' forward model as a virtual instrument, the Court picks each next gate
  voltage where the plausible cascades disagree and stops at a 0.95 probability of a near hit. On {sd_maps} fresh pseudo-experiments with an
  unknown gate calibration it stopped after a median of {sd_median} spectrum (mean {sd_mean}; a full map has about {sd_full}), and {sd_near_stop} of
  its verdicts were near hits. An operator's console shows each next gate and why, and a stopping knob lets the human set the
  reward (how sure before stopping) while the agent picks the action.
- *What to measure next:* on every real sample the plausible cascades disagree most at filling +3 to +3.9, where the data stop; energy
  resolution is not the bottleneck ({rx_strain_42} of the strain contrast survives 4.2 K and 1 mV rms lock-in modulation). The prescription
  is given in lock-in settings.
- *One twist, three views:* each blind twist angle becomes the moiré period (STM) and diffraction-spot splitting (TEM/4D-STEM) it implies;
  Wong 2020: {tw_wong} from spectra against {tw_wong_pub} published.
- *Ask the Court:* Claude answers visitors from the computed results through a Vercel function that keeps the API key off the page.

**Sponsor technology used:** Constructor Labs' Cascade Hunters kit (forward model, virtual instrument, replicates, scorer); Anthropic's
Claude (the coding and analysis agent, and the page's question answering); Vercel (key-safe function); GitHub Pages (the page).

**Video:** <link to the 2-minute video>

**Write-up:** {repo_url}/blob/<commit>/docs/summary.pdf
