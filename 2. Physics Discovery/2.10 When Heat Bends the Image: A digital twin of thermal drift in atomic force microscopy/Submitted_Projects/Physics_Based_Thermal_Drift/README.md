# afm-thermal-drift-twin

**A runnable digital twin of thermal drift in atomic force microscopy.**
Microscopy Hackathon 3, challenge 2.10, *"When Heat Bends the Image"*.

A heated sample stage warms the holder, the piezo scanner, the frame and the cantilever head
at different rates. Their expansion moves the tip relative to the sample (X, Y, Z), and that
motion keeps going after the stage reaches its plateau. Each AFM pixel is recorded at a
different time, so the motion bends features inside a single image.

This repository contains:

1. **A synthetic instrument ("truth")**. Its parts:
   - a 5-node thermal RC network with a saturating PI-controlled heater and temperature-dependent losses;
   - four virtual holder sensors (lag, bias, noise, quantisation) and a cantilever-resonance observable;
   - X/Y/Z drift from thermal expansion, gradient bending, clamp backlash (hysteresis), creep and stochastic drift;
   - a timed raster scanner that produces distorted height maps.
2. **An identified digital twin.** It uses interpretable exponential thermal modes (time
   constants in s, amplitudes in nm/K) plus a linear creep term. It is calibrated from
   limited observations of **one** programme by least squares and Bayesian MCMC, and
   validated on **held-out** programmes.
3. **Uses of the twin:**
   - per-pixel image correction compared with the classical linear method;
   - drift forecasting compared with persistence and linear extrapolation;
   - a **Claude agent** that decides when to scan, compared with simple rules;
   - **inverse design** of the heating programme.

![overview](figures/fig00_overview.png)

## Headline results

The twin is calibrated on programme **A** only. Programmes **B, C, D** (and **E** for the
agent) are held out: they were never used to fit or select anything. The full set of numbers
is in [`results/key_numbers.md`](results/key_numbers.md).

| what | result |
|---|---|
| Calibration observations | Time-stamped particle tracking: 1173 point observations, 0.64 nm RMS. Classical frame registration accumulates 5–60 nm of error. |
| Identified thermal modes (posterior median and 90% CI) | τ = 10.7 [10.2–11.1] s, 316 [304–327] s, 7.2 [6.2–8.3]·10³ s |
| Held-out drift prediction, RMSE X/Y/Z | B 5.6/1.9/5.0 nm, C 2.6/2.6/3.6 nm, D 4.0/2.6/6.2 nm. The drift itself spans 300–1500 nm. |
| Uncertainty, 90% band coverage | Parametric MCMC: about 10% (**overconfident**). Block bootstrap + σ: 73–99% (mostly 87–98%). |
| In-frame distortion during D's 10 K/min ramp | none 48 nm, classical 16 nm, **twin 2.0 nm** |
| Absolute position error over all frames of D | classical 51 nm, twin 3.9 nm, **twin + marker assimilation 3.0 nm** |
| Forecast of the drift change, 20 min ahead (lateral) | persistence 195 nm, linear extrapolation 370 nm, **twin 12 nm** (at 2 min: 4 nm) |
| Prospective (live) scan correction on D | region offset up to 500 nm → ≤ 13 nm; in-frame distortion 7.4 → 0.7 nm |
| Inverse design of the programme (time until drift < 2 px/frame) | 4 K/min ramp 15.1 min; best plain ramp 9.3 min; **twin-designed overshoot 7.2 min** (checked on the ground truth) |
| Scan-or-wait agent (6 paired held-out episodes on B and E, score up to 4) | Claude 2.70 (forecast tool) / 2.71 (+ plan tool); best rule, a twin MPC with a margin tuned on A, 2.48; fixed wait 1.33; oracle 3.15. On D no strategy gets a sharp frame. Small n; 18 Claude episodes cost about US$0.70. |

### What did not work (negative results)

* **Overconfident Bayesian bands.** The MCMC posterior assumes i.i.d. noise, but the residuals
  are correlated and contain unmodelled hysteresis, so the parametric 90% bands cover only
  about 10%. A moving-block bootstrap over frames fixes most of this.
* **Kalman assimilation of registered offsets makes things worse** (D: 3.9 → 49 nm), because
  it inherits the bias that accumulates in frame registration. Assimilating marker increments
  instead works (3.0 nm).
* **BIC picks degenerate models**: duplicated time constants, or τ at the prior bound. The
  unrestricted setpoint-driven model then reaches 186 nm error on a held-out cycle. We select
  only among identifiable models.
* **Self-consistent re-registration** (correct with the twin, then register again) degraded
  X/Y and only helped Z.
* **A linear setpoint→sensor model cannot follow passive cooling.** Adding a cooling-rate
  limit reduced the error by 25–35%, but at 2 min the end-to-end programme twin is still the
  better forecaster.
* **The twin is linear**, so the clamp backlash (about 12 nm) and the temperature-dependent
  gains remain as structured residuals.
* **A bug found by reading the agent's transcripts.** The first input forecast restarted the
  lag model from the last sensor reading and let it relax to the model's steady state. A
  ~0.2 K per-run sensor bias then appeared as a fake transient just after "now", so a frame
  started now always looked worse than one started a minute later. The literal MPC therefore
  never scanned (paired score 0.22), and the tuned thresholds drifted above the 3.9 nm
  criterion. Carrying the measured−model offset forward fixed it: MPC 0.22 → 1.35 over all
  9 paired episodes. The old runs are archived in `results/archive/`. For drift *increments*
  the effect is small and mixed (better at 5–10 min, slightly worse at 20 min; see fig14).
* **The forecast draws ignore stochastic drift**, so p90 ≈ median and the thresholds tuned
  on A still sit above the 3.9 nm criterion (4–5 nm).
* **Settling criterion in the inverse design.** "Every frame below 1 px for 30 min" is never
  met on the ground truth because of the stochastic drift, so we used a robust criterion
  (95% of frames below 2 px).

## How it works

* **Synthetic instrument** ([`docs/model.md`](docs/model.md)): heater power from a PI loop →
  5-node RC network → four holder sensors and a cantilever f₀ → drift from expansion,
  bending, backlash, creep and Ornstein–Uhlenbeck noise. Each pixel has a time stamp from
  the raster, so a 128-s frame is distorted by the drift during that frame.
* **Classical baseline**: phase-correlation registration with a Hann window and a robust
  median of three estimates, plus a constant-velocity model inside each frame (the standard
  linear drift correction).
* **Identified twin**: d = Σ A·LowPass_τ[u] + v·t + c. It is fitted by variable-projection
  least squares on sparse observation operators (point observations from markers, frame
  averages from registration), then by emcee with the linear parameters marginalised.
  Model selection is BIC among identifiable models; uncertainty comes from a moving-block
  bootstrap. An identified, passive-cooling-limited input model maps the known programme
  to a future sensor reading, which is what makes forecasting possible.
* **Agent**: [`src/afmtwin/agent.py`](src/afmtwin/agent.py). Claude (`claude-opus-5-5`)
  runs a manual tool-use loop on the Messages API with the tools `get_status`,
  `forecast_drift`, `scan` and `wait`, plus `evaluate_plan` in the planner variant.
  Baselines: scan at hold start, a fixed wait, twin thresholds and a twin MPC planner, all
  tuned on A, plus an oracle that knows the true drift.

Literature review: [`docs/literature.md`](docs/literature.md) (about 60 references with links).
Two-page summary: [`docs/summary.pdf`](docs/summary.pdf). Slides:
[`docs/slides/slides.pdf`](docs/slides/slides.pdf) (full deck). Presentation video (≤ 2:20): designed deck [`docs/slides/deck.pptx`](docs/slides/deck.pptx)
([PDF](docs/slides/deck.pdf), built by [`scripts/deck/build_deck.js`](scripts/deck/build_deck.js) with
hero panels from [`scripts/deck/make_hero.py`](scripts/deck/make_hero.py)); narration
[`docs/narration.md`](docs/narration.md) → [`docs/elevenlabs/full_plain.txt`](docs/elevenlabs/full_plain.txt);
assembled with a small slides + voice-over kit (ElevenLabs audio, Whisper alignment, ffmpeg).

## Data

There is no external dataset: the challenge asks teams to generate their own inputs. All
data are synthetic and regenerated by the scripts with fixed seeds. The `data/` folder is
not tracked.


## Quick start

```bash
git clone https://github.com/Jesus-OP/afm-thermal-drift-twin.git && cd afm-thermal-drift-twin
conda env create -f environment.yml      # or: pip install -r requirements.txt
conda activate afmtwin
python -m pytest -q tests        # unit tests
python scripts/run_all.py        # regenerates every figure and results/*.json (no API calls)
```

Each script can also be run on its own:

| script | what it does | runtime |
|---|---|---|
| `scripts/01_twin_demo.py` | Minimum demonstration: thermal states, sensors, X/Y/Z drift, reference vs distorted scans, held-out programmes, heating-rate and hold sweeps, repeated cycles | ~30 s |
| `scripts/02_calibrate_validate.py` | Calibrate on programme A (markers + registration), model selection, MCMC, validation on B/C/D, sensor placement | ~10 min |
| `scripts/03_correct_forecast.py` | Image correction (none / classical / twin / twin+Kalman) and forecasting on held-out programmes | ~2 min |
| `scripts/04_agent.py [--llm]` | Scan-or-wait decisions: rules tuned on A, Claude agent on held-out programmes (results cached in `results/04_claude_runs.json`) | ~1 min (+LLM) |
| `scripts/05_inverse_design.py` | Twin-designed heating programmes (overshoot), checked on the ground truth | ~1 min |
| `scripts/06_prospective_scan.py` | Live scan correction: the scanner follows the twin's estimate | ~1 min |
| `scripts/07_key_numbers.py`, `08_summary_figure.py` | Collect the headline numbers and draw the overview figure | seconds |

The LLM agent needs Anthropic API credentials: run `ant auth login`, or set `ANTHROPIC_API_KEY`.

## Repository layout

```
src/afmtwin/
  programme.py     temperature programmes (heat / hold / cool, repeated cycles)
  truth.py         synthetic instrument: RC network, PI heater, sensors, mechanics -> drift
  scan.py          reference height map, timed raster, distortion, fast inverse-mapping correction
  registration.py  classical baseline: phase-correlation registration + linear within-frame model
  markers.py       time-stamped particle tracking -> point observations of the drift
  reduced.py       identified twin: exponential modes + linear term, VarPro LSQ, emcee, Kalman bias
  experiment.py    continuous-scanning sessions and calibration observation operators
  agent.py         scan/wait episodes, rule controllers, Claude tool-use agent
  plotstyle.py     shared figure style
scripts/           numbered, reproducible experiments (write figures/ and results/)
docs/              literature review, summary, video script, slides
tests/             unit tests
```

## Credits and development

Team MicroSapiens, Microscopy Hackathon 3 (challenge 2.10, proposed by Denis Alikin). All work
was done during the hackathon. It was developed with an AI coding assistant (Claude Code),
directed and reviewed by the team. No external datasets, pretrained models or third-party code
were used beyond the open-source Python packages listed in `requirements.txt`; the literature
that informed the model is cited in [`docs/literature.md`](docs/literature.md).
