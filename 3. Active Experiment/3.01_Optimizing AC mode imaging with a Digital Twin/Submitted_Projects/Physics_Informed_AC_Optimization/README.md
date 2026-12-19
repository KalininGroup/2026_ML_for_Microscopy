# Autonomous AC-mode AFM with SmartAFM

**Machine Learning for Microscopy Hackathon 3 · Challenge 3.1 · December 2026**

Five Python algorithms operate the [SmartAFM digital twin](https://smartafm.com/). They select imaging conditions, monitor the interaction between the tip and sample, and estimate the tip radius. The simulator runs the fast feedback loop. Python reads each completed scan line and can change the settings for the next one.

## Results for judges

Each row links to the method, its limitations and the underlying **derived scores**. The challenges use different test sets. The figures are measured on the simulator and the acceptance criteria are project-defined.

| Task and report | Submission | Key result | Evidence |
|---|---|---|---|
| [1 · Force-limited imaging](docs/C1_report.md) · [Notebook](notebooks/C1_force_limited_imaging.ipynb) | B | Tuning stayed within the force limit in 29/32 runs versus 11/32 for the original controller. Final images passed on 4/6 blind conditions before the infeasibility check was added. | [Scores](results/c1x/summary.md) · [Images](figures/c1x/images_blind.png) |
| [2 · Low-force repulsive imaging](docs/C2_report.md) · [Notebook](notebooks/C2_stable_repulsive_lowest_force.ipynb) | B2 | All six fresh blind frames reached 99.9% repulsive coverage. Five reached 100%. Median peak force was 81.8 nN. | [Scores](results/c2x/summary.md) · [Images](figures/c2x/images_blind2.png) |
| [3 · Fast attractive imaging](docs/C3_report.md) · [Notebook](notebooks/C3_fastest_attractive_scan.ipynb) | B | Median line rate was 2.56 Hz across 22 cases. 20/22 were fully attractive by phase and 13/22 met all force, phase and fidelity checks. | [Scores](results/c3x/summary.md) · [Trade-offs](results/c3x/figures/pareto.png) |
| [4 · Self-tuning feedback](docs/C4_report.md) · [Notebook](notebooks/C4_self_tuning_feedback.ipynb) | B | Starting at 30% of the tuned gain, B reached 90% in 10–23 lines without overshoot on three cases. Doubling scan rate showed no advantage over fixed gain. | [Matched tests](results/c4x/summary.md) · [Recovery](results/c4x/dynamic_summary.md) |
| [5 · Tip radius estimation](docs/C5_report.md) · [Notebook](notebooks/C5_tip_estimation.ipynb) | B | Median absolute percentage error was 1.05% on 14 blind AC240 cases. 13/14 were within 10%. The four AC160 blind cases cover a narrower radius range. | [Scores](results/c5x/blind/blind_scores.csv) · [Summary](docs/C5_presentation.md) |

![Blind tip-radius estimates and sample dependence](results/c5x/figures/blind_results.png)

### What we learned

- **Force and phase answer different questions.** An attractive phase can coexist with a brief repulsive impact. C1 records tuning peaks separately from final-frame peaks. C2 and C3 evaluate both directions of each line.
- **Initial tuning mattered most for C4.** Matched fixed-gain and adaptive runs produced similar height errors under steady conditions. A deliberate low-gain start exposed differences in recovery.
- **Changing the measurement helped C5.** The AC240 estimator rescans small tips at lower amplitude to improve sensitivity. It uses a separate measurement for ambiguous adhesion. Very small tips and rough surfaces remain difficult. [Calibration sensitivity](results/c5x/figures/sensitivity.png)
- The comparison methods include Gaussian processes, constrained Bayesian optimization, recursive least squares and tree regressors. We chose each submission based on observed performance and complexity. Algorithm letters are local to a challenge.

## Run offline

Use Python 3.14, the version used for verification. Clone the repository and create a virtual environment.

```sh
git clone https://github.com/1996suryamandalreddy-maker/smartafm-ac-imaging.git
cd smartafm-ac-imaging
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux. From the repository root run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python scripts/check_release.py
```

The tests and [five walkthrough notebooks](notebooks/) use local code, synthetic inputs, or published summaries. They need no account. To run the notebooks interactively, install `jupyterlab` and run `jupyter lab`. The [data and reproduction guide](docs/DATA.md) explains what requires a simulator account.

## Run on the digital twin

Use an authorized [SmartAFM account](https://smartafm.com/). Set the environment variable `SMARTAFM_KEY` or put the key in a file named `key` inside `.smartafm` in your home directory. Keep the key out of the repository. Select the sample and probe in the web app and run **one command at a time**. These commands start live simulations and change instrument settings. C1 uses an example maximum of 2 nN.

```sh
python -m afmac.c1x --algo B --fmax-nN 2
python -m afmac.c2x --algo B2
python -m afmac.c3x --algo B
python -m afmac.c4x --algo B
python -m afmac.c5x
```

Use `--help` to inspect a command offline. Results are written under each challenge's `results/cNx/runs/` directory. C5 uses the included [frozen model and metadata](results/c5x/model/) for AC240 and AC160. Only load trusted pickle files. The original `python -m afmac` and optional MCP interface expose earlier baselines. Use the five commands above for judging.

## Code map

| Directory | Responsibility |
|---|---|
| [afmac](afmac/) | [API client](afmac/client.py), [scan handling and scoring](afmac/core.py), [search engine](afmac/engine.py) and original baselines |
| [C1](afmac/c1x/) · [C2](afmac/c2x/) · [C3](afmac/c3x/) · [C4](afmac/c4x/) · [C5](afmac/c5x/) | Per-challenge controllers, estimators and command-line entry points |
| [scripts](scripts/) | Experiment setup, calibration, comparisons and figure generation |
| [tests](tests/) | Offline regression, signal-processing and model tests |
| [docs](docs/) · [notebooks](notebooks/) | Technical reports and executed notebooks with figures and offline examples |
| [results](results/) · [figures](figures/) | Published summary tables, rendered comparisons and fitted C5 model |

This is a digital-twin submission. Thresholds and calibrations have not been validated on physical microscopes.

**Challenge credit** · Roger Proksch, Jason Bemis and David White, Oxford Instruments Asylum Research. [Hackathon website](https://kaliningroup.github.io/mic_hackathon_3/).

