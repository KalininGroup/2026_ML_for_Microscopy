# Autofocus playground

Pick a recorded sample and a blurry start, then watch our searches step to focus.

## One branch

All playground work lives on **`kyle/autofocus-playground`** (it includes kyle's `kyle/playground-beacon` work: Hocus Focus, BEACON, the Fourier Focus rename). Work from that branch and push to it; start a short-lived branch from it only for a large change, and merge it back.

```bash
git fetch origin
```

```bash
git switch kyle/autofocus-playground
```

```bash
git pull --ff-only
```

Then follow the quick start below. To share the page on the team tailnet: `python playground/serve.py --no-browser --tailscale --port 5000`.

## Quick start

From the top of this repo, with Python 3.12 or newer:

```bash
pip install -r playground/requirements.txt
```

```bash
python playground/serve.py --data /path/to/SEM-fastgym
```

The browser opens by itself. Stop the server with Ctrl+C.

- `--data` is the folder that holds `volumes.csv` and `vol_01`, `vol_02`, ... from [SEM-FASTGym](https://doi.org/10.5281/zenodo.25042491). You can leave it out if the data is in `data/sem_fastgym_v1` here, in a `SEM-FASTGym` checkout next to this repo, or in `~/Downloads/SEM-fastgym`.
- The first start copies Kohen's and jclmb7's code from their branches into `playground/vendor/`, and downloads the RL agent from GitHub (about 1 MB). If it says a commit is missing, run the `git fetch` line it prints.
- **Optional, for fair v4 scores:** `python playground/train_v4_heldout.py` (20 to 25 minutes on 20 threads). Until then v4 uses its model trained on all 40 samples, and the page says so.

Other options: `--port N`, `--no-browser`. Keys during playback: left and right arrows step, space plays or pauses.

## Pages

| Address | What it is |
|---|---|
| `/` | Landing page, links to the others |
| `/ui/cube/` | Watch a search, with every setting drawn as a cube you can turn. Includes the new Fourier Focus |
| `/ui/dfd-explained/` | How Fourier Focus (formerly DfD) works, step by step, on real images. `/ui/fourier-focus/` also leads here |
| `/ui/results/` | Scores, images, compute time, training and test samples, and the grid check |
| `/ui/present/` | Slides for a video: initial settings, search replay, four methods side by side, Hocus Focus walkthrough (`#4`), key charts. Arrow keys or PageUp/PageDown, F for full screen, `#3` opens slide 3. Slide list: the `SLIDES` array at the top of the script |
| `/ui/baseline/` | The first version of the page, kept as it was on 17 December 2026 |

To add a page, make `ui/<name>/index.html`, add `<name>` to `PAGES` in `serve.py`, and add a card to `ui/index.html`.

## Reading the search pages

- **The maps show microscope settings, not places on the sample.** Every cell is the same field of view at a different focus (dZ) and stigmator (dSx, dSy) setting.
- **Black panel, what the search sees:** only the images it took and the settings it tried, counted from its start.
- **Green panel, the truth only we know:** the expert's setting, the sharpness of every recorded setting and the verdict. It opens when the search stops, or when you press "Reveal the truth".
- **Images used** follows `night/SCORING.md`: the start counts as 1, and going back to the final setting costs 1.

## The searches

| Button | Code | Limit |
|---|---|---|
| Hocus Focus (formerly BO-Focus; Kohen) | `koandgo/untrained-search` at `11cb06a`, the `bayes` arm of `untrained_search/code/combined.py` with the paper's calibrated settings: stop when no neighbour has a 5% chance of being sharper, half-step scale (`BO_FOCUS` in `methods.py`; the same values `untrained_search/code/h2h_ours.py` sets). Brightness left in | 25 images |
| Probe-jump v4 (jclmb7) | `jmgerac/night-survey` at `5c5d824`, `v4/ctrl.py` | 50 images |
| RL agent (benchmark baseline) | [`zzy-kevin/SEM-FASTGym`](https://github.com/zzy-kevin/SEM-FASTGym) at `95d5048`, `pretrained/plain47_64_64_32/policy.onnx` (PPO) | 50 images |
| Fourier Focus (kyle) | `kyle_dfd/dfd2.py` and `kyle_dfd/bench2.py`, unedited | 50 images |
| Bayesian search with maps, 80% stop (Kohen) | `koandgo/untrained-search` at `11cb06a`, `bayes_search/search.py` | 25 images |

**Other versions** (the dropdown on the cube page): Hocus Focus with brightness divided out; the Bayesian search with its uncalibrated defaults (stop at 10%, full step), with brightness left in or divided out; the Bayesian search with maps, 80% stop; Fourier Focus without its tie-break; and the RL agent with brightness divided out. Hocus Focus and the uncalibrated search run the same code; only the two settings differ. On 30 random starts each, the page's Hocus Focus takes the same images in the same order as the paper's runs (`untrained_search/results/h2h/ours_fastgym_*.json` on `koandgo/untrained-search`): 30 of 30 with brightness left in, divided out and recorded only.

`methods.py` wraps this code and records each image it asks for. The first Fourier Focus (`kyle_dfd/dfd.py`, `bench.py`) is only on the baseline page.

**Every search on the cube and results pages follows the same rules.** None is told where the recorded settings end. Up to 2 steps outside, it gets the benchmark's simulated image. Further out, the run fails. The baseline page still runs the older versions, where three methods had some knowledge of the edges (`reports/fairness.md`).

## Know before you quote a result

- **Which samples were used for what** is in `reports/splits.md`. Read it first: some scores are on samples the method was trained or tuned on.
- **v4:** once the held-out models are trained, each run uses one that never saw any sample from that recording day.
- **RL agent:** the only published model was trained on all 40 samples, so what you watch is optimistic. Quote the held-out row in `reports/splits.md`.
- **The maps search** uses maps of 32 other samples, which can include ones recorded the same day. It also doesn't repeat exactly on every machine.
- **Brightness:** Kohen's sharpness score, the RL agent's scores and Fourier Focus's last contrast check aren't corrected for the brightness drift on samples 14 to 40, so results there may be flattering.

## BEACON (`beacon`)

Choose **Other versions → BEACON (GP-BO)** on the cube page or **BEACON** on the presentation setup slide.
The adapter runs [SEM-FASTGym's implementation](https://github.com/zzy-kevin/SEM-FASTGym/blob/95d5048c8623050ba747a8a16940952c23c87350/baselines/methods.py#L158) with fixed settings from its parameter grid. It fits a Gaussian process to normalized variance and samples the highest predicted score plus two standard deviations. The final choice maximizes the predicted mean.

The two-step radius keeps all requests inside the simulator margin, so a start more than two steps from the target on any axis cannot succeed. Seed 11 and noise 0.01 are fixed for repeatable playback. The playground counts one start, two calibration probes (reusing the start), five random probes, 15 guided probes and an optional return, for 23–24 images. These settings describe this demo and may differ from tuned benchmark results.

## Kohen's trained search, then climb (`kms`)

`kohen_ms.py` runs Kohen's "trained search for 4 images, then climb" from `koandgo/full-workspace` (774f591), imported unedited from `vendor/koandgo_full-workspace`: a GPU search over maps learned from the samples of the other recording days, for at most 4 requests, then a climb on two sharpness scores. Settings are his frozen finalists. `kms` leaves brightness in and `kms_nb` divides it out. The `_ro` versions use his own rule, recorded images only. It needs PyTorch, and uses CUDA when there is a GPU. On the same GPU code, about 1 in 9 searches differ slightly from his saved runs, because his runs shared random numbers between 4 starts. Replaying his saved runs gives his published 83.0% / 86.3% (to within 0.1).

## Recorded images only

Methods ending `_ro` (`bofocus_ro`, `bofocus_nb_ro`, `bayes_ro`, `bayes80_ro`, `v4_ro`, `rl_ro`, `dfd2_ro` and the variants) run without the benchmark's simulated images, under Kohen's head-to-head rule (koandgo/untrained-search 3a85fc5, `results/h2h/RULES.md` rule 2): a setting that was never recorded is refused, costs one image and returns nothing, and the run goes on. What each method does with a refusal is in `reports/fairness.md`. Two edits make this possible: `kyle_dfd/bench2.py` skips refused frames in the fit and tie-break (3 lines; no change when nothing is refused), and `v4_recorded.py` is Kohen's recorded-only v4 controller. `v4_ro` uses held-out models retrained on recorded images only, as Kohen did: `python train_v4_recorded.py` (all 7 days in parallel, about 10 minutes on 20 threads; models in `vendor/jmgerac_night-survey/v4/cache_recorded`). The models are scikit-learn HistGradientBoosting, which runs on the CPU only.

## Re-scoring after a teammate pushes

`python rescore_changed.py --dry-run` fetches the team branches and lists the new commits, the changed files that a playground adapter actually reads (listed per method in `USES` at the top of the script; for Kohen's search, `combined.py` and every file it imports), and the methods that need re-running. Without `--dry-run` it re-exports the changed code, re-runs only those methods on the 2,000-start sample under both rules, re-times them, rebuilds `reports/` and prints old against new. `--method NAME` forces one, `--retrain` allows retraining v4 when its code changed, `--pin` moves the pins in `setup_code.py` afterwards. It only fetches and reads the teammates' branches. Old code and results are moved to `vendor/_old/` and `reports/data/sample/_old/`.

## Making the reports again

To regenerate the sampled BEACON and Hocus Focus comparisons alongside existing scores, run `python playground/benchmark.py --sample 2000 beacon bofocus bofocus_nb bofocus_ro bofocus_nb_ro` and then `python playground/report.py`.

```bash
python playground/benchmark.py --workers 14
```

```bash
python playground/timing.py
```

```bash
python playground/report.py
```

The first runs every method from all 25,346 starts and takes a while. It skips methods that already have a file in `reports/data/`, so you can stop it and run it again. Run the second with nothing else going on.

To test a running server: `python playground/check.py`.
