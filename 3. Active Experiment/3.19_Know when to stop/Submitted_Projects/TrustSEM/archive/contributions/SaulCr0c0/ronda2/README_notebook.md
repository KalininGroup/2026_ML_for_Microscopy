# TrustSEM notebook — how to run it

Reproducible notebook for **Challenge 3.19 "Know when to stop"** (Machine Learning for Microscopy Hackathon 3).
It rebuilds, from saved results only, every table and figure of the deliverable: how accurate a cheap SEM view is at
measuring the eutectic-carbide area fraction, what the 25x more expensive view buys, and why we could not build a
trustworthy "stop / buy another view / abstain" rule.

* **Notebook:** `TrustSEM_notebook.ipynb` (English, 24 cells, runs top to bottom)
* **Figures:** `figuras/` — six figures, each as PNG (300 dpi) and SVG (vector)
* **This file:** environment, data, timing, expected output, technical review
* **Notes for the team:** `NOTAS.md` (in Spanish)

## 1. Requirements

* **Python 3.10 or newer** (tested on Linux with **Python 3.14.10**; the code uses no syntax newer than 3.8)
* Two third-party packages, pinned in `requirements.txt`:
  * `numpy==2.5.4`
  * `matplotlib==3.11.2`
  * (slightly older versions also work: numpy >= 1.24, matplotlib >= 3.7)
* Optional, only to open the notebook interactively: `jupyterlab` (or any Jupyter front end) plus `ipykernel`.

## 2. Quick start

From the repository root:

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r archive/contributions/SaulCr0c0/ronda2/requirements.txt
python -m pip install jupyterlab ipykernel     # only needed to open the notebook
jupyter lab archive/contributions/SaulCr0c0/ronda2/TrustSEM_notebook.ipynb
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r archive/contributions\SaulCr0c0\ronda2\requirements.txt
python -m pip install jupyterlab ipykernel
jupyter lab archive/contributions\SaulCr0c0\ronda2\TrustSEM_notebook.ipynb
```

Then choose **Run > Run All Cells**. The notebook also runs from its own folder; it finds the repository root by itself.

**Time:** environment setup 2-3 minutes (downloads about 60 MB); the notebook itself takes **about 5 seconds** on a laptop
(4.3 s measured in a clean environment). There is no training and no downloading inside the notebook, except the optional
picture in section 2.

## 3. What you should see at the end

* A results table whose values are (held-out, 12 regions, error in percentage points, pp):

  | Method | AsCast | Q980 0h | Q980 9h | Mean | Cost/region | within 5 pp |
  |---|---|---|---|---|---|---|
  | Constant (training mean) | 17.91 | 8.33 | 16.53 | 14.26 | 0.42 M | 0/12 |
  | Our forest, cheap view (primary) | 14.85 | 4.53 | 16.07 | **11.82** | 0.42 M | 3/12 |
  | Our forest, expensive view | 17.04 | 3.74 | 12.61 | **11.13** | 10.49 M | 3/12 |
  | Unsupervised clustering (secondary) | 19.38 | 10.42 | 6.21 | 12.01 | 0.42 M | 5/12 |

  plus a cross-check line showing that the constant matches the frozen `externo_resumen.txt` of the results folder.
* Seven inline figures: one picture of three BSE views with the reference mask (optional, section 2) and six result figures:
  1. `fig_error_vs_cost` — held-out error against cost, with the starter controls and the random-upgrade curve
  2. `fig_error_vs_coverage` — error of the accepted regions against coverage, risk ordering vs random abstention
  3. `fig_wrong_stops_vs_coverage` — accepted answers that are wrong (error above 5 pp) against coverage
  4. `fig_pred_vs_true` — predicted against true carbide fraction, with the ±5 pp band
  5. `fig_per_specimen` — error per specimen and per method
  6. `fig_decision_trace` — what the system decided on each region and why (A: delivered policy; B: experimental policy)
* The same six figures written to `figuras/` as PNG and SVG.
* The key sentences: constant 14.26 vs cheap forest 11.82 pp; expensive view 25x the cost for 0.69 pp; held-out Pearson
  −0.31; 3 of 12 regions within 5 pp; 9 of 12 accepted answers wrong; no validated stop rule.

## 4. Where the data come from

* **Images and masks** (only used for the optional picture of section 2): `data/processed_data.zip` in this repository
  (44 MB, 48 images + 12 masks, 1024 x 1024 uint8 `.npy`, with `index.json`). It is a subset of the **HCCI SEM dataset** —
  Bachmann, Stiefel, Müller, Mücklich, Zenodo [10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379),
  **CC BY 4.0** — cropped and prepared with the official starter (see `data/README.md`).
  The notebook reads the zip directly; it does not need to be unpacked (in Google Colab the first cell unpacks it anyway).
* **Results** (everything else): `benchmark/results/` in this repository, produced by the frozen method running once on
  the held-out specimen. The notebook reads:
  * `externo_B_baja/filas.csv` — cheap view, one row per region (`specimen, roi, fraction, verdad, error_pp, accept, risk, cost, vistas`)
  * `externo_B_alta/filas.csv` — expensive view, same columns
  * `externo_resumen.txt` — frozen summary text (constant per specimen), used as a cross-check
  * `decision_interno.csv` — internal-bench trace of the experimental three-decision policy
    (`roi, trained_on, eta_low, decision, error_pp`)
  * optionally `externo_mimo_nosup/filas.csv` (unsupervised secondary method) and `reproduccion/comparadores.md`
    (controls of the official starter, Otsu estimator). If either is missing, the notebook says so and continues.

Every file is read through one function that **validates the columns** and fails with a clear message if one is missing.

## 5. Pointing the notebook at another results folder

All results are read through the single variable `RESULTS_DIR` in the first code cell (default
`benchmark/results/`, or the value of the environment variable `RESULTS_DIR`). To use new results, either replace the
contents of that folder or set the variable:

```bash
RESULTS_DIR=/path/to/new/results jupyter lab archive/contributions/SaulCr0c0/ronda2/TrustSEM_notebook.ipynb
```

Re-running all cells then regenerates every table and figure; no code changes are needed. **The prose of section 4 quotes the
frozen numbers of `submission/SUMMARY_EN.md`** — if the results change, update that text as well (the notebook warns about this).

## 6. Google Colab

The first code cell is Colab-aware: in Colab it clones the public repository (`https://github.com/IEQ369/TrustSEM`),
installs any missing package and unpacks `data/processed_data.zip`; on a local machine it is a no-op. To try it:
upload `TrustSEM_notebook.ipynb` to Colab (or open it from GitHub) and run all cells.
**Not verified here:** we had no access to Google Colab while writing this (see `NOTAS.md`), so please run this once before
the deadline.

## 7. Technical review (what is verified and what is not)

| Item | Status |
|---|---|
| Runs top to bottom from scratch, no hidden steps | **Verified** in a clean folder: fresh `git clone`, fresh venv with the pinned requirements, notebook executed with a real Jupyter kernel: 4.3 s, 0 errors, 7 inline figures |
| Dependency versions | **Verified** on Linux (Python 3.14.10, numpy 2.5.4, matplotlib 3.11.2) and pinned in `requirements.txt` |
| Relative paths | **Verified**: no absolute paths in the notebook (it locates the repository root by itself); figures written next to the notebook in `figuras/` |
| Fixed seeds | **Verified**: `SEEDS = range(20)` for the random-upgrade curve and `RNG_SEED = 2026` for the random-abstention bands |
| Figure reproducibility | **Verified**: the six PNG files are **bit-identical** between runs; the SVG files have the same drawing but random internal ids and a creation date in their metadata, so they are not byte-identical |
| Numbers match `submission/SUMMARY_EN.md` | **Verified** one by one (see `NOTAS.md`); no mismatch found |
| Linux commands | **Verified** |
| Windows / macOS commands | **Not verified** (no machine available). The commands are the standard ones and the notebook uses only `pathlib`, but please test before relying on them |
| Google Colab cell | **Not verified** (no access to Colab) |
| Python 3.10–3.13 | **Not verified** (only 3.14.10 available here); the code avoids new syntax on purpose |

## 8. How this notebook was built

`build_notebook.py` holds every cell as text and writes `TrustSEM_notebook.ipynb`; `python3 build_notebook.py --run` executes
the code cells top to bottom without Jupyter (used to check the notebook and to regenerate `figuras/`). The notebook is the
deliverable; the builder is kept so the notebook can be reviewed as a text diff and re-checked.

## Credits

**Team:** IEQ369 (coordination, method, evaluation), SaulCr0c0 (check of evaluation and plots), ErikaCA99 (data and image
inspection). Built with AI assistants: Claude Code and Claude Fable; candidates or reviews from OpenAI, Xiaomi MiMo,
DeepSeek, NVIDIA and Google models; this notebook was assembled and checked with Xiaomi MiMo (MiMo-V2.6-Pro).
**Data:** HCCI SEM dataset, Bachmann, Stiefel, Müller, Mücklich, Zenodo 10.5281/zenodo.21931379, CC BY 4.0.
**Starter code:** DL4EM/michack3-reliable-sem.
