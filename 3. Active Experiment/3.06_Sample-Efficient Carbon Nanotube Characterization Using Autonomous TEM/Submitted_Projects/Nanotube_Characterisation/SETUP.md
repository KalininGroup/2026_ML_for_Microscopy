# Setup and reproduction

This page shows how to build the organiser's `temtwin` simulator from source and rerun the checks and results behind the Challenge 3.6 submission. For the judge reading guide and headline results start with [`README.md`](README.md); for the written summary see [`HACKATHON_SUMMARY.md`](HACKATHON_SUMMARY.md).

The agent drives the organiser's `temtwin` electron-microscope simulator. It is a Rust-backed Python extension and must be **built from source** on your platform (a local `solution/.runtime/` copy, if present, is macOS-specific, ignored by git, and does not load on other machines). These steps produced the live results in [`output/results_data/`](output/results_data/) (`digital_twin_mixture_summary.json`, `multiseed_eval.json`, `protocol_validation.json`).

## 0. Get the repository

```sh
git clone https://github.com/sqldinosaur/3.6_ML4M_CNTTEM_Final.git
cd 3.6_ML4M_CNTTEM_Final
```

## 1. Prerequisites

```sh
# Rust toolchain (temtwin has a compiled Rust extension)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
rustup default stable

# Python environment with the build tool and runtime deps
python3 -m venv ~/temenv
~/temenv/bin/pip install --upgrade pip
~/temenv/bin/pip install "maturin>=1.7,<2" numpy scipy matplotlib pytest

# Optional: dependencies for rebuilding reports, figures and the notebook
# ~/temenv/bin/pip install -r requirements.txt
```

## 2. Clone the simulator and datasets

```sh
mkdir -p ~/repositories/cab-ucf && cd ~/repositories/cab-ucf
git clone https://github.com/cab-ucf/tem_sim.git
git clone https://github.com/cab-ucf/tem_cnt_data.git   # 33 train + 25 eval S*.toml
```

## 3. Build and install `temtwin`

```sh
~/temenv/bin/pip install ~/repositories/cab-ucf/tem_sim/py
~/temenv/bin/python -c "import temtwin; print('temtwin OK')"
```

A quick smoke test (acquires one synthetic frame):

```sh
~/temenv/bin/python - <<'PY'
import temtwin
scope, _ = temtwin.open("cnt-mix", seed=1)
scope.set({"mag": 4e4, "obj.focus": -6e-7})
frame = scope.acquire(0.5)
print("frame", frame.data.shape, "pixel (m)", frame.dx, "t", scope.t)
PY
```

## 4. Run the agent against the real data

From the repository root, the headline **Bayesian posterior update with the protocol detector** is selected with `--update posterior`:

```sh
~/temenv/bin/python solution/agent.py \
  --data ~/repositories/cab-ucf/tem_cnt_data \
  --split eval --samples S4 S8 S15 --policies active prior \
  --prior mixture --update posterior \
  --detector protocol --voltage-kv 80 \
  --frames 12 --pixels 384 --seed 19 \
  --out results/check
```

Notes:

- `--update posterior` is required for the Bayesian result; the CLI default is the CDF blend (`--update cdf`).
- `--detector protocol` is the default; `--detector legacy` restores the old paired-fringe detector and the −28/−42/−65 nm defocus recipes.
- `--data` is passed explicitly because the agent's default `DATA` path is derived relative to the repository layout and may not match yours.
- Outputs go to `results/check/` (ignored by git); the committed canonical results live in [`output/results_data/`](output/results_data/) and [`solution/results/`](solution/results/).

## 5. Reproduce the headline evaluation and tests

**Unit tests (no simulator needed):**

```sh
~/temenv/bin/python -m pytest tests/ -q
# 43 passed
```

**Full 3-seed protocol evaluation (~2.5 h, requires `temtwin`):**

```sh
~/temenv/bin/python archive_code/multiseed_eval.py \
  --cnt-data ~/repositories/cab-ucf/tem_cnt_data \
  --seeds 11 19 23 --frames 12 --pixels 384 \
  --detector protocol --voltage-kv 80
```

This runs both the CDF and Bayesian updates plus fixed fields and writes `output/results_data/multiseed_eval.json` and `multiseed_per_specimen.csv` (copy the committed files first if you want to preserve them). The legacy baseline is the same command with `--detector legacy`; the committed legacy numbers are preserved in [`output/results_data/multiseed_eval_legacy.json`](output/results_data/multiseed_eval_legacy.json).

**Detector-only validation (step 3, both detectors on identical frames):**

```sh
~/temenv/bin/python solution/validate_protocol.py \
  --data ~/repositories/cab-ucf/tem_cnt_data --frames 3
```

This writes `output/results_data/protocol_validation.json` and `.csv`.

## 6. Rebuild deliverables (optional)

With `requirements.txt` installed (see [`archive_code/README.md`](archive_code/README.md) for each script's role):

```sh
~/temenv/bin/python archive_code/build_summary_figures.py && ~/temenv/bin/python archive_code/build_guides.py
~/temenv/bin/python archive_code/build_full_report.py
~/temenv/bin/python archive_code/build_protocol_report.py
~/temenv/bin/python archive_code/build_pdf.py
~/temenv/bin/python archive_code/build_solution.py
```

The artifact montage (`output/visualisations/summary_artifacts.png`) is committed; regenerating it needs the raw artifact frames, see `archive_code/build_summary_artifact_figure.py`.

## Notes

- Only the 25 public eval specimens (and 33 train) are available; the encrypted test set is not included.
- The build produces a platform-specific wheel (e.g. `temtwin-0.1.0-cp39-abi3-macosx_11_0_arm64.whl`); rebuild it per platform.
- Tests that do **not** need the simulator run anywhere with just `numpy scipy pytest`: `~/temenv/bin/python -m pytest tests/ -q`.
- Current deliverable links: [2-page summary](output/HACKATHON_2Page_Summary.pdf) · [40-page full report](output/CNT_3_6_Full_Report.pdf) · [protocol report](output/TEM_Diameter_Protocol_Report.pdf) · [artifact study](output/TEM_Twin_Artifacts_Report.pdf) · [technical guide](output/CNT_3_6_Explanation_and_Improvements.pdf).
