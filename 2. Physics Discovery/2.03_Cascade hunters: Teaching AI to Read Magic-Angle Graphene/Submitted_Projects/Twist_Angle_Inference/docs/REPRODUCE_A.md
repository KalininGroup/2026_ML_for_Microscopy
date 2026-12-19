# Reproducing module A's real-data results (lab log entries 17–34)

Every number in `docs/log_c_ml.md` entries 17–34 comes from one of the commands below. The log entry
is the record: it gives the rule (fixed before the run where marked "Pre-registration"), the
output and the reading. This file only says how to rerun it from a clean checkout.

## 1. Environment

- Python ≥ 3.10 with this package installed (`pip install -e .`) and the organisers'
  `cascade-hunters` package. The organisers' data (theory grid, pseudo-experiments, converted real
  panels) download automatically from the Hugging Face dataset `omniscale-ai/cascade-hunters` on
  first use; the snapshot used for every entry is `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`.
- Several entries run teammates' code **read-only** at a fixed commit. Check those out as detached
  worktrees next to this repository; nothing in them is modified:

```bash
git worktree add --detach ~/ch-c-inference d6e6046   # C's matcher, origin/c/inference (entries 17, 19)
git worktree add --detach ~/ch-b-features  c21028b   # B's feature extractors, origin/b/features (entry 24)
```

Scripts that need them say so in their docstring and are run with `PYTHONPATH` pointing at that
tree (both trees name their package `ch_team`, so A's `realaxes.py` is loaded by file path there).
C's matcher has been on `main` since 1124035; entries 28–33 and 39–41 now run on it directly
(`PYTHONPATH=src`, through `infer_diagnostics()`) and give the same numbers as on d6e6046 (entry 45).

## 2. External data

Some panels were never converted by the organisers. They come from the papers' own Zenodo records
(all CC BY 4.0) and are kept **outside** the repository:

```bash
python scripts/fetch_external.py          # download what is missing into ~/ch-data-scout, check md5s
python scripts/fetch_external.py --check  # verify only, no network
```

| path under `~/ch-data-scout` | source | md5 |
|---|---|---|
| `wong2020/ext_fig_4{a,b}_{bias,gate,didv}` | Zenodo 3653524 (Wong et al., Nature 2020) | in `fetch_external.py` |
| `oh2021_zenodo/fig1f` | Zenodo 5722484 (Oh et al., Nature 2021) | `8c3ea5b80f0904d5290dfdad37fe1a39` |
| `choi2021/data.zip` → `extracted/` (9 folders) | Zenodo 5173159 (Choi et al., Nat. Phys. 2021) | `c218a01a2dda111eefca3947bbaa5b9e` |

Zenodo rate-limits bursts (HTTP 403); the script retries with back-off. Xiao 2026 and Yu 2022
(used in entry 23 via the organisers' dataset) are not openly licensed: use them only within the
hackathon, with citation, and never commit them.

## 3. Commands, by log entry

| entry | what | command | needs |
|---|---|---|---|
| 17 | A vs C on 396 fresh pseudo-experiments (seed 9801) | `PYTHONPATH=src python scripts/ac_export.py --per-cell 33 --seed 9801 --out runs/ac_9801.json`, then `ac_run_c.py` and `ac_axes.py` on that file | C tree |
| 18 | data-derived gate axis on the real panels | `PYTHONPATH=src python scripts/real_gate_axis.py` | — |
| 19 | tip gating; C's real fits in three arms | `PYTHONPATH=$HOME/ch-c-inference/src python scripts/real_payoff_c.py` | C tree |
| 20 | curvature, same-device reproducibility | inline exploration; numbers are in the entry | — |
| 21 | lever arm at a second twist angle (θ² scaling) | `PYTHONPATH=src python scripts/real_twist_scaling.py --data ~/ch-data-scout/wong2020` | external |
| 22 | θ² test on Choi's raw folders | `PYTHONPATH=src python scripts/real_choi_twist.py --zip ~/ch-data-scout/choi2021/data.zip --work ~/ch-data-scout/choi2021/extracted` | external |
| 23 | tip gating vs Xiao's per-pixel filling | `PYTHONPATH=src python scripts/real_xiao_tip.py` | — |
| 24 | Wong vs Oh (premise withdrawn in entry 25) | `PYTHONPATH=$HOME/ch-b-features/src python scripts/real_wong_oh.py` | B tree |
| 25 | literature check, Oh Device A ≠ Wong Device A | reading of arXiv:2109.13944 (Methods; quotes in the entry) | — |
| 26–27 | same-device test on Oh Fig. 1f | `python scripts/real_oh_device_b.py ~/ch-data-scout/oh2021_zenodo/fig1f` | external |
| 28–29 | temperature test, Choi Fig. 4f–i | `PYTHONPATH=src python scripts/real_choi_temperature.py --work ~/ch-data-scout/choi2021/extracted` | external |
| 30–31 | per-sample table + off-grid control | `PYTHONPATH=src python scripts/a_sample_table.py` (writes `runs/sample_table.md` and `results/real_samples_a.csv`) | external |
| 32–33 | synthetic off-grid test | `PYTHONPATH=src python scripts/a_offgrid_synth.py` | — |
| 34 | grid-extension feasibility | reading of arXiv:2303.03429, Appendix I (values in the entry) | — |
| 39–40 | matched-window same-device test | `PYTHONPATH=src python scripts/real_matched_window.py` | external |
| 41 | real-sample CSV, full and ±40 mV windows | as 30–31 | external |
| 42–43 | off-grid θ = 1.12°, ε = 8 cascade and cross-machine check | in the organisers' tbg-ipt checkout (ea4a28b): `scripts/grid_list.sh LIST 4 a`, then `scripts/export_hf.py:export_grid` (parameter file and md5s in the entries) | tbg-ipt |
| 44–46 | same-device pinned-window spacing test (rule by A, extraction by B, verdict in 46) | B's `scripts/b_window_centres.py` at b/features 1256df3: `--wong fig1c_high_res`, `--wong fig1c_low_res`, `--fig1f ~/ch-data-scout/oh2021_zenodo/fig1f`, each with `--v-cnp 1.36 --dv-per-nu 9.400`; scoring by hand from entry 44's rule | B's script, external |
| 47–48 | stress test beyond the hard level (breaking point, σ honesty, nuisances vs real r*) | `PYTHONPATH=src python scripts/a_stress_synth.py --per-cell 20 --seed 9601` | — |
| 49–50 | corner test: does heavy calibration error push fits into the real-data corner? | `PYTHONPATH=src python scripts/a_corner_synth.py --per-cell 40 --seed 9701` | — |
| 51–52 | strain or solver: QMC references (unstrained vs strained + relaxed) fitted with the IPT library | `PYTHONPATH=src python scripts/a_strain_corner.py --per-cell 15 --seed 9851` | — |
| 53–54 | strain vs ordering: QMC #2 / #3 / #5 fitted with the IPT library on a narrower window | `PYTHONPATH=src python scripts/a_order_corner.py --per-cell 15 --seed 9881` | — |

Figures: `PYTHONPATH=src python scripts/a_figures.py --twist-data ~/ch-data-scout/wong2020 --choi-work ~/ch-data-scout/choi2021/extracted`
(writes `figures/a_*.png`, git-ignored).

Tests: `pytest -q tests` (toy maps for `realaxes`, among others). Gates before any commit:
`python scripts/log_gate.py` and `python scripts/decisions_gate.py`.

## 4. What reproducibility does not cover

Post-hoc checks run inline (marked "post-hoc" or "exploration" in the entries: 20, the noise
control in 29, the ε/w0w1 shifts in 33) report their numbers in the entry but have no script.
Pseudo-experiments are seeded and deterministic; the real-data fits are deterministic given the
pinned commits and the Hugging Face snapshot above.

## 5. A's Task 2 pipeline (not the team submission)

The team submits C's pipeline (`scripts/make_submission.py`). A's own pipeline is kept reproducible:
`python scripts/make_submission_a.py --split test --out <file>` rebuilds
`submissions/archive/a_test_v1_margin.csv` byte for byte (log entry 37).
