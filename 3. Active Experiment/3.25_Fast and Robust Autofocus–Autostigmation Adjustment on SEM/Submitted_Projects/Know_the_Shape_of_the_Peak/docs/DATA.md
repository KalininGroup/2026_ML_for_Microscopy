# Data and upstream sources

| | |
|---|---|
| Data set | SEM-FASTGym V1.0: 40 focus-stigmation volumes, 25,346 micrographs (388 x 388, uint8), 10 specimens, Hitachi SU7000 |
| Source | Zenodo, DOI `10.5281/zenodo.25042491` (https://doi.org/10.5281/zenodo.25042491) |
| Licence | CC BY 4.0 (per the upstream README) |
| Location | `external/SEM-FASTGym/data/sem_fastgym_v1/` (git-ignored), 40 volumes, 2.6 GB unpacked; downloaded with the kit's `scripts/download_dataset.py`, which checked the archive's MD5 (`8a190321e376e09b…`, as printed by the script) and removed the zip |

| Upstream code | Repository | Commit | Licence |
|---|---|---|---|
| SEM-FASTGym (simulator, Gym environment, baselines, pretrained agent, folds) | https://github.com/zzy-kevin/SEM-FASTGym | `95d5048c8623050ba747a8a16940952c23c87350` | MIT |

Cite as: Zhang, K. et al., "SEM-FASTGym: Dataset and Reinforcement Learning Agent for Focus
and Astigmatism Correction on Scanning Electron Microscope", Zenodo, 2026, version 1.0.0,
doi:10.5281/zenodo.25042491 (from the upstream README's BibTeX entry).

Setup commands, from the repo root:

```bash
git clone https://github.com/zzy-kevin/SEM-FASTGym.git external/SEM-FASTGym   # commit 95d5048c8623050ba747a8a16940952c23c87350
python -m venv .venv && .venv/bin/pip install -e . -e "external/SEM-FASTGym[dev]"
cd external/SEM-FASTGym && ../../.venv/bin/python scripts/download_dataset.py
../../.venv/bin/python -m pytest -q tests        # 19 passed
```

## Rules

Raw data is never modified and never committed. Derived data goes to `outputs/` with the
script that produced it.
