# Data

There is no measured data in this project. Everything is produced by the TEM-view simulator.

## Upstream checkouts (in `external/`, git-ignored)

| What | Source | Commit |
|---|---|---|
| Hackathon kit | https://github.com/Advanced-EM/TEM-view-hackathon-2026 | `8cc3755640e0c2b881a4c56113390a2a989ed2cc` |
| TEM-view | https://github.com/Advanced-EM/TEM-view | `54f8bba11a448ea0872020695580ede2923d27b8` (the kit's `TEMVIEW_COMMIT`) |

```bash
mkdir -p external && cd external
git clone https://github.com/Advanced-EM/TEM-view-hackathon-2026.git
git clone https://github.com/Advanced-EM/TEM-view.git
git -C TEM-view checkout $(cat TEM-view-hackathon-2026/TEMVIEW_COMMIT)
```

The kit applies its patch `0001-scripted-damage-sim-time.patch` to the TEM-view checkout the
first time it connects, so `git status` there shows a modified tree. Sizes: 238 MB and 39 MB.

The simulator needs Node.js 20 or later (used here: v22.24.0), for example with `nvm install 22`
or the official tarball unpacked to `~/.local/opt/node`. `tem_align.simulator.find_node` looks
on PATH, then there, then in nvm.

## Licences

- Kit and hackathon use: "TEM-view hackathon license", © Roberto dos Reis, All Rights
  Reserved. Participants may use, run and modify TEM-view at the pinned commit and the kit,
  and publish their own code and results, including excerpts needed to reproduce them, with
  attribution, until 31 December 2027. Not granted: commercial use, redistributing TEM-view as
  a whole. What a participant submits to the TEM-view project is licensed to Roberto dos Reis.
  A participant's own code is theirs, under a licence of their choice.
- TEM-view itself: PolyForm Noncommercial 1.0.0.

## What the simulator told us, and what we found

**From the challenge README and code (told):**
- Tasks, budgets (60 and 150 acquisitions or analyses), time limits (2 and 5 minutes), the
  restricted interface (`set`, `command`, `aberrations`, `acquire`, `analyze`, `state`,
  `step`), and that the leaderboard averages the two tasks on secret seeds.
- A submission is one Python file, self-contained apart from numpy, scipy, scikit-image,
  torch and jax.
- The hidden corrector misalignment is drawn as: defocus ±(2 to 40) nm, C3 ±(6 to 60) µm,
  A1 8 to 118 nm, B2 120 to 2,520 nm, A2 120 to 2,520 nm, A3 0 to 15 µm, with uniform angles
  (`js/scenarios.js`).

**Found ourselves:**
- An acquisition in Ronchigram mode returns one 256 x 256 float32 array and no calibration;
  two acquisitions in the same state are identical (no noise per frame).
- Knob and hidden misalignment add, n-fold terms as vectors at n times the angle
  (`scripts/oracle_tolerance.py`).
- The score needs about 99 % of the misalignment cancelled (`scripts/oracle_tolerance.py`).

## Generated data sets

| Name | What | Challenge seeds | Command | Location | Size |
|---|---|---|---|---|---|
| v1 | 40,000 samples: 5 Ronchigrams (float16, 256 x 256) at defocus offsets 0, -20, +20, -60, +60 nm, the 10-value label, the hidden misalignment | 100000-139999 (shards of 250; the last 8 shards, seeds 138000-139999, are the validation set) | `bash scripts/run_v1.sh` | `outputs/data/v1/` | 25 GB |
| v1_bin2 | v1 with frames averaged 2 x 2 to 128 x 128 (`bin_factor` in each shard) | as v1 | `temalign bin-data outputs/data/v1 outputs/data/v1_bin2 --factor 2` (26 s) | `outputs/data/v1_bin2/` | 6.2 GB |
| v2 | 120,000 more stacks, same generator and settings as v1 | 140000-259999 | `temalign datagen outputs/data/v2 --shards 480 --samples 250 --workers 64 --seed-start 140000` (about 35 min) | `outputs/data/v2/` | 74 GB |
| v2_bin2 | v2 binned 2 x 2 | as v2 | `scripts/run_v12.sh` (`temalign bin-data`) | `outputs/data/v2_bin2/` | 19 GB |
| v12_bin2 | links to v1_bin2 and v2_bin2 in one folder; v2 shards named `shard_-NNNN` so the last 8 shards (validation) are v1's 152-159 | 100000-259999 | `scripts/run_v12.sh` | `outputs/data/v12_bin2/` | links only |

**Environment with torch:** `pip install -e ".[dl]"` (used here: torch 2.15, CUDA). Without
torch the model tests are skipped.

`provenance.json` in the folder records the config, the commits and the generator settings.

