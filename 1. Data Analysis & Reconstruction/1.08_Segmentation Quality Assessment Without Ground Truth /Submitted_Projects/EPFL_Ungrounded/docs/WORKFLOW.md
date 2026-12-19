# Workflow cheat-sheet

## 0. One-time setup (each laptop)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # installs uv, no root needed
git clone git@github.com:<you>/hackathon3.git && cd hackathon3
uv sync                                                # creates .venv with the exact locked versions
uv run pre-commit install                              # size and merge-conflict checks on commit
uv run nbstripout --install                            # strips notebook outputs from commits, keeps them locally
git config filter.nbstripout.extrakeys "metadata.kernelspec metadata.language_info"   # ignore kernel names editors rewrite
cp CLAUDE.local.md.example CLAUDE.local.md             # set HACK_USER=max or sam
```
Creating the repo (max, once): `git init -b main`, make the first commit, create an empty **private** repo on github.com,
then `git remote add origin … && git push -u origin main`, and add Sam as a collaborator.

### uv in 30 seconds (for people coming from conda)
| conda | uv |
|---|---|
| `conda create -n x python=3.12` + `conda activate x` | `uv sync` (reads pyproject.toml and makes `.venv/`) |
| `conda install pkg` | `uv add pkg` (updates pyproject.toml **and** uv.lock) |
| `python script.py` | `uv run python script.py` (no activation needed) |
| `jupyter lab` | `uv run jupyter lab` |
| environment.yml drift | `uv.lock` pins everything, so both laptops get an identical env |
If one of you insists on conda, create the env and run `pip install -e .` inside it. The package is the same either way.

## 1. Parallel work model
```
            GitHub main  (always runs)
              ▲   ▲
   max/T003 ──┘   └── sam/T004           one branch per task, lives for 1–2 h
   (worktree ../Hackathon3-T003)        one worktree per Claude session
```
- **Several Claude sessions on one laptop** → each gets its own worktree:
  `git worktree add ../Hackathon3-T005 -b max/T005-dwell origin/main`, then `cd` there and run `claude`.
  Clean up afterwards with `git worktree remove ../Hackathon3-T005`.
  Data is shared through `DATA_DIR` (set it in your shell rc: `export DATA_DIR=~/Documents/Hackathon3/data`),
  so worktrees don't need their own copy.
- **Slash commands** (in `.claude/commands/`): `/claim T005`, `/sync`, `/board`, `/handoff`.
- **Merging:** `git fetch && git rebase origin/main && git push`, then open a PR, or fast-forward main if it's trivial.
  Merge at least every 2 h. Long-lived branches are what cause conflicts.

## 2. What prevents mix-ups
| Risk | Guard |
|---|---|
| two people edit the same file | ownership by directory (CLAUDE.md), one area each |
| shared task board conflicts | one file per task in `tasks/`, with odd/even ids per person |
| notebooks conflict | personal `notebooks/<me>/`, outputs stripped, `.py` paired twin |
| interfaces drift | `CONTRACTS.md`, changed only after a chat |
| Claude forgets context across sessions | `notes/<me>.md` handoff + `/handoff` + area `CLAUDE.md` |
| two Claudes in one folder | one worktree per session, checked at session start |
| env drift | `uv.lock` |
| big files in git | `.gitignore` + pre-commit `check-added-large-files` |

## 3. Data download (run from repo root)
```bash
mkdir -p data/s1_cryoet data/s1_placenta data/s1_fibsem
Z=https://zenodo.org/records
for f in data.zip data.csv labels.csv key.csv data_preview.png; do wget -c -P data/s1_fibsem "$Z/24786597/files/$f?download=1" -O data/s1_fibsem/$f; done
wget -c "$Z/24830753/files/CryoET_Synaptic_Vesicle.zip?download=1"         -O data/s1_cryoet/CryoET_Synaptic_Vesicle.zip    # 3.4 GB
wget -c "$Z/24831145/files/dataset.zip?download=1"                         -O data/s1_placenta/dataset.zip                  # 9.4 GB
(cd data/s1_fibsem   && unzip -q data.zip -x '__MACOSX/*' '*.DS_Store')
(cd data/s1_cryoet   && unzip -q CryoET_Synaptic_Vesicle.zip)
(cd data/s1_placenta && unzip -q dataset.zip)
```
The expected layout matches `src/hack/common/paths.py`.
