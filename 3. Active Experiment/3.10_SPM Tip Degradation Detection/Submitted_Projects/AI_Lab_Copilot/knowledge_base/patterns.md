# Patterns

Updated: 2026-12-15

## Conventions
- Shared state travels through git only: `knowledge_base/`, `.claude/skills/`,
  later `environment.yml`. See [setup plan](plans/2026-12-11-project-setup.md).
- Python: conda env `microhack`, Python 3.12, from `environment.yml` in the root (created on PC 1 2026-12-11).
  Interpreter path is per machine, kept in untracked `CLAUDE.local.md`.
- Sample data stays outside this repo: each PC keeps a clone of https://github.com/pycroscopy/DTMicroscope
  (commit `17245ba`) in an `_ext` folder on a data drive. The clone path is per machine: in `CLAUDE.local.md`,
  and in the `_candidates` list of `scratches/DTM_Test.ipynb` (PC 2 added 2026-12-14).
- Auburn 3.10 emulator (1.68 GB zip) also stays outside the repo. `scripts/auburn_fast.py` and the tour notebook
  look in `../HackathonNSF_ext/auburn/src` (PC 1 layout) unless the env var `AUBURN_ROOT` names the extracted
  folder. PC 2 sets `AUBURN_ROOT` as a user environment variable (2026-12-15); the path is in its `CLAUDE.local.md`.

## Evidence
None recorded.
