# cascade-hunters-nfm

Infers (theta, eps, w0/w1) of magic-angle graphene from STM cascade maps: CNN features, then a conditional Normalizing Flow Map, then a posterior. Real samples are placed with a QMC solver that includes strain. The repository becomes public: the hackathon requires code that reproduces the submission.

Skills: `cascade-task` (rules, scoring, data pitfalls), `nfm-d` (flow maths and checks), `qmc-solver` (strained cascades: conventions, accuracy), `spark-train` (long jobs, uv environment).

## Before calling a change finished

    uv run ruff check --fix && uv run ruff format
    uv run pytest

## Responsibilities

- Data code (physics, axes, simulation) and model code (networks, flow maths) do not import each other. They meet only in training and inference, as tensors: map, mask, label.
- The solver imports data code only for the official model parameters. Nothing in the package imports the solver: `analysis/run_qmc.py` runs it and stores the cascades.
- `cascade_hunters` is the reference for loaders, forward model and scorer. Import it; never copy or re-implement it.
- Only `[tool.uv.sources]` in `pyproject.toml` says where the official repositories are, and only `data/__init__.py` says which dataset revision is used. No file contains an absolute path. `tests/test_repository.py` checks this.
- Every default value lives in one config class. Other modules receive values and define no defaults of their own.
- Analysis stays out of the package: one script per figure in `analysis/`.
- `README.ja.md` is the Japanese translation of `README.md`. Change both together.

## Readable code

- No comments and no docstrings; `tests/test_repository.py` checks this. Names carry the meaning and the unit (`splitting_mev`), and a small named function replaces an explanation.
- A reason that the code cannot show goes into the README (how it works) or into a skill (measurements, workarounds).
- One idea per line and full words as names. The only short forms are the project's own terms: `nfm`, `nll`, `didv`, `eps`, `w0w1`, `ipt`, `qmc`.
- One module, one responsibility. Split it when describing it needs an "and", or when it passes about 200 lines.

## Lean code

- Write what the current step needs: no unused options, no wrappers around a single call, no fallback paths.
- Replace instead of accumulating: delete the old version in the same change. No `_v2`.
- Test what fails silently: invertibility, log-determinants, axis handling, submission format.
- Let errors surface: no broad `except`.
