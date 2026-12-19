# Independent software verification · Microscope geometry

The recorded checks used a fresh copy on Apple silicon macOS 26.7.3 with CPython 3.12.12. Start in `study/`, the directory containing [solve.py](solve.py). Separate, newly created environments used the exact package requirements, a clean home, no inherited Python path or system site packages, and one thread per numerical library. The Python package installer used local wheel contents only. Dependency consistency and the installed package set were checked before execution.

| Check | Command from `study/` | Result |
|---|---|---|
| Standard library | `python -IBS verify.py --quick` | Passed. The 53 retained deployment members, launcher identity, accounting tests, class boundaries, geometric examples and refusals matched. |
| Four numerical dependencies | `python -IB verify.py --roundtrip` | Passed. A 102-row manufactured fixture and its unlabelled input produced the same 52 estimates, uncertainties and classes. The unlabelled route returned no target or score. |
| Seventeen solver dependencies | `python -IBS solve.py --help` and `python -IB upstream_check.py` | Passed. The solver options were available. The static check matched 11 selected MLM3 files and eight EDMORE files in the pinned public checkouts. |
| Forty-two notebook dependencies | `python -IB run_notebook.py` | Passed. All nine code cells ran in order in a new local IPC kernel. The checks covered the released 63-column aggregate tables, figure hashes, the adverse example, observability and saved returns. |
| Eleven plotting dependencies | `python -IB science/rebuild.py --output rebuilt-figures` | All six PNG and SVG pairs matched the shipped figures byte for byte. Both independent aggregate checks passed. |

An early launcher returned a Python traceback when only the four numerical libraries were installed. The revised helper refused both that setup and the standard-library-only setup with exit code 2, named `requirements-notebook.txt`, and left no output.

For the manufactured case, the full correction lowered the numerical score from 0.979419 to 0.962669. The updated axial interval missed the manufactured reference. This adverse result is a regression test, with 49 unchanged non-deflector pairs and zero camera calls. It cannot estimate performance on new instruments.

The solver digest was `7e000664a890d9d5fa1829561b7b85ac51baff749b1cac4bb0e746d2de6cdb69`. This independent check used no simulator sessions, instrument records or external services. Earlier metered evidence remains a separate result. Other platforms and live simulator compatibility require their own checks.
