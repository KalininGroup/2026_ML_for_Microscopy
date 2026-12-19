# Verification scope · Sparse STEM

## Current distribution

The [archive checker](../check_results.py) reads saved CNN evidence. It cannot recreate a fitted detector, raw prediction ledger, historical wall time or confidence interval. The [physical example](example/README.md) separately supplies executable input, reference predictions, target coordinates and an independent check of the three-pixel rule on this one unambiguous drawing.

The current physical reader is independent of the earlier preparation tools. Grouped-image checks verify file stability at read time and keep labels closed until scoring. The separate EMSeek command still requires the exact source files listed in the [archived inventory](core/emseek/source-digests.txt). The [software provenance](core/ORIGIN.json) records the changes to the checks and historical digests. The numerical scoring routines and calibrated thresholds are unchanged.

A clean local copy without the fitting tools reproduced the five prescribed masks for drawing ID 1. With NumPy 2.3.5 and SciPy 1.17.0 the 20% physical input produced 99 direct candidates and 98 after completion. The notebook’s saved cells have been rearranged to present the CNN comparison first. Original execution numbers and output records are preserved. The [launcher](execute_study.py) compares fresh outputs in reading order against the saved values.

## Earlier independent checks

The following tests concern the original software package, before the changes above. They document the test environment and its limits.

Two fresh copies in paths containing spaces ran on Apple silicon macOS 26.7.3 under CPython 3.12.12. Each used a new environment with NumPy 2.3.5, SciPy 1.17.0 and Pillow 13.0.0. The installer used local wheel contents only. A clean home, isolated Python paths and an explicit dependency check excluded inherited scientific packages. All numerical libraries were limited to one thread.

| Check | Result |
|---|---|
| `python -IB run.py verify` | Passed, including five mask fractions, two views, CSV and NumPy packets, malformed inputs, refusal handling, 1,500 rank boundaries and 4,498 tie and boundary cases. |
| `python -IBS run.py gates --inspect-gate 128` | Equality blocks a one-site list. The 15% completion setting has this boundary. The 20% direct and completion gates of 32 and 64 permit a one-site list in principle. The diagnostic changed no threshold. |
| `python -IB run.py demo --out ../stem-demo` | A single analytical example generated its HTML report and a valid 1360 × 676 PNG referenced by a relative link. Reader initialization was timed, with the same positive duration in the run and cost records. |
| `python -IB run.py packet --input ../stem-demo/packet.npy --field-id 1 --fraction 20 --out ../stem-packet.json` | The mask and measured-value digests matched all 209,715 samples. Direct and completed readers listed 99 and 98 candidate sites. |
| `python -IB run.py compile --out ../native` followed by `python -IB run.py verify --library ../native` | The C++17 build passed with Apple clang 21.0.0. On its separate analytical fixture both native outputs exactly matched the corresponding reference scores and pixel values. This fixture produced 132 and 131 candidates. |
| `Study.ipynb` in a third isolated environment with the 41 pins in `requirements-notebook-312.txt` | The runner removed 15 stored outputs in memory and executed all seven code cells in a fresh local IPC kernel. The seven HTML tables, seven text streams and PNG matched the stored outputs byte for byte. |
| `python -IB execute_study.py --out ../rechecked.ipynb` | The supplied launcher also passed independently in a fresh 41-package environment. The output retained all cell text and types. |
| `python -IB science/figures.py --out rebuilt-figures` | In the separate eleven-package plotting environment, the two PNG and SVG pairs matched all four source files byte for byte. |

The three numerical packages alone do not include a notebook kernel. The launcher's missing-`nbformat` message means that the full `requirements-notebook-312.txt` environment is needed.

The core manifest digest was `fe3986b46077a0738703f03e368318e0f5d2760955026eac06088131e98f1e6e`. All counts above are software fixture results. They cannot establish detection accuracy, physical exposure savings or hardware timing. The independent check used no EMSeek images or private weights and performed no model training. This independent check did not test CNN training. Other hardware and operating systems remain unverified.
