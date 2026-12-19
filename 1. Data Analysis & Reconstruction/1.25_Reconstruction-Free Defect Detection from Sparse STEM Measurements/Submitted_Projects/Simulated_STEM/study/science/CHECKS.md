# Evidence checks · 16 December 2026

The 29 original aggregate tables matched their archived source hashes. A detached directory with an empty home and no project search path reproduced the following from the packaged aggregate files on one arm64 Mac using CPython 3.12.12. The checks used one numerical thread. The verification used released aggregate tables and no individual subject files, imagery, model inference or server.

- [verify.py](verify.py) reconciled 17,401 rate and count identities across the tables with reported truth, calls and matches, all ten displayed EMSeek rows, the five sampling budgets, calibration comparisons, forced-list differences, timing cells and latency controls. It also checked integer feasibility bounds on test values and parsed the supplied SVGs and PNG dimensions.
- [figures.py](figures.py) regenerated both plots at the default resolution. Each PNG and SVG matched the accompanying bytes exactly on this host. Both 2,400 × 1,440 raster outputs were visually inspected. Byte equality on a different environment is unverified.
- The [separate aggregate verifier](../evidence/recovery/verify.py) passed for 26 operating rules, 468 summary rows and 130 paired contrasts. The late study used one calibration bank.

These are arithmetic and software checks. They do not independently verify raw acquisitions, label generation, exact assignment histories, order of disclosure, bootstrap intervals or the physical validity of a decision. Review the [scope of each table](data/README.md) before citing numbers.
