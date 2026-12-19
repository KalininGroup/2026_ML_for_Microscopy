# Evidence for task 1.4 (public-safe, simulation only)

| Claim | Value | Where it is checked |
|---|---|---|
| True molecule ranked first (simulated) | 11 of 12, exact 95 % interval 62 to 100 % | `replay.py` from `data/rows.csv` |
| Of these, credible fit (misfit < 0.85) | 10 of 12 | `replay.py` |
| Poor fit that still ranked first | case 5, misfit 1.867 | `replay.py` |
| Miss | case 2: true molecule never simulated; wrong molecule fitted with misfit 0.24 | `replay.py` |
| Controls | chance 1.23 expected first ranks; energy alone 1 of 12; picture alone 10 of 12 | `replay.py` |
| Cases with only two possible structures | 2 (cases 5 and 8) | `replay.py` |

Source: the saved per-molecule JSON results and `check_results.py` of the simulation release (SHA256SUMS verified there when this bundle was built). Upstream digests of two source files (the release's `SHA256SUMS.txt` lists all):
- `results/structures_allowed.json`  2d77ab1deea97b2c719d2f8ef3e5f40f07a9f62280e2c51ebfdca46346869172
- `results/simulated/run.log`  16921ef71fdeb97d87e647e7b84ce2106605d38f978d822fd7e8390116ae91e5

Not claimed: accuracy on real scans, calibrated confidence, or general performance. Test scans and fits share one simulator family. Not evidence for the paper: earlier stack-retrieval baselines and skeleton-given development comparisons.
