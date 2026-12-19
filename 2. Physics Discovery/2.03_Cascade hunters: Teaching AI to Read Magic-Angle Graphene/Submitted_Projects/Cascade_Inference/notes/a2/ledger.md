# Complete Experiment Ledger — A2

Every attempted computational job in this assignment (including 1 failed CLI import-path attempt, 3 non-runner training/diagnostic jobs, and all 9 canonical tuning looks).

| # | Run ID | Kind / Split | Target / Mode | Git SHA | Status | Wall (s) | Key Outcome | Ledger File |
|---:|---|---|---|---|---|---:|---|---|
| 1 | `ad384320c8b345fe85137de27a125f2a` | Non-runner (`train 0..11`) | `fit.py --mode parity` | `a4d1025e` | **failed** | <1.0 | `ModuleNotFoundError: evaluation` (fixed in `e9ea5f4b`) | [ad384320...md](ad384320c8b345fe85137de27a125f2a.md) |
| 2 | `e50e060483464829a1b9e9df94420061` | Non-runner (`train 0..11`) | `fit.py --mode parity` | `e9ea5f4b` | complete | 4.72 | 12/12 exact parity (`0` mismatches); ~35.7 ms gen, 5.8 ms score | [e50e0604...md](e50e060483464829a1b9e9df94420061.md) |
| 3 | `a64fb4df82064b1fb4b32b02b622c7fd` | Non-runner (`train 0..479`) | `fit.py --mode fit` | `e9ea5f4b` | complete | 25.28 | `beta_lin=55.7689`, `beta_prof=38.3278`, `p_ref=0.90625`, 480/480 parity | [a64fb4df...md](a64fb4df82064b1fb4b32b02b622c7fd.md) |
| 4 | `ffc969f17432455ab24ece45750d55a1` | Non-runner (`train 480..719`) | `diagnostics.py` (reserved) | `fcc01b65` | complete | 15.67 | Oracle K=5 96.3%; `window5` +1.87 pp `[-1.04,+5.00]`; Brier -0.0221 | [ffc969f1...md](ffc969f17432455ab24ece45750d55a1.md) |
| 5 | `20261217T084414Z-44ddd7a0f46e421188e54c8269a2ab84` | Canonical `tune` (Look 1/9) | `baseline/official` | `ae02e0cf` | complete | 9.20 | $S=0.8250$ (+0.00 pp), exact 45/60 | [20261217T084414Z-44d...md](20261217T084414Z-44ddd7a0f46e421188e54c8269a2ab84.md) |
| 6 | `20261217T084438Z-e04f418d851a4b3d862a26645ec04f0f` | Canonical `tune` (Look 2/9) | `a2/window5` | `ae02e0cf` | complete | 9.26 | $S=0.8500$ (+2.50 pp), exact 37/60 | [20261217T084438Z-e04...md](20261217T084438Z-e04f418d851a4b3d862a26645ec04f0f.md) |
| 7 | `20261217T084459Z-32025b3f949f48fea1edb88236c76d1f` | Canonical `tune` (Look 3/9) | `a2/uniform5` | `ae02e0cf` | complete | 9.19 | $S=0.6833$ (-14.17 pp), exact 6/60 | [20261217T084459Z-320...md](20261217T084459Z-32025b3f949f48fea1edb88236c76d1f.md) |
| 8 | `20261217T084511Z-06add6de9a874b9fa4423b84ee9827df` | Canonical `tune` (Look 4/9) | `a2/proportional5` | `ae02e0cf` | complete | 9.18 | $S=0.6833$ (-14.17 pp), exact 0/60 | [20261217T084511Z-06a...md](20261217T084511Z-06add6de9a874b9fa4423b84ee9827df.md) |
| 9 | `20261217T084523Z-b385bf5788624e08ad0e8e6f919992a1` | Canonical `tune` (Look 5/9) | `a2/vote5` | `ae02e0cf` | complete | 10.96 | $S=0.8250$ (+0.00 pp), exact 1/60 | [20261217T084523Z-b38...md](20261217T084523Z-b385bf5788624e08ad0e8e6f919992a1.md) |
| 10 | `20261217T084538Z-0a78983506c24d929b1657690801809b` | Canonical `tune` (Look 6/9) | `a2/window2` | `ae02e0cf` | complete | 10.06 | $S=0.8500$ (+2.50 pp), exact 46/60 | [20261217T084538Z-0a7...md](20261217T084538Z-0a78983506c24d929b1657690801809b.md) |
| 11 | `20261217T084551Z-2af643bc00d946389fe8bf06f00f6eea` | Canonical `tune` (Look 7/9) | `a2/window3` | `ae02e0cf` | complete | 10.38 | $S=0.8500$ (+2.50 pp), exact 45/60 | [20261217T084551Z-2af...md](20261217T084551Z-2af643bc00d946389fe8bf06f00f6eea.md) |
| 12 | `20261217T084605Z-d322ee2d0eee4533bea395f7bd759618` | Canonical `tune` (Look 8/9) | `a2/window86` | `ae02e0cf` | complete | 10.42 | $S=0.8500$ (+2.50 pp), exact 22/60 | [20261217T084605Z-d32...md](20261217T084605Z-d322ee2d0eee4533bea395f7bd759618.md) |
| 13 | `20261217T084620Z-c9d9126611854140b375b472f1e52885` | Canonical `tune` (Look 9/9) | `a2/profile5` | `ae02e0cf` | complete | 11.34 | $S=0.8500$ (+2.50 pp), exact 37/60 | [20261217T084620Z-c9d...md](20261217T084620Z-c9d9126611854140b375b472f1e52885.md) |

**Tuning compute total:** 90.0 s across 9 looks. **Training/diagnostics total:** 45.7 s. **Unit & protocol tests:** ~100 s. **Cumulative session compute:** < 4.5 minutes (well under the 45-minute budget).
