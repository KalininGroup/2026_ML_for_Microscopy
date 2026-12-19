# Closed-set physics-only on all dev exact cases (no API calls, dev only)

Candidates: H2Pc, PTCDA, TOAT-Cl-2Br, TOAT, triphenylene (decoy). NCC via match_score at 6.9/7.2/7.6 Å. `es` = v1.0 default (Gasteiger point charges, monopole tip q = -0.05 e), `lj` = LJ only. CIs: Clopper-Pearson 95 %.

| molecule | n | top-1 es | top-1 lj | truth wins ≥2/3 heights, es | ≥2/3, lj | mean margin es | mean margin lj |
|---|---|---|---|---|---|---|---|
| H2Pc | 12 | 8/12 (35%–90%) | 8/12 (35%–90%) | 7/12 (28%–85%) | 7/12 (28%–85%) | +0.073 | +0.085 |
| TOAT | 3 | 1/3 (1%–91%) | 3/3 (29%–100%) | 3/3 (29%–100%) | 1/3 (1%–91%) | -0.026 | +0.013 |
| TOAT-Cl-2Br | 12 | 6/12 (21%–79%) | 8/12 (35%–90%) | 3/12 (6%–57%) | 6/12 (21%–79%) | -0.012 | +0.022 |
| PTCDA | 1 | 1/1 (2%–100%) | 1/1 (2%–100%) | 1/1 (2%–100%) | 1/1 (2%–100%) | +0.153 | +0.153 |
| all | 28 | 16/28 (37%–76%) | 20/28 (51%–87%) | 14/28 (31%–69%) | 15/28 (34%–72%) | +0.029 | +0.053 |

Wrong top-1 picks (molecule, mode -> predicted): H2Pc/es: {'TOAT': np.int64(4)}; H2Pc/lj: {'TOAT': np.int64(4)}; TOAT/es: {'triphenylene (decoy)': np.int64(2)}; TOAT-Cl-2Br/es: {'TOAT': np.int64(6)}; TOAT-Cl-2Br/lj: {'triphenylene (decoy)': np.int64(4)}

Margin = truth NCC minus best other candidate (positive = truth first).
