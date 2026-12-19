# Closed-set physics-only on all dev exact cases (no API calls, dev only)

Candidates: H2Pc, PTCDA, TOAT-Cl-2Br, TOAT, triphenylene (decoy). NCC via match_score at 6.9/7.2/7.6 Å. `es` = v1.0 default (Gasteiger point charges, monopole tip q = -0.05 e), `lj` = LJ only, `dft` = DFT geometry + B3LYP/def2-SVP ESP charges incl. halogen sigma-hole extra points (charge-only, no LJ), same tip. CIs: Clopper-Pearson 95 %.

| molecule | n | top-1 es | top-1 lj | top-1 dft | truth wins ≥2/3 heights, es | truth wins ≥2/3 heights, lj | truth wins ≥2/3 heights, dft | mean margin es | mean margin lj | mean margin dft |
|---|---|---|---|---|---|---|---|---|---|---|
| H2Pc | 12 | 8/12 (35%–90%) | 8/12 (35%–90%) | 8/12 (35%–90%) | 7/12 (28%–85%) | 7/12 (28%–85%) | 7/12 (28%–85%) | +0.073 | +0.085 | +0.073 |
| TOAT | 3 | 1/3 (1%–91%) | 3/3 (29%–100%) | 1/3 (1%–91%) | 3/3 (29%–100%) | 1/3 (1%–91%) | 3/3 (29%–100%) | -0.026 | +0.013 | -0.038 |
| TOAT-Cl-2Br | 12 | 6/12 (21%–79%) | 8/12 (35%–90%) | 4/12 (10%–65%) | 3/12 (6%–57%) | 6/12 (21%–79%) | 3/12 (6%–57%) | -0.012 | +0.022 | -0.021 |
| PTCDA | 1 | 1/1 (2%–100%) | 1/1 (2%–100%) | 1/1 (2%–100%) | 1/1 (2%–100%) | 1/1 (2%–100%) | 1/1 (2%–100%) | +0.153 | +0.153 | +0.131 |
| all | 28 | 16/28 (37%–76%) | 20/28 (51%–87%) | 14/28 (31%–69%) | 14/28 (31%–69%) | 15/28 (34%–72%) | 14/28 (31%–69%) | +0.029 | +0.053 | +0.023 |

Wrong top-1 picks (molecule, mode -> predicted): H2Pc/dft: {'TOAT': np.int64(4)}; H2Pc/es: {'TOAT': np.int64(4)}; H2Pc/lj: {'TOAT': np.int64(4)}; TOAT/dft: {'triphenylene (decoy)': np.int64(2)}; TOAT/es: {'triphenylene (decoy)': np.int64(2)}; TOAT-Cl-2Br/dft: {'TOAT': np.int64(8)}; TOAT-Cl-2Br/es: {'TOAT': np.int64(6)}; TOAT-Cl-2Br/lj: {'triphenylene (decoy)': np.int64(4)}

Margin = truth NCC minus best other candidate (positive = truth first).
