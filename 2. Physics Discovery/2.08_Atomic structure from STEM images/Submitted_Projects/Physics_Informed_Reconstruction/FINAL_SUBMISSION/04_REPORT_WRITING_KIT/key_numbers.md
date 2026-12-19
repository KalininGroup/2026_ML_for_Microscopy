# Numbers you may quote (copy exactly; keep the qualifiers)

## Official test, 352 samples: one local evaluation, NOT formally authorised (organisers have not replied about access)
| Quantity | Value | Denominator |
|---|---|---|
| Valid predictions | 352 | 352 |
| Strict hits (Cartesian RMSD < 0.1 Å, matched) | **160 (45.5 %)** | 352 |
| JARVIS StructureMatcher matched | 343 (97.4 %) | 352 |
| JARVIS StructureMatcher normalised RMS, mean | **0.0389 (dimensionless)** | 343 matched |
| Cartesian RMSD mean / median / atom-pooled | 0.173 / 0.115 / 0.297 Å | 343 registered |
| In-plane xy vs out-of-plane z error (mean) | 0.038 vs 0.153 Å | 343 registered |
| Lattice MAE a / b / c | 0.186 / 0.216 / 0.244 Å | 352 |
| RMSD > 0.5 Å / > 1 Å / unregistered | 22 / 5 / 9 | 343 / 343 / 352 |

## Internal Validation, 473 samples (formula-grouped; reused in development, so NOT independent)
| Method | Mean Cartesian RMSD (registered) | Strict hits /473 |
|---|---|---|
| B3 | 0.510 Å (458) | 130 |
| B3 + H3 | 0.435 Å (458) | 200 |
| B3 + H3 + LightGBM 2209 (final) | 0.185 Å (462) | 231 |
| ORACLE Top-10 (uses truth) | 0.144 Å (467) | 261 |

- Paired reduction, 457 common samples: 0.436 → 0.186 Å = **−57.3 %**.
- H3: c MAE 0.615 → 0.253 Å.
- Lattice top-1: B0 75.05 % → B3 97.25 %.

## Dataset (Training 3155)
- 61 elements; 2–12 atoms per cell (mean 5.11).
- 12,317 projected columns, of which 1,936 are mixed-element columns (in 1,011 cells).
- 38 columns hold 5 atoms.

## Failure analysis (31 non-random worst cases; post-test diagnostic labels)
- generation failures 26; selection 2; evaluator correspondence 3;
- projection-degenerate 14; information present 12; inconclusive 3; no image frame 2;
- ORACLE strict-hit candidate in pool: 4/31.

## Model
- LightGBM LambdaRank: 400 trees × 15 leaves, 55 features, about 22,089 training rows (2209 Training images × Top-10).
- H3: ExtraTrees with 75 trees.
- Template library: 306 templates.
