# E15: independent recomputation of the E12 headline (τ = 2.5 pp)

`scripts/e15_check.py`: plain pandas from the saved fractions; imports nothing from `src/ours` or the E12/E15 scripts. Compared with `results/e15_e12/sweep.csv` (written by `scripts/e15_summary.py`).

| Set | Quantity | Recomputed | sweep.csv | Match |
|---|---|---|---|---|
| main all | wrong_accepts | 0.0000 | 0.0000 | yes |
| main all | coverage | 0.9167 | 0.9167 | yes |
| main all | mae_all_pp | 1.7817 | 1.7817 | yes |
| main all | raw_beam | 3.0833 | 3.0833 | yes |
| main all | slow_scans | 1.0000 | 1.0000 | yes |
| main all | near_misses | 3.0000 | 3.0000 | yes |
| other_fast_bse all | wrong_accepts | 2.0000 | 2.0000 | yes |
| other_fast_bse all | coverage | 0.9143 | 0.9143 | yes |
| other_fast_bse all | mae_all_pp | 3.5543 | 3.5543 | yes |
| other_fast_bse all | n | 35.0000 | 35.0000 | yes |
| other_fast_bse unseen (VEGA3) | wrong_accepts | 1.0000 | 1.0000 | yes |
| other_fast_bse unseen (VEGA3) | coverage | 0.8182 | 0.8182 | yes |
| other_fast_bse unseen (VEGA3) | mae_all_pp | 6.5138 | 6.5138 | yes |
| other_fast_bse unseen (VEGA3) | n | 11.0000 | 11.0000 | yes |
| other_fast_bse seen (PFIB + Zeiss) | wrong_accepts | 1.0000 | 1.0000 | yes |
| other_fast_bse seen (PFIB + Zeiss) | coverage | 0.9583 | 0.9583 | yes |
| other_fast_bse seen (PFIB + Zeiss) | mae_all_pp | 2.1979 | 2.1979 | yes |
| other_fast_bse seen (PFIB + Zeiss) | n | 24.0000 | 24.0000 | yes |

All match: yes.
