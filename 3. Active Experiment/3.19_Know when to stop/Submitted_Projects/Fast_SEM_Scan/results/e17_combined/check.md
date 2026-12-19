# E17: independent recomputation of the verdict and the headline

`scripts/e17_check.py`: plain pandas from the saved fractions; imports nothing from `src/ours` or the E12/E15/E16/E17 pipeline (the rule is `rule()` of `scripts/e16_check.py`, read from its source).

| Quantity | Recomputed | Saved | Match |
|---|---|---|---|
| rows: fast BSE, slow BSE (36 each) | 36, 36 | 36, 36 | yes |
| mean fast BSE error, 36 rows (pp) | 2.0872 | 2.0872 | yes |
| mean slow BSE error, 36 rows (pp) | 1.3159 | 1.3159 | yes |
| wrong accepts, 12 fields, τ 2.5 | 0.0000 | 0.0000 | yes |
| wrong accepts, VEGA3 fast BSE, τ 2.5 | 1.0000 | 1.0000 | yes |
| verdict | better than both, not safe to recommend | better than both, not safe to recommend | yes |
| E12 τ 2.5, main all: wrong_accepts | 0.0000 | 0.0000 | yes |
| E12 τ 2.5, main all: coverage | 0.9167 | 0.9167 | yes |
| E12 τ 2.5, main all: mae_all_pp | 1.7318 | 1.7318 | yes |
| E12 τ 2.5, main all: raw_beam | 5.1667 | 5.1667 | yes |
| E12 τ 2.5, main all: slow_scans | 2.0000 | 2.0000 | yes |
| E12 τ 2.5, main all: near_misses | 2.0000 | 2.0000 | yes |
| E12 τ 2.5, other_fast_bse all: wrong_accepts | 3.0000 | 3.0000 | yes |
| E12 τ 2.5, other_fast_bse all: coverage | 0.9429 | 0.9429 | yes |
| E12 τ 2.5, other_fast_bse all: mae_all_pp | 3.6995 | 3.6995 | yes |
| E12 τ 2.5, other_fast_bse all: n | 35.0000 | 35.0000 | yes |
| E12 τ 2.5, other_fast_bse Helios G4 PFIB CXe: wrong_accepts | 1.0000 | 1.0000 | yes |
| E12 τ 2.5, other_fast_bse Helios G4 PFIB CXe: coverage | 1.0000 | 1.0000 | yes |
| E12 τ 2.5, other_fast_bse Helios G4 PFIB CXe: mae_all_pp | 1.7990 | 1.7990 | yes |
| E12 τ 2.5, other_fast_bse Helios G4 PFIB CXe: n | 12.0000 | 12.0000 | yes |
| E12 τ 2.5, other_fast_bse VEGA3 XMH: wrong_accepts | 1.0000 | 1.0000 | yes |
| E12 τ 2.5, other_fast_bse VEGA3 XMH: coverage | 0.8182 | 0.8182 | yes |
| E12 τ 2.5, other_fast_bse VEGA3 XMH: mae_all_pp | 6.6860 | 6.6860 | yes |
| E12 τ 2.5, other_fast_bse VEGA3 XMH: n | 11.0000 | 11.0000 | yes |
| E12 τ 2.5, other_fast_bse Zeiss Gemini: wrong_accepts | 1.0000 | 1.0000 | yes |
| E12 τ 2.5, other_fast_bse Zeiss Gemini: coverage | 1.0000 | 1.0000 | yes |
| E12 τ 2.5, other_fast_bse Zeiss Gemini: mae_all_pp | 2.8625 | 2.8625 | yes |
| E12 τ 2.5, other_fast_bse Zeiss Gemini: n | 12.0000 | 12.0000 | yes |
| file 190, τ 2.5: accepted | False | False | yes |
| file 190, τ 2.5: signed error (pp) | 31.5923 | 31.5923 | yes |

All match: yes.
