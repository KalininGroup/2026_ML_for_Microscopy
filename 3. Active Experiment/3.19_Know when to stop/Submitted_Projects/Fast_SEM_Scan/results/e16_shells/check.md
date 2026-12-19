# E16: independent recomputation of the headline

`scripts/e16_check.py`: plain pandas from the saved fractions; imports nothing from `src/ours` or the E12/E15/E16 scripts.

| Quantity | Recomputed | Saved | Match |
|---|---|---|---|
| mean fast BSE error, 36 rows (pp) | 2.6622 | 2.6622 | yes |
| Q980_9h_AC_Overview_Nital, three-seed mean signed (pp) | -4.1784 | -4.1784 | yes |
| Q980_9h_AC_Overview_Vilella, three-seed mean signed (pp) | -1.4672 | -1.4672 | yes |
| largest increase of another field's mean error (pp) | 0.5280 | 0.5280 | yes |
| verdict | helped | helped | yes |
| E12 τ 2.5, main all: wrong_accepts | 0.0000 | 0.0000 | yes |
| E12 τ 2.5, main all: coverage | 0.9167 | 0.9167 | yes |
| E12 τ 2.5, main all: mae_all_pp | 1.7123 | 1.7123 | yes |
| E12 τ 2.5, main all: raw_beam | 7.2500 | 7.2500 | yes |
| E12 τ 2.5, main all: slow_scans | 3.0000 | 3.0000 | yes |
| E12 τ 2.5, main all: near_misses | 2.0000 | 2.0000 | yes |
| E12 τ 2.5, other_fast_bse all: wrong_accepts | 2.0000 | 2.0000 | yes |
| E12 τ 2.5, other_fast_bse all: coverage | 0.7429 | 0.7429 | yes |
| E12 τ 2.5, other_fast_bse all: mae_all_pp | 5.2930 | 5.2930 | yes |
| E12 τ 2.5, other_fast_bse all: n | 35.0000 | 35.0000 | yes |
| E12 τ 2.5, other_fast_bse Helios G4 PFIB CXe: wrong_accepts | 0.0000 | 0.0000 | yes |
| E12 τ 2.5, other_fast_bse Helios G4 PFIB CXe: coverage | 0.8333 | 0.8333 | yes |
| E12 τ 2.5, other_fast_bse Helios G4 PFIB CXe: mae_all_pp | 1.4695 | 1.4695 | yes |
| E12 τ 2.5, other_fast_bse Helios G4 PFIB CXe: n | 12.0000 | 12.0000 | yes |
| E12 τ 2.5, other_fast_bse VEGA3 XMH: wrong_accepts | 1.0000 | 1.0000 | yes |
| E12 τ 2.5, other_fast_bse VEGA3 XMH: coverage | 0.7273 | 0.7273 | yes |
| E12 τ 2.5, other_fast_bse VEGA3 XMH: mae_all_pp | 11.3568 | 11.3568 | yes |
| E12 τ 2.5, other_fast_bse VEGA3 XMH: n | 11.0000 | 11.0000 | yes |
| E12 τ 2.5, other_fast_bse Zeiss Gemini: wrong_accepts | 1.0000 | 1.0000 | yes |
| E12 τ 2.5, other_fast_bse Zeiss Gemini: coverage | 0.6667 | 0.6667 | yes |
| E12 τ 2.5, other_fast_bse Zeiss Gemini: mae_all_pp | 3.5581 | 3.5581 | yes |
| E12 τ 2.5, other_fast_bse Zeiss Gemini: n | 12.0000 | 12.0000 | yes |

All match: yes.
