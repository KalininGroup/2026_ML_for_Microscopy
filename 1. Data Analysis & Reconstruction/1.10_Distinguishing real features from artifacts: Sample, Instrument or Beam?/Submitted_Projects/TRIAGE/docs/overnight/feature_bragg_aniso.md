# Feature: astigmatism signature (`bragg_aniso`, and the sector-wise CTF alternative)

**Verdict: it helped one model, the tiny GRU, and only with the alternative definition.** The GRU with a per-step sector-wise CTF astigmatism change (`ast`) went from 23/30 to 25-27/30 on real dev (official-style 78.7 -> 84-91, depending on the seed set). Its sim CV also rose a little (0.824 -> 0.834). This passes the protocol's "meaningful" bar. The brief's main definition (`bragg_aniso`, the spread between equivalent Bragg peaks) did not reliably help any model. The rule list, LR A + kV + dose and KNN V3 + kV + dose show no meaningful gain from either definition.

## What was tested (each one alone, on top of each model's own baseline)
- `aniso`: plain `bragg_aniso` (log1p). `aniso_rel`: log1p, then z-scored within each specimen using sim stats. This removes the lattice-strength scale, since SrTiO3 values are about 10x those of Au.
- `ast`: sector-wise CTF astigmatism change (`astig_proto.py` ast_chg; for the GRU, |astig vector(k) - astig vector(k-1)| per frame pair, in `feature_bragg_aniso/ast_steps.csv`). `ast_rel`: the same, z-scored within each specimen.
- Settings were picked by sim 5-fold CV only. Each variant was scored once on the 30 real dev cases. Baselines were re-run and match the published numbers.

## Results (real dev /30, official-style, sim CV macro-F1)

| Model | Baseline | + aniso | + aniso_rel | + ast | + ast_rel |
|---|---|---|---|---|---|
| Rule list (rule after drift) | 20, 57.9, .599 | sim never uses the rule (no change) | same | same | same |
| Rule list, crystal-only rule | 20, 57.9, .599 | not used | 20, 57.9, .594 | 21, 59.5, .602 | 20, 57.9, .583 |
| LR A + kV + dose | 23, 78.7, .812 | 22, 73.5, .811 | 23, 78.6, .805 | 25, 79.2, **.783** | 24, 81.6, .802 |
| KNN V3 + kV + dose | 23, 78.6, .823 | 22, 74.2, .824 | 24, 81.3, **.777** | 21, 72.8, .816 | 22, 74.7, .815 |
| **Tiny GRU** | 23, 78.7, .824 | 23, 73.0, .824 | 25, 84.6, .821 | **25, 86.9, .834** | 25, 83.9, .821 |

**GRU seed check** (the final model is re-trained with 2 other sets of 5 seeds; CV settings unchanged):
- Baseline: 23/30 every time (78.7).
- `+ast`: 25, 27, 26/30 (86.9, 90.7, 84.2).
- `+aniso_rel`: 25, 25, 27/30 (84.6, 84.4, 95.0).
- `+ast_rel`: 25, 25, 24/30.

Instrument recall goes from 0.40 to 0.50-0.70 with `+ast`. Sample recall rises to 1.00 and beam stays at 1.00.

## Which real cases flipped (GRU + ast, all 3 seed sets agree unless noted)
- **Fixed:** 045 Au instrument, 079 bio instrument, 014 Au sample (was a false instrument). Also fixed in 2 of 3 seed sets: 067 Au instrument and 055 bio instrument.
- **Broken:** 011 graphene instrument, now called sample (all 3 seed sets). 017 SrTiO3 instrument broke in 1 of 3.
- The brief's target cases, SrTiO3 017/021, were **not** fixed by any GRU variant: 021 stays wrong and 017 sometimes breaks. The gain comes from Au and bio astigmatism cases, not SrTiO3.

## Didn't work
- **Rule list:** the fitted thresholds never switch the rule on when it applies to every specimen. A crystal-only rule with `ast` fixes SrTiO3 021 (+1 case, sim CV flat). That is too small to count.
- **LR:** `ast` gains +2 real cases but sim CV drops by 0.03, so it fails the bar. `ast_rel` gains +1, and both break bio 085.
- **KNN:** `aniso_rel` gains +1 (fixes SrTiO3 021) but sim CV drops by 0.05. The other variants lose cases.
- **Plain `bragg_aniso`** makes every model slightly worse on real (-1 case) or leaves it unchanged. On sim it carries almost no signal (AUC 0.54).

## Notes for using it
- Before the GRU + `ast` model can predict the 60 real test cases, it needs the per-step column. I computed it for those cases as well, so `ast_steps.csv` covers sim, real and test.
- Run: `python gru_aniso.py ast [seed_offset]`. Scripts, JSON results and logs are in `overnight/feature_bragg_aniso/`. The rule list takes `python rule_aniso.py cry ast`.
- Caveat: 30 cases, and the GRU's sim CV gain (+0.01) is within seed noise. The real gain held up across 3 seed sets, though. It is worth re-checking when stacked with other winners.
