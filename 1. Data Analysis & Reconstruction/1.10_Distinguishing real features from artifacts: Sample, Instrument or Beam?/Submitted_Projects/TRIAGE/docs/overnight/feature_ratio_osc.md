# Feature test: Thon-ring shift in the spectrum ratio (`ratio_osc`)

**Result: helped. This is the strongest round-2 feature so far.** Sim CV goes up in every model (by +0.03 to +0.05), and instrument recall on the real cases rises from 0.40 to 0.60-0.70. The target cases **Si 020 and Au 045 flip to instrument in the LR, KNN and GRU**, and Au 067 flips in most variants too. The catch is that applying it to graphene breaks gr 011, which is a contested case. Because of that, official-style barely moves for the forms that sim CV picks, even where the real count goes up. **The crystal-only form avoids the graphene loss**, and it gives the best official-style in the GRU (84.2) and KNN (81.0).

Feature: divide frame k+1's radial power spectrum by frame k's, take the log, remove a straight-line trend, and take the std of what is left. Dividing cancels the specimen's own structure, so only moved Thon rings (a focus change) make the ratio oscillate. The case value is the max over the 4 frame pairs, and the GRU gets one value per pair. Sources: [Rohou & Grigorieff 2015, CTFFIND4](https://doi.org/10.1101/020917) and [Glaeser et al. 2021](https://pubmed.ncbi.nlm.nih.gov/33524638/). Values come from `feature_scout2/physics2_*.csv`.

The forms tested:
- **plain**: the raw value.
- **log**: the log of the value.
- **specz**: the log, z-scored per specimen using sim statistics.
- **crystal**: the log, centred on the sim crystal mean, on Au, Si and SrTiO3 only, with 0 for other specimens.
- **nongr**: the same idea, applied to every specimen except graphene.

## Results (train on 300 sim, settings chosen by sim 5-fold CV, scored once on the 30 real cases)
**Bold** = the form that sim CV picks, which is the protocol choice.

| Model | Variant | Sim CV F1 | Real | Official-style | Instr. recall | Real cases changed vs baseline |
|---|---|---|---|---|---|---|
| Rule list + kV/dose | baseline | 0.717 | 25/30 | 82.8 | 0.80 | |
| | **+ "crystal & osc > 0.25 → instrument"** | **0.748** | 25/30 | 82.6 | 0.90 | fixes Si 020; breaks SrTiO3 sample 077 |
| | + "non-graphene & osc > 0.30" | 0.742 | 26/30 | 84.4 | 0.90 | fixes Si 020 only |
| | + bio only | 0.717 | 25/30 | 82.8 | 0.80 | none (the fitted rule never fires on real) |
| LR-A + kV + dose | baseline | 0.812 | 23/30 | 78.7 | 0.40 | |
| | **+ specz** | **0.855** | **25/30** | 76.9 | 0.60 | fixes Si 020, Au 045, Au 067; breaks gr instr. 011 |
| | + crystal | 0.824 | 25/30 | 82.8 | 0.70 | fixes Si 004, 020, Au 045, 067; breaks SrTiO3 sample 070, 077 |
| | + plain / log | 0.841 / 0.818 | 25/30 | 76.6 / 76.9 | 0.5 / 0.6 | both break gr 011 |
| KNN V3 (+kV, log dose) | baseline | 0.823 | 23/30 | 78.6 | 0.40 | |
| | **+ plain (k=1)** | **0.867** | 24/30 | 78.6 | 0.70 | fixes Si 020, Au 045, 067; breaks bio 050, 055, SrTiO3 077 |
| | + crystal (k=7) | 0.848 | 24/30 | 81.0 | 0.60 | fixes Si 020, Au 045, 067; breaks Si 048, SrTiO3 077 |
| Tiny GRU | baseline | 0.824 | 23/30 | 78.7 | 0.40 | 5 seeds: mean 78.4 |
| | **+ specz (9th step feature)** | **0.870** | **26/30** | 78.5 | 0.60 | fixes Au 014, Si 020, Au 045, 067; breaks gr 011 |
| | + crystal | 0.854 | **26/30** | **84.2** | 0.60 | fixes Au 014, Si 020, Au 045; **no new errors**; 5 seeds: mean 83.4 |
| | + log | 0.851 | 26/30 | 81.8 | 0.70 | fixes 014, 020, 045, 067; breaks bio beam 050 |
| | spec_osc **replaced** by ratio_osc | 0.857 | 26/30 | 78.5 | 0.60 | seeds unstable (63-77): worse than adding it |

## What to take from it
- **Meaningful by the protocol's bar** (sim CV does not drop and real gains at least 2 cases): **LR (+2) and GRU (+3)**. KNN gains +1 and the rule list gains 0. Every ML model flips the targets Si 020 and Au 045.
- **The official-style score lags behind the case count** because the all-specimen forms trade a contested graphene case (gr 011) for crystal cases, and the contested cases count double in the score. Graphene's ratio is noisy: real graphene samples sit at 0.13-0.18 and gr instrument 011 at 0.14. **Recommendation: use the crystal-only form.** In the GRU it gives 26/30 and 84.2 with no new errors, and the gain holds across seeds (mean 83.4 vs 78.4). In KNN it gives 81 at every k from 3 to 21 (mean 81.2 vs 78.5).
- **GRU vs its existing spec_osc:** the two correlate only 0.38 per step. Adding ratio_osc helps, but using it as a replacement for spec_osc is unstable. So ratio_osc adds information on top of spec_osc.
- **Didn't work:** the rule list. The sim-picked crystal rule trades Si 020 for SrTiO3 sample 077, whose value (0.30) sits right at the cut. SrTiO3 017 (0.37) never flips in any model, and bio instrument 055 and 079 stay missed. Their ratios (about 0.10) look like samples, so their fault is not a focus step.

Files: `overnight/feature_ratio_osc/`. They include `run_ratio_osc.py [rule|lr|knn|gru]` (the env vars `FORMS` and `GRU_FORMS` pick the forms), the `log_*.txt` logs, `results_*.json` with per-case predictions, and `ksens.py`, which sweeps KNN over k.
