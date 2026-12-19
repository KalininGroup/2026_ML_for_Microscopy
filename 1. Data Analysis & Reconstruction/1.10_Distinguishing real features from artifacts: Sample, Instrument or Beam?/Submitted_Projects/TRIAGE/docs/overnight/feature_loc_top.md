# Feature test: locality of change (`loc_top`), overnight 16-17 Dec

**Verdict: the raw feature doesn't help, but a per-material version of it helps a little.** Plain `loc_top` adds nothing to any model. Taken on a log scale and compared with other cases of the same material (`zspec`), it helps the GRU by 2 real cases (25/30, official-style 80.0). That passes the bar we set. It adds 1 case to LR and 1 to KNN, with no real change in score. It doesn't help the rule list. The gain comes from **crystal instrument cases** (Si 020, Au 045), not from the bio cases the brief was aimed at. One bio beam case (050) is lost in LR and in the GRU.

## Results (30 real dev cases; each row adds only loc_top to that model's baseline)
"Picked by sim CV" = the form with the best 5-fold CV score on the 300 sim cases. I chose it without looking at the real cases.

| Model | Variant | Sim CV F1 | Real right | Official-style | Instrument recall |
|---|---|---|---|---|---|
| Rule list | baseline | 0.60 | 20/30 | 57.9 | 0.70 |
| | + loc_top plain (all forms tie on CV) | **0.70** | 20/30 | 54.7 | 0.50 |
| LR-A + kV + dose | baseline | 0.81 | 23/30 | 78.7 | 0.40 |
| | + plain | 0.82 | 21/30 | 69.5 | 0.30 |
| | **+ zspec (picked by sim CV)** | **0.84** | **24/30** | 78.4 | **0.60** |
| KNN V3 | baseline | 0.83 | 23/30 | 78.6 | 0.40 |
| | + plain | 0.83 | 23/30 | 78.6 | 0.40 |
| | + log (picked by sim CV) | 0.84 | 24/30 | 78.3 | 0.60 |
| | + zspec (not picked, CV 0.83) | 0.83 | 26/30 | 85.4 | 0.80 |
| Tiny GRU | baseline | 0.82 | 23/30 | 78.7 | 0.40 |
| | + plain | 0.83 | 23/30 | 76.6 | 0.50 |
| | **+ zspec (picked by sim CV)** | **0.83** | **25/30** | **80.0** | **0.60** |

Feature forms: `plain` = loc_top as is; `log` = log(1+loc_top); `zspec` = log(1+loc_top) as a z-score within the specimen (mean and SD from the sim training cases). I ran the plain form first, as the protocol asks. Plain values differ about 100x between graphene (about 5) and crystals (hundreds), so a single scale mostly measures which material it is.

## Which real cases changed (vs that model's baseline)
- **GRU zspec:** fixed Au-014 (sample), Si-020 (instrument) and Au-045 (instrument). Broke bio-050 (beam -> sample). Single seeds give 72-82, so the gain is fragile.
- **LR zspec:** fixed Si-004 (sample), Si-020 (instrument) and Au-045 (instrument). Broke Au-014 (sample -> instrument) and bio-050 (beam -> sample).
- **KNN log:** fixed Si-020 and Au-067 (instrument). Broke bio-055 (instrument -> beam) and bio-085 (sample -> beam). The zspec form, which sim CV didn't pick, also fixes SrTiO3-021 and bio-079.
- **Rule list:** the fit adds "crystal with low loc_top -> sample" before the contrast rule. It also drops the contrast threshold to 0.005, and that is what flips the graphene cases. Real crystals go the other way from sim (real Au sample 525-1385 vs real Au instrument 341-527), so on balance the rule hurts.
- **Brief's bio targets (055, 079):** not fixed by any form that sim CV picked. Real bio values look perfectly separated (sample 75-89, instrument 140-144, beam 121-268). But instrument sits inside the beam range, so the models use the feature to separate sample from "something changed", not to find instrument faults.

## Does it add anything beyond the hot-pixel/column rules?
Yes, a little. On cases where the detector rule doesn't fire, plain loc_top still separates instrument from sample (sim AUC: crystals 0.74, bio 0.77, graphene 0.71). Every case that flipped to correct had no detector hit, except Au-067 (2 hot pixels, right at the threshold).

## Caveats
- With 30 cases, one case moves the score 3-6 points. Only the GRU result passes our bar for "meaningful" (sim CV doesn't drop and real gains at least 2 cases), and it varies a lot between seeds.
- KNN zspec's 26/30 (85.4) is the best number here, but sim CV preferred the log form. Picking zspec because of the real score would be tuning on the real cases.
- Bio-050 (the beam case with the lowest locality, 121) keeps moving to sample. If we stack loc_top with other features later, watch this case.

Files: `overnight/feature_loc_top/` (`loc_top_static.py` for rule list/LR/KNN, `loc_top_gru.py`, `*_results.json`, `*_predictions.csv`, logs).
