# Feature test: lattice phase residual (`phase_resid`), overnight 16-17 Dec

**Result: it helped, clearly for the LR and somewhat for the others.** LR A + kV + dose goes from **23/30 (official-style 78.7) to 28/30 (92.4)** when the residual is scaled per material. Sim CV rises too (0.81 → 0.85), so this is not a lucky real-only gain. It is the first feature that fixes the crystal instrument cases.

**What it is:** after undoing the logged stage move and the best rigid shift, the 12 Bragg-peak phases should all line up. A focus or astigmatism change shifts each peak's phase differently, so it leaves a residual that a pure movement can't. This is geometric phase analysis (Hytch, Snoeck & Kilaas 1998; Rouviere & Sarigiannidou 2005; Hytch & Plamann 2001).

**Versions tried (picked on sim only):** plain value, log, and "per material" = the value divided by the median of the simulated *sample* cases of the same material. The per-material version is needed because SrTiO3 samples already have high residuals (~36).

## Results (each model = its baseline + this one feature, nothing stacked)

| Model | Version (best by sim CV) | Sim CV F1 | Real right | Official-style | Instrument recall |
|---|---|---|---|---|---|
| Rule list (baseline) | – | 0.618 (train fit) | 20/30 | 57.9 | 0.7 |
| Rule list + "residual > T → instrument" | plain, T = 52 | 0.621 | 21/30 | 59.5 | 0.8 |
| **LR A + kV + dose (baseline)** | – | 0.812 | 23/30 | 78.7 | 0.4 |
| **LR + residual** | **per material** | **0.853** | **28/30** | **92.4** | **0.8** |
| KNN V3 (baseline) | – | 0.823 | 23/30 | 78.6 | 0.4 |
| KNN V3 + residual | log | 0.854 | 24/30 | 81.0 | 0.6 |
| Tiny GRU (baseline) | – | 0.824 | 23/30 | 78.7 | 0.4 |
| GRU + residual per frame pair | 3-way tie on sim CV (0.867) | 0.867 | 24-27/30 | 74.5 / 80.7 / 90.7 | 0.4-0.7 |

## Which real cases changed (LR, the meaningful one)
- **Fixed (5):** Si case-020, Au case-045, Au case-067 (crystal instrument faults, the brief's targets), bio case-079 (instrument), Si case-004 (sample that was called instrument).
- **New errors:** none.
- **Still wrong (2):** SrTiO3 case-021 (residual 64, only 1.75 times the usual SrTiO3 sample), bio case-055 (residual tiny, 0.74).
- Real macro-F1 95% bootstrap range moves from 0.59-0.89 to 0.82-1.00.

## Robustness checks (LR)
- Real result is 28/30 for every penalty from 0.01 to 3, and stays 28/30 for all penalties with the log per-material version.
- Sim CV gain holds with 3 other fold splits (0.86-0.87 vs 0.81-0.83 before).
- Plain value (not scaled per material) gives only 23/30, and log 26/30. The per-material scaling is the key step.

## What didn't work as well
- **Rule list:** one extra threshold barely helps (+1 case, 021). The scaled rule fits sim slightly better but flips nothing on real. The rule list already catches 020/045/067 via other rules.
- **KNN:** +1 case (067), with sim CV up by 0.03. Real-world gain is small.
- **GRU:** sim CV can't choose between plain, per-material and log per-material (all tied at 0.867), yet real ranges from 74.5 to 90.7. The log per-material version gets 27/30 (all 5 seeds score 87-95), but we couldn't have picked it fairly on sim. Treat the GRU gain as "probably positive, unproven".

## Caveat
The per-material reference uses the simulated sample median for each material. The hidden test set uses the same 6 materials, so this carries over. If a new material appeared, it would need its own reference.

Files: `overnight/feature_phase_resid/` (`pr_feat.py` feature versions, `rule_list_pr.py`, `lr_pr.py`, `lr_check.py`, `knn_pr.py`, `gru_pr.py`, and a `*_results.txt` for each).
