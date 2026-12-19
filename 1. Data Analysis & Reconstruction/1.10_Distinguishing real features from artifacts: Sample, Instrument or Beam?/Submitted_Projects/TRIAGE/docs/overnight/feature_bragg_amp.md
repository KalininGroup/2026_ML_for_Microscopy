# Feature test: Bragg amplitude change (`bragg_amp`), overnight 16-17 Dec

**Result: it helps the GRU clearly and LR-A a little. It does nothing for the rule list, and KNN only swaps errors.**

**What the feature is.** We take the 12 strongest Bragg peaks in each frame's FFT and measure how much their amplitude
pattern changes between frames (rms z-score of the log-amplitude change). The amplitudes stay the same when the stage moves,
because a shift only changes phase. A focus or astigmatism step changes the amplitudes, because the CTF passes each |g|
by a different amount. Papers (via Valency): Barthel & Thust 2010, *Ultramicroscopy* ([PubMed 21111264](https://pubmed.ncbi.nlm.nih.gov/21111264/));
Hytch & Plamann 2001 ([PubMed 11334167](https://pubmed.ncbi.nlm.nih.gov/11334167/)).

**How it was tested.** I added it alone, as one extra input, to each model. Training used the 300 sim cases, settings were picked by sim 5-fold CV,
and each model was scored once on the 30 real dev cases with the official-style scorer. I re-ran every baseline, and all of them matched the protocol numbers.
I tried two versions: **plain** = log(1 + bragg_amp), and **per-specimen** = log bragg_amp as a z-score within its material, using sim statistics.
The pick between them was made on sim CV only.

| Model | Version (picked by sim CV) | Sim CV F1 (base -> new) | Real right | Official-style | Instrument recall | Meaningful? |
|---|---|---|---|---|---|---|
| Rule list | rule "crystal and bragg > T -> instrument" after the drift rule | 0.60 -> 0.60 | 20 -> 20 | 57.9 -> 57.9 | 0.70 -> 0.70 | No. Sim fitting turns the rule off |
| LR-A + kV + dose | per-specimen z | 0.812 -> 0.816 | 23 -> **24** | 78.7 -> **80.7** | 0.40 -> 0.50 | Small. One target case fixed, no new errors |
| KNN V3 + kV + dose | plain | 0.823 -> 0.823 | 23 -> 23 | 78.6 -> 79.7 | 0.40 -> 0.50 | No. 2 fixed, 2 broken |
| **Tiny GRU** | **plain** (9th step feature) | **0.824 -> 0.840** | 23 -> **25** | 78.7 -> **82.6** | 0.40 -> 0.60 | **Yes. Sim CV up, +2 real, no new errors** |

## Which real cases flipped (target: crystal instrument cases called sample, 020, 021, 045 and 067)
- **GRU + plain:** fixed **case-020 (Si)** and **case-045 (Au)**, and broke nothing. Instrument recall went from 4/10 to 6/10.
- **LR-A + per-specimen z:** fixed **case-045 (Au)** and broke nothing. The result is the same at every L2 from 1 to 100.
- **KNN + plain:** fixed 020 (Si) and 067 (Au), but broke 048 (Si instrument -> sample) and 077 (SrTiO3 sample -> instrument). Net zero.
- **Rule list:** none. In the rule list, 020, 045 and 067 are already right through other rules. Only 021 (SrTiO3) is missed, and the
  sim-fitted threshold is too high to catch it.

## Is the GRU gain real or seed luck?
GRU runs vary between seeds, so I re-ran the final 5-seed ensemble with 5 different seed sets at the same CV-chosen settings.
The **baseline averaged 79.5** (23-24/30) and **+ bragg_amp averaged 84.5** (25-27/30). Every seed set did better with the feature.

## What didn't work
- **Rule list:** with T fitted jointly on sim, the best fit always turns the rule off. Forcing it on gives a threshold that never fires on real.
  The feature separates sim crystals poorly (AUC 0.56 plain, 0.63 per-specimen), because sim SrTiO3/Si samples already have large values.
- **LR + plain:** it made things worse (22/30, 70.8; sim CV 0.794). It breaks graphene case-011, because plain values mix materials.
- **KNN + per-specimen z:** sim CV dropped to 0.79. A crystal-only z (0 for non-crystals) reached 24/30 (85.7) on real, but sim CV dropped
  (0.823 -> 0.812), so by protocol it doesn't count. Some of that gain comes from k changing (17 -> 4), not from the feature.
- **GRU + per-specimen z:** it scored best on real (26/30, 89.0) but slightly worse on sim CV (0.821), so it was not picked. I mention it only as a hint.

## Caveats
- 30 real cases: one case moves the score 3-6 points. The GRU result passes the protocol bar (sim CV up and +2 real with no new errors).
  The LR result is just 1 case.
- The feature only carries signal for crystals (Au, Si, SrTiO3). Graphene, protein and MOF values are mostly noise, which is why the
  plain version hurt LR.
- Real Si samples have much lower values than sim Si samples (about 8 vs 17). The simulator probably exaggerates amplitude jitter on crystals.

**Recommendation:** keep `bragg_amp` (plain, per step) in the GRU. Optionally add the per-specimen z column to LR-A. Drop it from the rule list and KNN.

Files: `overnight/feature_bragg_amp/`. That folder has `common.py` (loading and variants), `rule_bragg.py`, `rule_forced.py`, `lr_bragg.py`,
`knn_bragg.py`, `gru_bragg.py` and `gru_seed_check.py`, each with `*_results.txt` / `*_results.json` (predictions per case are in the JSON).
