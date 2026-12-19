# Feature: dose-calibrated fading (`dose_fade`), tested alone

**Result: it didn't help the three models that already use kV and dose. It only helped the rule list, which has no dose rule.** On real bio cases the feature tracks log dose almost exactly (correlation 0.97), so it mostly repeats the dose information those models already have.

**What it measures:** radiation damage wipes out fine detail first. Grant & Grigorieff (2015, eLife) measured how much dose each level of detail survives: Ne(q) = 0.245 q^-1.665 + 2.81 e/Å². For each case we compare how much the fine-detail power fell, relative to the coarse-detail power, with how much that law says it should fall at this case's dose. `dose_fade` is the slope of that comparison. Because the predicted fall grows with dose, dividing by it builds the dose into the number.

## Results (trained on 300 sim cases, settings picked by sim 5-fold CV, scored once on 30 real dev cases)

| Model | Baseline (sim CV / real / official) | + dose_fade, plain | + dose_fade, signed-log* | Meaningful? |
|---|---|---|---|---|
| Rule list (no kV/dose) | 0.618 / 20/30 / 57.9 | **0.693 / 22/30 / 69.2** | same as plain | **Yes**, by the protocol |
| LR-A + kV + dose | 0.812 / 23/30 / 78.7 | 0.815 / 22/30 / 70.8 | 0.809 / 23/30 / 78.7 | No |
| KNN V3 + kV + dose | 0.823 / 23/30 / 78.6 | 0.811 / 21/30 / 73.2 | 0.816 / 23/30 / 81.0 | No (sim CV drops) |
| Tiny GRU (per-step, 9th feature) | 0.824 / 23/30 / 78.7 | 0.838 / 23/30 / 76.6 | 0.840 / 23/30 / 78.7 | No (real unchanged) |

\*Signed-log = sign(v)·log(1 + |v|/0.05). It squashes the long tail of the values and was chosen on sim data only.
Baselines were re-run in this thread and match the earlier numbers exactly.

## Details
- **Rule list:** the brief's spot (after the contrast-change rule: "fades as dose predicts → beam") changes nothing. The fitted step-share threshold is switched off (J = 1.01), so every remaining non-crystal case already goes to beam. The rule that works sits just before the final "→ beam" default: **a non-crystal case with dose_fade < −1.01 → sample.** It fixes the 2 bio samples (case-031, case-085). Two bio instrument cases (055, 079) move from beam to sample, which is still wrong. Recall for sample, instrument and beam: 0.70 / 0.70 / 0.80. Control check: a plain-dose rule in the same spot does worse (log dose: 18/30, 55.0; dose z-score: 19/30, 67.2), because it also turns MOF beam cases into "sample". **Caveat:** the real MOF beam case-052 has dose_fade −0.993, just inside the −1.01 cut, so this rule has very little margin.
- **LR:** the dose_fade weight comes out close to zero (|w| ≤ 0.07). The plain version breaks graphene case-011 (instrument → sample).
- **KNN:** the plain version gets worse. The signed-log version scores 81.0, but only by swapping errors: it fixes bio case-079 (now instrument) and breaks bio beam case-050 (now sample), which is the very class this feature was meant to protect. Its sim CV also drops.
- **GRU:** the plain version shuffles the errors. Instrument recall rises from 0.4 to 0.7 (fixes au-045, bio-055, bio-079), but it breaks bio-031, bio-085 and bio beam-050. The net change is 0, and single seeds range from 68.8 to 81.3. The signed-log version gives exactly the baseline predictions.

## Bottom line
- Keep it only as a candidate rule for a rule list that has no dose rule, as an image-based stand-in for the dose cut on bio. Once kV and dose are in a model (item 1 adds them to the rule list), expect this gain to disappear.
- It is close to zero for every graphene case (no measurable fine-detail fading), so it does nothing for the graphene beam-vs-sample question.

Papers: Grant & Grigorieff 2015 eLife ([PubMed 26023829](https://pubmed.ncbi.nlm.nih.gov/26023829/)); Heymann 2022 ([PubMed 35405434](https://pubmed.ncbi.nlm.nih.gov/35405434/)); Baker et al. 2010 ([PubMed 19958834](https://pubmed.ncbi.nlm.nih.gov/19958834/)), all found via Valency.
Files: `overnight/feature_dose_fade/` (`rule_dose_fade.py`, `lr_dose_fade.py`, `knn_dose_fade.py`, `gru_dose_fade.py`, `*_results.txt`, `*_results.json`).
