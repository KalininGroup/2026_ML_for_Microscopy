# KNN with kV and dose (overnight, item 3)

**Result: adding dose is the biggest single gain we've seen. KNN rises from 19/30 (official-style 58.0) to 23-24/30 (78.6-85.4).**

Recipe (same as the first KNN): 6 imp-doc features (hot pixels and drift with log, column, astigmatism, contrast change, step share). Every feature is rescaled to the same spread using the 300 simulated cases. k and the vote type are picked by 5-fold CV on the simulated cases, then the 30 real dev cases are scored. Each variant adds to the same base; nothing is stacked.

| Variant | Sim CV F1 | Real right | Official-style | Instrument recall |
|---|---|---|---|---|
| V0 base (+ crystal rule) | 0.71 | 19/30 | 58.0 | 0.4 |
| V1 + kV | 0.76 | 22/30 | 74.2 | 0.4 |
| V2 + log dose | 0.79 | **24/30** | **85.4** | 0.5 |
| V3 + kV + log dose (recommended) | **0.82** | 23/30 | 78.6 | 0.4 |
| V4 + knock-on flag + dose relative to usual for that material | 0.78 | 18/30 | 67.7 | 0.4 |

**Why I recommend V3 over V2:** with only 30 real cases, one case moves the official-style score by about 3 to 6 points. V3 has the best simulated CV score, and it gives the same answer with or without the crystal rule. V2's 85.4 comes from a single setting (k=4, no crystal rule). With the crystal rule it drops to 79.2.

**Compared with the other models:** the tiny GRU, which also uses kV and dose, gets 23/30 (78.7). KNN V3 matches it at 23/30 (78.6) with no training, and each answer can be explained as "these k known cases are most similar."

**Why it works:** the beam cases use higher doses (protein at 1.5 or more, graphene at 2,500 or more), and graphene beam damage happens at 200 kV, not 80 kV. KNN now finds neighbours with the same dose and voltage, so still protein and graphene samples stop being called beam. Beam is now perfect or nearly so (precision 0.9-1.0, recall 1.0), and sample recall goes from 0.6 to 0.9.

**Caveat:** this depends on the test cases using the same dose rules as the dev cases. The organisers' cases.csv provides kV and dose for every case, so using them is allowed.

**What didn't work:** V4, the more "physical" version (a knock-on flag and dose compared to what's usual for that material), did worse than plain log dose. Instrument recall is unchanged (4-5 of 10 real instrument cases), so instrument is still the weak spot.

Files: `challenge-1-10/knn/knn_kv_dose.py`, `knn_kv_dose_results.txt`, `knn_kv_dose_predictions.csv`.
