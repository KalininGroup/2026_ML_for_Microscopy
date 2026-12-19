# Rule list + kV and dose (overnight item 1, 16-17 Dec 2026)

**Result: it works. Adding a physics "can the beam damage this?" gate lifts the rule list from 20/30 to 25/30 real
cases (official-style 57.9 -> 82.8). Beam is now perfect on the real dev cases (P = R = 1.00).**

## What was added
A new check, placed after the detector-defect and drift checks:

> **Is beam damage physically possible here, and did the contrast change?** If yes -> beam.

"Physically possible" means:
- **Graphene: voltage above the knock-on threshold.** About 86 kV is needed to knock a carbon atom out, so at 80 kV
  knock-on is impossible and at 200 kV it is possible. This value is fixed from physics, not fitted.
- **Protein in ice: accumulated dose above a critical dose.** Dose = dose rate x 8 s (the 4 intervals of a series).
  The fitted critical dose is **8 e/A^2**, in the same range as the cryo-EM rule of thumb (roughly 10-20 e/A^2 destroys
  high-resolution detail).
- **MOF:** the fitted critical dose (0.5 e/A^2 x 8 s) is below every case, so in effect MOF is always beam. That
  matches the README and the known beam sensitivity of MOFs.
- **Au, Si, SrTiO3:** never beam (organizers' statement, as before).

If beam is not possible, a contrast change is treated as an instrument problem (a lens change), as before.

## Results (cut-offs refitted on 300 simulated cases; scored on the 30 real dev cases)

| Version | Sim 5-fold CV macro-F1 | Real right | Real macro-F1 | Real official-style | Real F1 sample / instrument / beam |
|---|---|---|---|---|---|
| Current rule list | 0.60 | 20/30 | 0.66 | 57.9 | 0.56 / 0.74 / 0.70 |
| **Rule list + kV/dose gate** | **0.72** | **25/30** | **0.83** | **82.8** | **0.74 / 0.76 / 1.00** |
| kV/dose only, no image checks (reference) | 0.56 | 20/30 | 0.56 | 55.6 | 0.67 / 0.00 / 1.00 |

The reference row shows that kV and dose alone settle beam but cannot find any instrument case: the image checks are
still needed for sample vs instrument.

## Remaining 5 errors (real dev)
- case-004 Si sample -> instrument (atom columns look like hot pixels)
- case-020 Si instrument -> sample, case-021 SrTiO3 instrument -> sample (missed lens step / crystal drift)
- case-031, case-085 protein sample -> instrument (the protein contrast jump quirk: with beam ruled out by the
  low dose, the jump is read as a lens change)

## Caveat
In this simulator, beam vs not-beam is set by exactly these settings (graphene beam cases are all 200 kV, protein beam
cases all >= 1.5 e/A^2/s). The rule is physically sound, but its near-perfect beam score partly reflects how the data
was generated. Worth saying openly to the jury.

Files: `challenge-1-10/lambda_tree/kv_dose_rules.py`, `kv_dose_results.txt`, `kv_dose_predictions.csv`.
