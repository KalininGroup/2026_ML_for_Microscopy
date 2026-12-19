# LR version A + kV and dose (overnight, Dec 16-17)

**Result: it helps a lot.** Adding the knock-on flag and a within-material dose score lifts LR-A from **18/30 (official 56.4) to 23/30 (official 78.7)**. Beam is now perfect on the real cases (10/10, no false alarms). Instrument is still the weak spot (4/10 found).

## What was added (A rules kept: MOF -> beam only, crystals -> never beam)
| Variant | Extra features | Sim CV acc | Real | Official |
|---|---|---|---|---|
| A (before) | none | 68% | 18/30 | 56.4 |
| A + raw kV, dose | kV/100, log10(dose rate) | 79% | 22/30 | 70.8 |
| **A + physics kV and dose** | knock-on flag + dose z-score within material | **81%** | **23/30** | **78.7** |
| A + dose only | dose z-score within material | 79% | 23/30 | 78.7 |
| A + kV only | knock-on flag | 78% | 20/30 | 65.8 |

- **Knock-on flag** = 1 if the voltage is above the energy needed to knock a carbon atom out of graphene (~86 kV). In practice: graphene at 200 kV.
- **Dose z-score within material** = how high this case's log dose is compared with other cases of the same material. Raw dose doesn't work as well because graphene doses are ~1000x protein doses.
- Penalty (L2) chosen by 5-fold CV on the sim data only. It made no difference on the real cases for the best variant (l2=1 and l2=30 give the same predictions).

## Per-class F1 on real (best variant)
Sample 0.72 (finds 9/10) · Instrument 0.53 (finds 4/10) · Beam 1.00

## What's still wrong (7 of 30)
- 6 instrument cases are called sample: Au x2, Si, SrTiO3, protein x2. The image features don't see their fault.
- Si case-004 (sample) is called instrument: lattice columns look like a bad detector column.
- Fixed by kV and dose: 3 protein beam cases (were "sample") and 2 graphene 80 kV samples (were "beam").

## Caveats
- Dose and kV separate beam from non-beam almost perfectly in both the real dev data and our sim (graphene beam = 200 kV; protein beam dose >= 1.5 vs <= 0.9). Our sim copied these ranges from the real metadata, so the sim CV is not independent proof. If the hidden test set follows the same physics, this carries over.
- 95% bootstrap range for real macro-F1: 0.59-0.89 (30 cases is small).
- Dose and kV only help the beam decision. The instrument problem needs better image features.

Files: `overnight/lr_A_kv_dose/` (script `lr_a_kv_dose.py`, `results.txt`, `predictions.csv`, `results.json` with weights).
