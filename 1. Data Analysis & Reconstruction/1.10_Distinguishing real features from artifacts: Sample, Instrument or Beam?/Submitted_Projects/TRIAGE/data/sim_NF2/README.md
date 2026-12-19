# New_folder_2: 200 balanced synthetic test cases for challenge 1.10 (16 Dec 2026)

Made with TEM-view (commit 54f8bba) by `make_balanced.py` (seed 2026), which uses the fitted settings of
`make_series_v2.py`. Layout as the organizers' data: `series/*.npz`, `cases.csv` (split = test, no labels),
`labels.csv` (case, origin) and `truth_details.csv` (artifact, onset_frame, size, defocus, thickness, corrector).
Keep `labels.csv` and `truth_details.csv` out of anything your method reads.

## Balanced by design
- Classes: 67 sample, 67 instrument, 66 beam. Case numbers are shuffled (no link to class: p = 0.83 in bias_report).
- Specimens per class in the organizers' proportions: sample and instrument 13-14 each of gr, bio, au, si, sto;
  beam 26 mof, 20 bio, 20 gr. MOF is only beam, Au/Si/SrTiO3 never beam, as the challenge README says.
- Instrument: the 5 artifact kinds 13-14 each (2-3 per specimen); onset frames 1-4 at 16-17 each.
- Dose, counts, thickness and defocus are stratified (Latin hypercube) inside every specimen x class cell, so every class
  covers the same ranges. The KS tests in bias_report all give p > 0.9 for them.

## Bias checks (bias_report.txt, check_bias.py)
- Within contested specimens, counts and frame-0 statistics guess the class at chance (gr 0.33, bio 0.29; chance 0.33).
- Au/Si/SrTiO3 sample vs instrument from all metadata: at or below chance.
- What is NOT removed, on purpose, because the real data has it too: graphene beam cases are 200 kV (80 kV otherwise),
  and bio beam cases have dose >= 1.5 e/A2/s (<= 0.92 otherwise). That's physics (knock-on threshold, radiolysis).
- No duplicates within the set, or with New_folder_1, or with the organizers' 90 cases.
- Public baseline: final 60.4 (all 61.1, contested 59.6), higher than on the real dev cases (~51). It catches 65 of
  67 instrument cases here (all drift, focus, column and hot-pixel cases), so our instrument artifacts may be stronger
  or easier than the organizers'. Sample 29/67 and beam 31/66 are hard, as in the real data.

Fix vs New_folder_1: graphene thickness was not set there and carried over from the previous case (it doesn't change
graphene images, but it is now fixed at 15 nm).
