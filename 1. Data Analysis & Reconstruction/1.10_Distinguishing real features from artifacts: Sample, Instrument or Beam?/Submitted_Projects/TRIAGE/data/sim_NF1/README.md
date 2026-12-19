# New_folder_1: 100 synthetic labelled series for challenge 1.10 (v2, 16 Dec 2026)

Made with the TEM-view simulator (commit 54f8bba, via the repo's kit/temview_kit) by `make_series_v2.py`, seed 3.
Same layout as the organizers' data: `series/*.npz` (frames 5 x 112 x 112 uint16 counts, stage_nm 5 x 2),
`cases.csv`, plus `dev_labels.csv` (case, origin) and `truth_details.csv` (artifact, onset_frame, artifact_size,
defocus_nm, thickness_nm, corrector).

What changed from "New data" (syn02): settings fitted to the organizers' 90 real cases.
- Specimen thickness: Au 20-28 nm, Si 20-30, SrTiO3 25-35, MOF 14-22 (syn02 used 60-250 nm: far too sharp).
- Aberration corrector OFF for bio (Cs 1.2 mm), ON for the rest. Defocus 50-110 nm underfocus (bio 80-120).

Checks against the real cases (medians):
| specimen | contrast new / real | fine detail new / real |
|---|---|---|
| au | 0.49 / 0.47 | 35 / 35 |
| si | 0.44 / 0.50 | 32 / 36 |
| sto | 0.39 / 0.43 | 244 / 443 |
| mof | 0.20 / 0.23 | 2.2 / 3.0 |
| bio | 0.074 / 0.084 | 2.0 / 4.0 |
| gr | 0.010 / 0.011 | 1.0 / 1.0 |
- Public baseline: final 51.8 here vs about 51 on the 30 real dev cases (syn02: 40.5).
- Not copies: generated independently; a new case is no closer to any real case than real cases are to each other
  (median similarity 0.91 vs 0.87; share above 0.95: 15% vs 31%).
- 34 sample / 33 instrument / 33 beam.

Use it to choose and tune rules; judge only on the 30 real dev cases.
