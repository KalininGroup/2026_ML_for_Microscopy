# Double tip in the organisers' data: the other cases (fact sheet 2)

Figure: `double_tip_organisers_other_cases.png`. Labels: `data/release/train/manifest_train.json` (`degradation_class: 3`, `onset_line`, `tip_params`), as in `double_tip_organisers_examples.md`. Rows: 1 beads (070), 2 grating (100), 3 pores (129), 4 bacteria (078), 5 never observable (102), 6 real surface (024). Kind 4, a dense or rough surface without isolated objects, does not exist among the 30 (scenes: 6 grating, 5 pores, 5 circular_fibers, 4 linear_fibers, 4 beads, 3 bacteria, 3 DNA); bacteria taken instead. Zooms (c), (d): window after the onset with the largest summed re-simulated change; rows 5 and 6 have no change map, there the window with the most objects.

| scan_train_ | scene | px nm | shift nm | shift px | width px | 2nd apex lower nm | max nm | rms nm | >1 nm % | what the eye sees |
|---|---|---|---|---|---|---|---|---|---|---|
| 001 | DNA_supercoiling | 5 | 25.5 | 5.1 | ~4 | 0.36 | 12.9* | n/a | n/a | wider (unverified) |
| 003 | dna | 5 | 7.1 | 1.4 | ~7 | 2.70 | 0.0* | n/a | n/a | nothing |
| 004 | bacteria | 5 | 20.0 | 4.0 | ~89 | 1.73 | 11.1* | n/a | n/a | wider (unverified) |
| 015 | pores | 5 | 31.6 | 6.3 | 179 | 1.09 | 28.6 | 2.18 | 5.8 | holes shrink |
| 020 | grating | 5 | 33.5 | 6.7 | 16 | 1.11 | 14.7 | 6.39 | 21.7 | edge doubled |
| 021 | circular_fibers | 5 | 25.0 | 5.0 | 2 | 2.32 | 0.7 | 0.03 | 0.0 | nothing |
| 024 | DNA_supercoiling | 1 | 33.4 | 33.4 | ~6 | 0.98 | 8.2* | n/a | n/a | unclear |
| 031 | linear_fibers | 1 | 39.0 | 39.0 | 10 | 1.03 | 1.4 | 0.11 | 0.5 | separate copy |
| 047 | pores | 1 | 32.8 | 32.8 | 504 | 0.45 | 29.0 | 2.95 | 7.1 | holes shrink |
| 051 | linear_fibers | 5 | 30.4 | 6.1 | 2 | 1.41 | 1.6 | 0.10 | 0.4 | separate copy |
| 052 | grating | 1 | 21.0 | 21.0 | 64 | 2.53 | 0.0 | 0.00 | 0.0 | nothing |
| 061 | circular_fibers | 1 | 20.9 | 20.9 | 2 | 2.65 | 0.2 | 0.00 | 0.0 | nothing |
| 065 | grating | 5 | 10.0 | 2.0 | 10 | 2.83 | 6.8 | 1.51 | 5.0 | nothing |
| 068 | circular_fibers | 1 | 24.1 | 24.1 | 9 | 0.57 | 2.2 | 0.24 | 1.9 | separate copy |
| 070 | beads | 1 | 19.7 | 19.7 | 50 | 1.29 | 34.3 | 3.74 | 6.0 | wider or elongated |
| 072 | linear_fibers | 1 | 20.2 | 20.2 | 8 | 0.96 | 2.0 | 0.16 | 1.1 | separate copy |
| 078 | bacteria | 5 | 35.4 | 7.1 | 30 | 1.30 | 49.8 | 3.66 | 6.6 | wider or elongated |
| 082 | grating | 1 | 30.4 | 30.4 | 52 | 2.35 | 9.7 | 4.02 | 19.5 | edge doubled |
| 085 | linear_fibers | 5 | 10.0 | 2.0 | 2 | 1.00 | 2.0 | 0.13 | 0.6 | wider or elongated |
| 088 | pores | 1 | 16.1 | 16.1 | 519 | 2.09 | 18.4 | 1.39 | 4.8 | holes shrink |
| 089 | circular_fibers | 5 | 5.0 | 1.0 | 2 | 1.02 | 2.0 | 0.09 | 0.3 | wider or elongated |
| 097 | beads | 5 | 40.3 | 8.1 | 10 | 1.14 | 42.5 | 5.36 | 7.2 | wider or elongated |
| 100 | grating | 1 | 36.8 | 36.8 | 58 | 0.34 | 22.1 | 10.24 | 30.1 | edge doubled |
| 102 | circular_fibers | 1 | 37.5 | 37.5 | 12 | 2.97 | 0.0 | 0.00 | 0.0 | nothing |
| 103 | bacteria | 1 | 13.5 | 13.5 | 168 | 1.72 | 43.3 | 3.84 | 7.1 | wider or elongated |
| 110 | pores | 5 | 31.6 | 6.3 | 150 | 0.03 | 29.7 | 2.38 | 6.4 | holes shrink |
| 112 | grating | 5 | 30.4 | 6.1 | 14 | 0.01 | 26.1 | 12.08 | 26.6 | edge doubled |
| 113 | beads | 1 | 25.3 | 25.3 | 59 | 2.26 | 36.4 | 4.01 | 5.7 | wider or elongated |
| 129 | pores | 1 | 36.1 | 36.1 | 510 | 2.53 | 23.7 | 2.94 | 6.5 | holes shrink |
| 137 | beads | 5 | 25.5 | 5.1 | 10 | 2.92 | 35.9 | 3.77 | 5.4 | wider or elongated |

max, rms, >1 nm: "with minus without second apex" over all pixels after the onset line (re-simulated, same noise seed). \* = organisers' label `max_abs_D_nm`; these 4 scans (real or SimuScan surface) could not be re-simulated, width estimated roughly from the recording. Width: median inscribed-circle diameter of objects at half height; for pores it is the film, so the number only says "no isolated object".

**Counts (30 scans):** separate copy 4; wider or elongated 8; wider (unverified) 2; edge doubled 4; holes shrink 5; nothing 6; unclear 1.

- wider or elongated: beads and bacteria get a bulge or a second lobe fused to the object; fibres 2 px wide at 5 nm/px get 1 to 2 px thicker (085, 089).
- edge doubled: each grating stripe gets a band along one edge, lower by the apex height difference (0.01 to 2.3 nm), so it reads as a wider stripe with a faint step.
- holes shrink: the film is copied into the hole; the hole becomes the overlap of two shifted holes (lens shape), small holes vanish (row 3).
- nothing: 003, 052, 061, 102 are `first_observable_line: -1`; 021 has a separate copy of at most 0.7 nm that we do not see at the image colour scale; 065 changes only the 1 to 2 edge pixels of the stripes (up to 6.8 nm there).
- unclear (024): after the onset the DNA loops look denser and overlapping; we cannot tell a copy from a real loop without the true surface.

**Not verified:** the "eye" column is our judgement from one before and one after zoom per scan (contact sheet, not shown), not a measurement; 001 and 004 judged from the recording alone. Validation scans not examined.
