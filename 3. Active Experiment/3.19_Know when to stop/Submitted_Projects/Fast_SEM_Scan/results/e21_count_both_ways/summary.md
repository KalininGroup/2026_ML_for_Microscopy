# E21 (post hoc, descriptive): the carbide fraction counted two ways

> Descriptive and post hoc: the labels, images and errors of these 12 fields had been seen before the choices were written (`logs/e21_choices_before_run.md`, 16 Dec 16:32 EST). Nothing here is tuned on model errors; no rule, stop rule or headline changes. CPU only; no model was run.

What is counted. **Dark band** (Detail fields only): a band at the carbide edge darker in slow BSE than both the carbide and the matrix. *With band* counts every band pixel as carbide, *without band* counts none; the range is the band area. **Light shell** (the two Q980_9h_AC Overviews only): the lighter carbide around a darker core, which fits M23C6 on M7C3. *With shell* is the official label; *without shell* removes the light-tone carbide inside the label; the range is that area. All values are area fractions of the 1024 x 1024 crop in percent; ranges and errors in points (percentage points).

Starter-only error = mean signed error of the three starter-only trainings (fast scan `bse_low`, slow scan `bse_high`), read from `results/e1_seeds012/roi_results.csv` (not recomputed; 22 values agree with `results/e16_shells/tables.md`). Negative = fewer carbide pixels called than labelled.

## Main table

| Field | Official (%) | Band not counted / counted (%) | Band range (points) | Shell not counted / counted (%) | Shell range (points) | Starter-only error, fast / slow (points) |
|---|---|---|---|---|---|---|
| AsCast_Detail_Nital | 62.0 | 52.0 / 65.4 | **13.4** | not applicable |  | +6.26 / -1.21 |
| AsCast_Detail_Vilella | 45.8 | 40.5 / 49.4 | **8.9** | not applicable |  | -4.04 / +1.20 |
| AsCast_Overview_Nital | 41.1 | not resolved (pixel too coarse) |  | not applicable |  | +1.97 / -1.77 |
| AsCast_Overview_Vilella | 32.5 | not resolved (pixel too coarse) |  | not applicable |  | +2.66 / +0.85 |
| Q980_0h_WC_Detail_Nital | 41.7 | not resolved (no band above noise) |  | not applicable |  | +1.03 / +0.97 |
| Q980_0h_WC_Detail_Vilella | 40.0 | detection fails, see note |  | not applicable |  | +0.30 / +0.04 |
| Q980_0h_WC_Overview_Nital | 21.8 | not resolved (pixel too coarse) |  | not applicable |  | +1.95 / +1.81 |
| Q980_0h_WC_Overview_Vilella | 26.5 | not resolved (pixel too coarse) |  | not applicable |  | +1.52 / +1.03 |
| Q980_9h_AC_Detail_Nital | 27.8 | not resolved (no band above noise) |  | not applicable |  | -7.11 / +0.29 |
| Q980_9h_AC_Detail_Vilella | 19.3 | 19.2 / 19.9 | **0.6** | not applicable |  | +0.42 / +0.26 |
| Q980_9h_AC_Overview_Nital | 20.9 | not resolved (pixel too coarse) |  | 15.9 / 20.9 | **5.0** | -4.69 / -3.22 |
| Q980_9h_AC_Overview_Vilella | 21.6 | not resolved (pixel too coarse) |  | 12.7 / 21.6 | **8.9** | -4.00 / -1.43 |

**In plain words.** In the two as-cast Detail fields the dark band changes the carbide fraction by 13.4 and 8.9 points, depending only on whether it is counted. That is larger than the starter-only fast-scan errors there (+6.3 and -4.0 points) and several times the slow-scan errors (-1.2 and +1.2). The official labels count most of the band in the Nital field (10.0 of 13.4 points inside the label) and about half in the Vilella field. Part of each number is soft flank, matrix etch pits or dark patches next to the band (see the overlay notes and the black-core diagnostic). In the four heat-treated Detail fields the band is at most a thin line, under about 2 points in each: 0.6 points where it is resolved (Q980_9h_AC_Detail_Vilella, outside the label), not resolved in two fields, and the detection fails in one (a thin band is visible there). In the two Q980_9h_AC Overviews the light shell is 5.0 and 8.9 points of area inside the label. The starter-only fast scan under-calls these fields by -4.7 and -4.0 points: about the whole shell in the Nital field and about half of it in the Vilella field, which fits the E16 finding that the models miss 81 % and 38 % of the light interior on the fast scan. These ranges are an uncertainty of the definition of carbide, not of the model; E21 does not say which definition is right (the band may be an etched groove, as a teammate suggests; that is not shown).

## Dark band, Detail fields: details

Band split by the official label edge (inside = already counted as carbide by the label). The label is not moved; the window is widened by the offset size o, so the split is not trusted where o is about the band width (the two as-cast fields). Noise floor = expected false band from the false-alarm rate far from edges.

| Field | Offset (dy, dx) px, o | C / M / T (grey) | Band (points): inside / outside label | Mean width (µm) | Edge lined by band | Noise floor (points) | Resolved |
|---|---|---|---|---|---|---|---|
| AsCast_Detail_Nital | (+1, -21), 22 | 184 / 227 / 171 | 10.03 / 3.32 | 0.545 | 100 % | 0.26 | yes |
| AsCast_Detail_Vilella | (-4, -14), 15 | 92 / 177 / 68 | 5.30 / 3.58 | 0.348 | 100 % | 1.35 | yes |
| Q980_0h_WC_Detail_Nital | (+7, +5), 9 | 101 / 146 / 70 | 0.16 / 0.26 | 0.020 | 56 % | 0.29 | no |
| Q980_0h_WC_Detail_Vilella | (+2, -2), 3 | 51 / 152 / -24 | 0.00 / 0.00 | 0.000 | 0 % | 0.00 | detection fails |
| Q980_9h_AC_Detail_Nital | (-7, +7), 10 | 133 / 211 / 110 | 0.15 / 0.22 | 0.041 | 49 % | 0.01 | no |
| Q980_9h_AC_Detail_Vilella | (+2, -2), 3 | 108 / 178 / 50 | 0.10 / 0.54 | 0.080 | 75 % | 0.16 | yes |

**Sensitivity check (the darkness margin k, the main parameter) and offset check.** Band area in points; k = 3 is the fixed choice. o = 0: window not widened for the offset.

| Field | k = 2 | **k = 3** | k = 5 | k = 3, o = 0 |
|---|---|---|---|---|
| AsCast_Detail_Nital | 13.63 | **13.35** | 12.83 | 12.71 |
| AsCast_Detail_Vilella | 9.24 | **8.88** | 8.25 | 8.51 |
| Q980_0h_WC_Detail_Nital | 1.70 (not resolved) | **0.42 (not resolved)** | 0.00 (not resolved) | 0.37 (not resolved) |
| Q980_0h_WC_Detail_Vilella | 1.66 (not resolved) | **0.00 (not resolved)** | 0.00 (not resolved) | 0.00 (not resolved) |
| Q980_9h_AC_Detail_Nital | 0.44 (not resolved) | **0.37 (not resolved)** | 0.27 (not resolved) | 0.25 (not resolved) |
| Q980_9h_AC_Detail_Vilella | 1.36 (not resolved) | **0.64** | 0.00 (not resolved) | 0.56 |

**Post-run diagnostic (added after the overlays were seen; not a fixed choice): the black core of the band.** Band pixels darker than half-way between the band's median grey level and the lower reference level. It shows how much of the band area is the black core and how much is the soft dark-grey flank and other dark matter next to it. Band area in points.

| Field | Whole band (k = 3) | Black core | Black core inside the label |
|---|---|---|---|
| AsCast_Detail_Nital | 13.35 | 10.05 | 7.98 |
| AsCast_Detail_Vilella | 8.88 | 8.06 | 5.04 |
| Q980_9h_AC_Detail_Nital | 0.37 | 0.29 | 0.12 |

## Light shell, Q980_9h_AC Overviews: details

Tones from a two-part mixture of slow-BSE grey levels inside the label (moved by the measured offset), as the pilot; rim pixels take the tone of the nearest interior pixel. The light shell outside the label is not measured (its tone is close to the matrix's), so *with shell* is the official label.

| Field | Offset (dy, dx) | Dark / light tone, mean (grey) | Cut (grey) | Separation | Light area (points): on a dark core / alone | Without the shell on a core only (%) |
|---|---|---|---|---|---|---|
| Q980_9h_AC_Overview_Nital | (+5, +0) | 114 / 182 | 141 | 5.20 | 4.55 / 0.46 | 16.3 |
| Q980_9h_AC_Overview_Vilella | (+3, +2) | 79 / 146 | 102 | 4.21 | 8.22 / 0.69 | 13.4 |

**Sensitivity check (the tone cut, the main parameter), offset check and reproduction.** Light area in points. The pilot recipe (unmoved label, no rim rule) must give 3.32 and 6.15 points for the light interior.

| Field | Cut at 1/3 | **Main cut** | Cut at 2/3 | Label not moved | Pilot: light interior / light in whole label |
|---|---|---|---|---|---|
| Q980_9h_AC_Overview_Nital | 5.23 | **5.01** | 4.47 | 5.46 | 3.32 / 5.80 |
| Q980_9h_AC_Overview_Vilella | 9.05 | **8.92** | 6.77 | 9.25 | 6.15 / 9.46 |

## Do the detected band and shell look real? (overlays at full zoom)

Written after looking at `overlays/<field>.png` (left: slow BSE; right: band magenta, light tone orange, official label edge yellow) at 1:1, 2:1 and 3:1 zoom. The light tone is found on the label moved by the measured offset, so orange can sit a few pixels off the yellow line.

- **AsCast_Detail_Nital.** The magenta follows the black band along every carbide edge. The official label edge runs mostly along the band's matrix side, on edges of every direction, so the label already counts most of the band (10.0 of 13.4 points); around some small matrix islands it runs through the middle of the band. That also suggests the measured 21 px offset is largely the band's second edge, not a real shift. Too generous in places: the soft dark-grey flank on the carbide side of the black band (about 5 to 10 px), a few broad dark-grey patches beside small matrix islands (up to about 40 px wide), and small dark etch marks in the matrix that touch the band. The black core alone is 10.1 points (post-run diagnostic), so the band is about 10 to 13 points depending on how its soft edge is drawn.
- **AsCast_Detail_Vilella.** The magenta follows the black band along every carbide edge; the official label edge runs through the middle of it (5.3 points inside, 3.6 outside). Too generous: black etch pits in the matrix that touch the band are counted with it (blobs on the matrix side). Far from edges the same pits give the 1.35-point noise floor, which bounds their share, so the band alone is about 7.5 to 8.9 points.
- **Q980_0h_WC_Detail_Nital.** Not resolved, and the overlays agree in substance: a thin dark line (2 to 4 px, under 0.1 µm) runs along parts of the edge, and the detector keeps only scattered specks of it (0.42 points). Even a 4 px line along the whole edge (about 4200 px long) would be 1.6 points. Two round dark spots of about 2 µm (contamination or pits) are correctly removed as pores.
- **Q980_0h_WC_Detail_Vilella: detection fails.** The fixed threshold cannot work here: the etched matrix is so mottled (robust spread 59 grey) that 3 spreads below its median is below black (T = -24), so no pixel can qualify, and 'no band above noise' would be wrong. The overlays show a real thin dark band (about 4 px, 0.08 µm) along much of the edge. At k = 2 (threshold 35) the detector finds it along 91 % of the edge, 1.7 points, but that equals the pit noise floor at k = 2 (1.4 points), so there is no trustworthy number. A 4 px band along the whole edge (about 4200 px) would be 1.6 points.
- **Q980_9h_AC_Detail_Nital.** Not resolved, and the overlays agree: no continuous band; the detector keeps a few dark pits at the carbide edge and short pieces of a faint line (0.37 points). The round dark spot inside the carbide (about 2.5 µm) is correctly removed as a pore. The label edge sits up to about 10 px into the matrix in places (the measured offset).
- **Q980_9h_AC_Detail_Vilella.** A real thin black band runs along the large carbide's edge on the matrix side, outside the official label (0.54 of 0.64 points outside), so here the label does not count it. The detector takes its darkest part and a little dark matrix next to it; where the band widens into a dark wedge, only part of the wedge is taken. The threshold here is set by the mottled matrix (spread 43 grey), and the number moves from 0 to 1.4 points for k = 5 to 2: read it as under about 1.5 points.
- **Q980_9h_AC_Overview_Nital.** The orange follows the visible light shells (lighter grey between a dark core and a thin dark outline), including ring-shaped shells around round dark cores; carbides without a shell stay grey. Moving the label by the measured offset (5 px) lines the orange up with the visible rings. Errors: in places the label edge stops inside the visible shell, so part of the shell lies outside the label and is not counted (the range is then a lower limit for the whole shell); a few 1 to 3 px orange specks on edges of carbides without a shell; black pores inside carbides count as dark carbide.
- **Q980_9h_AC_Overview_Vilella.** As in the Nital field, the orange follows the thick light shells well. Errors: thin orange strips (1 to 3 px) along some edges of carbides without a visible shell, where a narrow lighter rim or edge mixing passes the cut; small in area. The cut at two thirds lowers the range to 6.8 points, so the boundary between shell and core is the least certain part here.

Files: `rows.csv` (every number above and more), `figure_e21.png` (three fields, plain words), `overlays/` (check images). Choices and notes: `logs/e21_choices_before_run.md`.

---
Written 2026-12-16T16:45:58-05:00 by `scripts/e21_count_both_ways.py`.
