# E21 (post hoc, descriptive): how much does the carbide fraction change with what is counted as carbide? Choices fixed before any E21 number

Written 2026-12-16 at 16:32 EST, before any E21 code existed and before any E21 number was computed. Nothing here may be changed after the run; later notes are appended at the end, with their time.

## Question

A teammate with SEM experience suggested computing the carbide fraction with the dark band at the carbide edge counted as carbide and without it, and using the difference as an uncertainty that comes from the definition, not from the model. E21 does this for the dark band and, in the same way, for the light shell seen in the two Q980_9h_AC Overviews. CPU only; no model is trained or run; no new prediction is made.

- **(a) Dark band.** A thin band at the carbide edge, darker in slow BSE than both the carbide and the matrix. The earlier profile table (`results/boundary/dip_table.md`) found a deep band 0.2 to 0.4 µm wide only in the two as-cast Detail fields, a shallow dip under 0.1 µm in three heat-treated Detail fields, and none in Q980_9h_AC_Detail_Nital. The teammate reads it as an etched groove, not a phase. That is an opinion, not shown, and E21 does not decide it.
- **(b) Light shell.** In the two Q980_9h_AC Overviews the labelled carbides have a dark core and a lighter shell, which fits M23C6 on M7C3 (fits, not shown). Earlier estimate: about 4 and 7 points of area (pilot `04_Reference/zoom_enhance_pilot/shell.py`; `results/e16_shells/tables.md` section 4).

"Points" means percentage points of area fraction.

## What had been seen (so this is descriptive and post hoc)

The labels, images and errors of all 12 fields had been seen many times before this file: every per-field error and seed range (E1 to E20 tables), the boundary profiles and dip table (depths and widths above), the pilot shell table (light share of the eroded interior 3.32 and 6.15 points, separations 4.79 and 3.84 in the two shell fields), the E16 diagnosis, and the existing overlay figures (`results/data_checks/overlay_*.png`, `results/human_review/3_label_offsets_Nital.png`, `results/e16_shells/missed_9h_overviews.png`). From the last two, before writing this: in the as-cast Detail fields the label outline seems to run along the matrix side of the black band, so the official label seems to count the band as carbide. **E21 is therefore a description, not a test.** It changes no rule, no stop rule and no headline, and nothing in it is tuned on model errors. Not seen before this file: any per-pixel band or shell area from the method below, and any "with" or "without" fraction.

## Inputs (all fixed)

- **Image:** slow BSE, `data/processed/images/<field>__bse_high.npy` (the standard 1024 x 1024 crop, uint8).
- **Label:** `data/processed/labels/<field>.npy`, binary. **Official fraction** = 100 x label mean over the 1024 x 1024 crop. All fractions below are on this crop.
- **Pixel size:** Detail 19.2 nm, Overview 104.2 nm (as `scripts/boundary_profile.py`).
- **Label-to-image offset:** the slow-BSE row of `results/data_checks/label_alignment.csv` (edge correlation, central 768 px). E21 recomputes it with the same method and stops if the numbers differ. Offset size o = ceil(sqrt(dy^2 + dx^2)) px. Values: AsCast_Detail_Nital (1, -21) o = 22; AsCast_Detail_Vilella (-4, -14) o = 15; Q980_0h_WC_Detail_Nital (7, 5) o = 9; Q980_0h_WC_Detail_Vilella (2, -2) o = 3; Q980_9h_AC_Detail_Nital (-7, 7) o = 10; Q980_9h_AC_Detail_Vilella (2, -2) o = 3; Q980_9h_AC_Overview_Nital (5, 0) o = 5; Q980_9h_AC_Overview_Vilella (3, 2) o = 4.
- **Model errors, read only:** starter-only outer models, `results/e1_seeds012/roi_results.csv`, mean over seeds 0, 1, 2 of `signed_error_pp`, fast scan (`bse_low`) and slow scan (`bse_high`). Not recomputed. Cross-checked against `results/e16_shells/tables.md` section 5.
- `data/e19/` is never opened. `src/ours` is not imported or edited.

## Which fields each question applies to

- **Dark band:** the six Detail fields (19.2 nm pixels). The six Overview fields (104 nm pixels) cannot resolve a 0.2 to 0.4 µm band: reported as **"not resolved (pixel too coarse)"**, no number.
- **Light shell:** Q980_9h_AC_Overview_Nital and Q980_9h_AC_Overview_Vilella only. The earlier note found that the two-tone split means something only there; elsewhere the fitted tones are noise, the edge band or uneven brightness. All other fields: **"not applicable"**, no number.
- Every field still gets a row with its official fraction and the two starter-only errors.

## (a) Dark band, Detail fields

Offsets: the label is **not moved**. The search window is widened by the field's offset size o instead, so that the band is found wherever the true edge lies within o of the label edge. Reason: in the as-cast Details the measured offset (21 and 14 px, 0.4 and 0.27 µm) is about the band width, and the band itself adds edges to the correlation, so the offset there may partly be the band. The band area (the range) does not depend on where the label edge sits; only the split of the band into "inside the label" and "outside the label" does, and that split is reported but not trusted where o is comparable to the band width.

Steps, per field:
1. S = slow BSE smoothed with a Gaussian, sigma 1 px (`scipy.ndimage.gaussian_filter`, float).
2. Distances to the official label edge: d_in = Euclidean distance of a label pixel to the nearest non-label pixel; d_out = the same for a non-label pixel to the nearest label pixel (`distance_transform_edt`; the crop border is not an edge).
3. Reference regions: far carbide = label pixels with d_in > 52 px (1.0 µm); far matrix = non-label pixels with d_out > 52 px. If either has fewer than 2000 pixels: "band not measurable".
4. Levels: C, M = medians of S over far carbide and far matrix; sC, sM = 1.4826 x MAD of S over each.
5. Darkness threshold **T = min(C - k sC, M - k sM), k = 3** (darker than both the carbide interior and the matrix by 3 robust spreads).
6. Dark = S < T over the whole field. Pores and pits: pixels inside the morphological opening of Dark with a disk of 1.0 µm diameter (52 px) are dark regions thicker than 1 µm, not a band, and are removed.
7. Window (maximum width): pixels with d_in <= W + o or d_out <= W + o, **W = 26 px (0.50 µm)**.
8. Candidate = Dark, not removed in 6, inside the window. Keep its 8-connected components of at least 10 px that touch the edge zone (d_in or d_out <= o + 2 px). **Band** = the kept pixels.
9. Fractions (N = number of pixels in the crop):
   - with band = official + 100 x (band pixels outside the label) / N;
   - without band = official - 100 x (band pixels inside the label) / N;
   - **range = with - without = 100 x band pixels / N** (points).
10. Descriptive extras: edge length = number of 4-neighbour label / non-label pixel pairs x pi / 4 (an unbiased length for edges of all directions); mean band width = band pixels / edge length (px, and µm); coverage = share of label edge pixels with a band pixel within o + 2 px.
11. Noise floor: false-alarm rate r = share of far-region pixels (far carbide and far matrix, outside the step-6 removal) with S < T; expected false band = r x window pixels, in points.
12. **"Resolved"** if the band area is at least 3 x the expected false band **and** the mean width is at least 3 px (0.058 µm). Otherwise the summary shows **"not resolved (no band above noise)"** and no range; `rows.csv` keeps the detected numbers with resolved = False.

Sensitivity check (the main parameter is the darkness margin k): the range at k = 2 and k = 5, everything else unchanged. Offset check (not a parameter search): the range with the window not widened (o = 0).

## (b) Light shell, Q980_9h_AC Overviews

Offsets: here the label **is moved** by the measured offset (dy, dx) to decide which pixels are light or dark carbide; the fractions are still on the official label. Reason: these fields have no band, the offsets are small (5 and 4 px), and carbides of every orientation make a global shift a fair estimate. Moved label A(x) = label(x + (dy, dx)) as the edge-correlation peak defines it (direction checked on a synthetic test and by the correlation rising on the real field); pixels moved in from outside the crop are non-carbide.

Steps, per field:
1. S2 = slow BSE smoothed with a Gaussian, sigma 2 px (as the pilot).
2. Interior I = A eroded by a 9 x 9 ellipse (as the pilot). Rim = A minus I.
3. Two tones: a 2-component Gaussian mixture on S2 over I (20000 pixels drawn with `default_rng(0)`, `GaussianMixture(2, random_state=0)`), means m0 < m1, standard deviations s0, s1. Cut **t = (m0 s1 + m1 s0) / (s0 + s1)**; separation sep = (m1 - m0) / sqrt((s0^2 + s1^2) / 2).
4. Tone of each carbide pixel of A: an interior pixel is light if S2 > t. A rim pixel takes the tone of the nearest interior pixel of the same 8-connected component of A (the rim is where the smoothing mixes in the matrix). A component with no interior pixel takes one tone for all its pixels: light if the median of S2 over it is > t.
5. Light-tone area L (pixels of A). Split for the record: L on a core = light pixels in components that also have dark pixels (a shell proper); L alone = light pixels in components with no dark pixel (light islands).
6. Fractions: **with shell = official** (the label includes the shell); **without shell = official - 100 L / N**; **range = 100 L / N**. Also in `rows.csv`: without the shell on a core only = official - 100 (L on a core) / N. The light shell outside the label is not measured (its tone is close to the matrix), and this is stated with the result.
7. **"Resolved"** if sep >= 2.5; otherwise "not resolved (two tones not separated)".

Sensitivity check (the main parameter is the tone cut t): the range with the cut at one third and at two thirds of the way from m0 to m1. Offset check: the range with the label not moved. Reproduction check: the pilot recipe as written (cv2 blur sigma 2, 9 x 9 interior of the unmoved label, light = label and S2 > t) must give 3.32 and 6.15 points for the light interior; its light share of the whole label is also reported (the "about 4 and 7 points").

## Check that the detected band and shell are real (step 3 of the task)

After the run, overlays at full zoom (1 image pixel = 1 screen pixel or larger) of every applicable field: the slow BSE with the band or the light tone coloured and the label outline drawn. Looked at by eye, several crops per field. Written down honestly: where the detection follows a real band or shell, and where it is wrong (pits, cracks, scratches, brightness changes, label offsets, edge mixing). If the detection does not work for a field, the summary reports that ("detection fails, see note") instead of a number, and says why. Such a verdict is appended below as a note; the computed numbers stay in `rows.csv`.

## Outputs

`scripts/e21_count_both_ways.py`; `results/e21_count_both_ways/rows.csv`, `summary.md`, `figure_e21.png`, and the check overlays in `results/e21_count_both_ways/overlays/`; `tests/test_e21_count_both_ways.py` (synthetic images with a known answer). Figure, fixed now: three fields, AsCast_Detail_Nital (deep band), Q980_9h_AC_Detail_Vilella (shallow dip), Q980_9h_AC_Overview_Nital (shell); the centre 384 x 384 px of each crop (not chosen by content), plain slow BSE next to the same image with the band or light tone coloured, a scale bar, plain words.

Reported in any case: per field, the official fraction, with and without the band, with and without the shell, the range in points, the starter-only fast and slow errors next to them, the sensitivity and offset checks, and what the overlays show.

## Notes appended after the run

(none yet)

The line above was the state when this file was written. Notes added later, each with its time (EST, 16 Dec):

1. **16:35, before the first run (tests only).** In `tests/test_e21_count_both_ways.py` the synthetic shell image was given a correlated grey-level texture (standard deviation 10). With white noise alone the dark tone is far narrower than the light one, and the pilot's cut (the same number of standard deviations from each tone mean) then falls next to the dark mean. The method was not changed. The real shell fields have tone spreads of 10 to 20 grey on both sides.
2. **16:36:41 to 16:36:53, first run.** The recomputed label-to-image offsets equal `results/data_checks/label_alignment.csv` in all 12 fields. The pilot recipe gives 3.32 and 6.15 points (match). 22 starter-only error values agree with `results/e16_shells/tables.md`. Moving the label by its offset raises the edge correlation in every field.
3. **16:37 to 16:43, the overlays looked at** (`results/e21_count_both_ways/overlays/`, 1:1, 2:1 and 3:1 crops). Verdicts, in full in `results/e21_count_both_ways/summary.md`:
   - **Q980_0h_WC_Detail_Vilella: detection fails.** The fixed threshold lies below black (T = -24), because the etched matrix is mottled (robust spread 59 grey). A thin real band (about 4 px) is visible along much of the edge. A diagnostic run at k = 2 (16:41) finds it along 91 % of the edge (1.7 points), but that is the pit noise level at k = 2 (1.4 points). Reported as "detection fails", not as "no band".
   - Weakness of the fixed rule, not fixed after the run: in three heat-treated Detail fields the threshold is set by the matrix, not the carbide, because the matrix spread is large. A thin band that is darker than the carbide but not 3 matrix spreads below the matrix median cannot be found there.
   - As-cast Detail fields: the detection follows the black band. It is too generous where it takes the soft dark-grey flank, a few broad dark-grey patches beside small matrix islands (Nital), and black matrix etch pits that touch the band (Vilella; bounded by the 1.35-point noise floor).
   - The two Q980_9h_AC Overviews: the light tone follows the visible shells. Part of the shell lies outside the label in places and is not counted; a few thin false strips sit on edges of carbides with no shell.
   - The other heat-treated Detail fields: as reported (not resolved, or 0.6 points), and the overlays agree.
4. **16:42, a post-run diagnostic added (not a fixed choice):** the "black core" of the band, meaning band pixels darker than half-way between the band's median grey level and the lower reference level. It shows how much of the as-cast band is soft flank: 10.05 of 13.35 points (Nital) and 8.06 of 8.88 (Vilella) are black core. Figure text was made clearer (what is carbide and what is matrix in each crop, captions wrapped, a dark box behind the scale bar). This is presentation only; the fields and crops are the fixed ones.
5. **Reruns at 16:43:16, 16:44:40 and 16:45:45** gave the same numbers for every fixed choice; the code is deterministic. The last run wrote the delivered files.
6. The earlier estimate of "about 4 and 7 points" for the shell: the pilot gives 3.32 and 6.15 for the light interior (the outer 4 px of the label left out) and 5.80 and 9.46 for the whole label (blurred edges counted as light everywhere). The rim rule here gives 5.01 and 8.92, between the two.
