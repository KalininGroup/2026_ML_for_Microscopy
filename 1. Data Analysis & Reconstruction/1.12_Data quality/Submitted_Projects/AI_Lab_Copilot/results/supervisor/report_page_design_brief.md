# Scan quality report page: design brief for variant f

Reference: `report_page_mock.png` and `report_page_mock.py` in this folder (the script runs as is; copy numbers from it).

## Page and grid
- Figure 7.2 x 4.05 in (16:9), white, saved at 300 dpi. Smaller than version e (12 x 7.2) on purpose: the same point sizes are then 1.7 times larger relative to the page.
- Margin 0.26 in. Positions in inches (one helper converts). Baselines: kicker y = 3.74, headline y = 3.40, footnote y = 0.14.
- Body from y = 0.40 to 3.22 (height 2.82), two columns with a 0.30 gutter:
  - left 2.82 wide (42 % of the body width): the whole scan, square.
  - right 3.56 wide (53 %): sketch (height 1.56), a hairline, then a row 1.06 high: cut-out (1.06 square) and, right of it, the result and tip text.

## Type
- Family `["Segoe UI", "Arial", "DejaVu Sans"]` through `rc_context({"font.family": ...})`. Two weights only: regular and bold.
- Headline 16 bold. Hero number (15 nm in the bottom row) 22 bold. Numbers in the sketch 12.5 bold.
  Labels 9 regular (kicker, "structure height", "noise", "feedback lag", "smallest / reliable detail", 200 nm).
  Tip statement 10 bold. Small print 7.5 (footnote, "radius at most", "tip", "scan", "wide = tall", "narrow = low", 15 nm on the cut-out bar).
- All text in ink or grey. No coloured text: the coloured mark next to a number carries the meaning.

## Colour roles (fixed)
- Ink `#1a1a1a`: text, real structure (height arrow, 15 nm bracket), scale bars, cut-out frame. Grey `#5c5c5c`: small print. Hairline `#c9c9c9`.
- Blue `#1f6fd0`: the recorded line and the noise arrow. Light blue `#bcd6f5` at alpha 0.7: the noise band.
- Orange `#d55e00`: feedback lag only (arrow and leader). Blue and orange pass the colour-blind check (protan delta E 26.6).
- Sample: fill `#e3ddd3`, outline `#7d756a`. Tip: `#4d4d4d`.
- The frame on the scan is ink 1.2 pt over white 2.6 pt; the cut-out has an ink 2.4 pt frame. No blue in the images.

## The sketch (axes x 0..106, y -12.5..22.5, no ticks, no frame)
- Scale: `k = 10 / signal_nm` units per nm, so the wide bump is always 10 units tall.
- Real surface: raised-cosine bump at x = 41, half-width 15, height 10; a second bump at x = 92, half-width 6,
  height `hypot(noise_nm, tracking_nm) * k` (as tall as both errors together). Fill down to the floor.
- Recorded line: surface smoothed by a first-order lag (constant 3 units), then delayed; the delay is found by
  bisection so that the largest gap behind the wide bump equals `tracking_nm * k` (cap 8 units). See `trailing()`.
- Noise band: recorded line plus and minus `noise_nm * k`. Blue double arrow across the band at x = 9 (flat part),
  label left-aligned above it: "0.07 nm" / "noise".
- Structure height: ink double arrow inside the wide bump from base to summit; label above the summit: "0.20 nm" / "structure height".
- Feedback lag: orange double arrow between surface and recorded line where the gap is largest, thin orange leader down into the sample,
  label there: "0.10 nm" / "feedback lag". Tip (triangle 6.4 x 10.5 units, "tip" in white): apex on the recorded line at that x; grey arrow and "scan" right of it.
- Detail width: two dotted ink lines at the feet of the narrow bump, ink double arrow between them, "15 nm" above.
- Two grey captions inside the sample: "wide = tall" under the wide bump, "narrow = low" under the narrow one.

## Text, verbatim
- Kicker: `Scan quality  |  <name>`. Headline: the verdict, for example "To improve this scan: scan slower or raise the gain."
- Bottom row: "15 nm" with "smallest" / "reliable detail" in two lines to its right; below: "No sign of a blunt tip", then "radius at most 40 nm".
- Scale bars: "200 nm" on the scan, "15 nm" on the cut-out, both an ink bar on a white plate, bottom left.
- Footnote: "Judged from this one scan, without a reference. Sketch, not to scale."
- Keep the existing fallbacks of version e ("not measured", "none", "tip shape: hardly known") in the same places.

## Removed from version e, and why
- Three of the five bumps and the ripple train: two bumps (wide and tall, narrow and low) carry the whole idea.
- Half-sentences ("the recorded line jitters", "the tip trails the surface", "finer detail is lost in the errors", "real surface", "magnified", "(sideways)"): the drawing shows them; they belong in the slide or report caption.
- Slanted leader lines, coloured numbers, DejaVu Sans, the 12 x 7.2 in canvas with empty areas: every label now sits next to its arrow.
- The tip statement above the sketch (it floated; now a line in the result row) and "Heights are typical values (rms)" (goes into the report caption).

## At 9 cm width (factor 0.49)
- Survive: headline (7.9 pt), hero 15 nm (10.8 pt), the four sketch numbers (6.1 pt), the tip statement (4.9 pt, just). With effort: the 9 pt labels (4.4 pt).
  Do not survive: the 7.5 pt small print and the footnote. Nothing essential is in small print.

## Do not
1. Do not add a third bump, a legend, or a sentence inside the sketch. A new fact goes into the caption of the slide or report.
2. Do not colour text or add a colour: ink, blue (recorded, noise), orange (lag) are the whole set.
3. Do not enlarge the canvas or lower a size from the type scale to make something fit; shorten the text instead.
