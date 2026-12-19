# The 16 challenges: checklist

Human-readable copy of the briefings. Machine-readable source: [`challenges.json`](challenges.json)
(all 16 verified word for word against the live briefing pages, 2026-12-15). Code table: `src/microscopy/challenges.py`.

## Same for every challenge

- **Type:** measure. Type one number in SI units (metres, or a bare ratio).
- **Start state:** far from stage centre, severe column misalignment, defocus, tilt, scan rotation. Target may be outside the first field.
- **Budget:** 600 s wall clock (server-measured, minus time waiting on the engine page), 180 writes, **1 attempt, no restart.**
  Writes = control changes, button presses, the submission. Waiting does not count.
- **Clock:** simulated, about 1 s per s, runs only while the run page is attached and open.
- **Score:** `1000 * q * exp(-t / 500) - 50 * alarms - 100 * (attempt - 1)`, never below 0.
  q = 1 for exact, 0.5 at the tolerance. Wrong answer = 0.
- **Locked:** autoBrightness, autoCB, autoContrast, autoFocus, autoLens, autoSource, autoStig, autoStigCentre,
  clearHistory, load, misalign, seed, specimen, unload.

## The list (tightest tolerance first)

| # | Id | Specimen | Measure | Unit | Tol. | Done |
|---|----|----------|---------|------|------|------|
| 1 | `um-pic-grating-pitch` | photonic | Centre-to-centre pitch of adjacent grating coupler teeth | m | 1% | [ ] |
| 2 | `um-mems-pitch` | soimems | Centre-to-centre distance between adjacent **moving** fingers (skip the fixed finger between them) | m | 1% | [ ] |
| 3 | `um-lens-diameter` | metalens | Outside diameter of the circular pillar metalens | m | 1% | [ ] |
| 4 | `um-asic-pad` | asic | Full side length of one square Al bond pad, **including metal under the passivation** | m | 1.5% | [ ] |
| 5 | `um-lens-period` | metalens | Row spacing of the uniform square test lattice beside the lens, along a principal axis | m | 1.5% | [ ] |
| 6 | `um-mems-width` | soimems | Width of one electrode finger on the comb | m | 2% | [ ] |
| 7 | `um-asic-m4-width` | asic | M4 track width in the stepped passivation window (4th band from left at zero stage + scan rotation) | m | 2% | [ ] |
| 8 | `um-pic-spiral-pitch` | photonic | Centre-to-centre spacing of adjacent turns of the buried spiral waveguide under the metal heater | m | 2% | [ ] |
| 9 | `um-asic-m3-width` | asic | M3 track width (3rd band from left at zero rotation) | m | 2.5% | [ ] |
| 10 | `um-mems-gap` | soimems | The **narrower** of the two gaps beside a moving finger | m | 3% | [ ] |
| 11 | `um-pic-grating-duty` | photonic | Duty cycle: raised (unetched) tooth width / pitch | ratio | 3% | [ ] |
| 12 | `um-lens-pillar-diameter` | metalens | Top diameter of one pillar in the uniform test field beside the lens | m | 3% | [ ] |
| 13 | `um-tilt-height` | soimems | True height of an electrode finger, base to top (correct for tilt projection) | m | 3% | [ ] |
| 14 | `um-asic-m2-width` | asic | M2 track width (2nd band from left at zero rotation) | m | 4% | [ ] |
| 15 | `um-pic-cladding` | photonic | Oxide wall height / SiN waveguide block height in the cladding window, both from the buried oxide | ratio | 4% | [ ] |
| 16 | `um-asic-m1-width` | asic | M1 track width (1st band from left at zero rotation) | m | 4% | [ ] |

## By specimen

- **soimems (4):** mems-width, mems-pitch, mems-gap, tilt-height
- **photonic (4):** grating-pitch, grating-duty, spiral-pitch, cladding
- **asic (5):** pad, m1, m2, m3, m4 width
- **metalens (3):** lens-diameter, lens-period, pillar-diameter
