# Kikuchi Workbench

One local program for a measured FluCam Kikuchi pattern and the theory of its crystal. **Load the image and a CIF file, and read how far the crystal is tilted off the [110] zone axis and which stage moves Δα and Δβ bring it there.**

1. **Measured**: load a pattern. The program finds the [110] zone axis and gives the tilt off the axis and the stage moves Δα and Δβ, with quality checks and cross-checks by two other methods.
2. **Theory**: load a CIF file (or choose Al<sub>x</sub>Ga<sub>1−x</sub>As). The program calculates the Kikuchi bands of that crystal.
3. **Compare**: the calculated pattern is fitted to the measured one and laid over it. The page gives Δα, Δβ and the tilt from this fit, and shows band by band whether theory and image agree.

Everything runs on this PC. Files are read in memory and never stored or sent anywhere.

## What the three numbers mean

| Number | Meaning |
|---|---|
| Tilt | Angle between the beam and the zone axis: how far the crystal is off the axis, whatever the direction |
| Δα, Δβ | Stage moves that remove this tilt, counted from the tilt at which the image was taken. Seen from the on-axis setting, the stage now stands at −Δα and −Δβ |
| Target α, β | Shown if you enter the tilt at which the image was taken: that tilt plus Δα and Δβ |

An image holds no stage angles, so absolute α and β can only be given if you enter the tilt at which it was taken. All three numbers follow from the position of the zone axis in the image and the calibration of this FluCam setup alone.

## Start

Double-click **`Start Kikuchi Workbench.bat`**. A window opens and the page appears in the browser (http://127.0.0.1:8770/). Keep the window open while you work; closing it stops the program. If a copy with other program files is still running, for example one started before an update, the program says so and stops: close the old window first. The page of such a copy says the same and takes no file, because page and calculation would not belong together. A browser tab that was left open while the program was replaced is told to reload.

The same by hand, inside this folder:

```powershell
..\.venv\Scripts\python.exe -m workbench --open
```

The program needs Python 3.10 or newer with the packages of `requirements.txt`. The project's `.venv` has them. The folder does not need the rest of the project and can be copied.

## Use

**Left side**

- *1. Measured pattern*: the FluCam `.emi` is best. Its `.tif` export gives the same counts back. A `.png` or `.jpg` of the frame works less reliably. A file that other software turned or mirrored gives moves in a wrong direction, and the program cannot notice a turn by 180°; it reminds you of this for every file that is not the EMI original. The frame must be 512 x 512 px. "Load the example pattern" needs no file.
- *2. Theory*: a CIF file, one of the examples, or the AlGaAs template. Any crystal system is accepted. A primitive cell or supercell of a cubic lattice is converted to the conventional cubic cell, and the page says so.
- *Stage*: the sign of β (assumed, see below) and, if known, the tilt at which the image was taken. With the tilt you also get target angles.

The image and the CIF can be dropped together on either box.

**Measured page.** Tilt, Δα and Δβ with their uncertainty, the cross-checks, the quality checks, crystal directions before and after the move, and nearby zone axes. These values come from the built-in GaAs [110] model. If a check fails, the page says "Zone axis not found" and gives no correction.

**Theory page.** The pattern as this FluCam would show it, for any zone axis, voltage, rotation and tilt. The table lists d, Bragg width, calculated width and |F|² of every band.

**Compare page**

- The pattern of the loaded structure starts where the analysis found [110]. Its position is then fitted to the image without a click. *Tilt and agreement* shows Δα, Δβ and the tilt from this fit, the values of the Measured page beside them, and the verdict.
- If the theory fits only in part, the numbers are shown in the warning colour. If it does not fit, or too few strong bands cross the area for a verdict, none are given. The table of the other zone axes appears only when the theory agrees.
- A placement that you fitted is fitted again when you load another structure. If that fit fails, the page says that the placement comes from the structure loaded before.
- *Theory on top* draws the calculated bands over the measured image. The calculated image can also be faded in or swiped across, and the difference shown.
- Change the placement by typing, by dragging the orange diamond, with *Fit to the image* or with *Find the rotation*. *Use the measured placement* goes back to the measured position without a fit. For another zone axis, or a crystal that is not cubic, the rotation is searched automatically.
- *also fit the scale* and the voltage field change the calculated pattern only. Δα, Δβ and Tilt do not use them: a fitted scale follows the lattice parameter of the structure as much as the camera.
- *Band by band* gives the offset and profile of every band. *Test the zone axes* tries the main zone axes of the crystal at all rotations.
- The picture can be saved as PNG and the comparison as CSV. Both name the tilt from which the moves count, and say so when the result is uncertain.

## How the verdict is reached

Measured and calculated image pass through the same filter and are compared 40 to 130 px from the beam.

- A band **matches** if the profile across it correlates with the calculated one by at least 0.70 and lies within 2.5 px of it.
- Bands with at least 20% of the strongest |F|² count as strong. Only they decide the verdict.

The conditions are checked in this order:

| Verdict | Condition |
|---|---|
| No verdict | fewer than 3 strong bands cross the compared area, whatever the correlation. No correction is given |
| No agreement | fewer than 50% of the strong bands match, or correlation below 0.30. No correction is given |
| Agrees | at least 70% of the strong bands match, and the same theory at wrong rotations reaches at most 65% of the image correlation |
| Partial | anything else. The correction is shown with a warning |

## Evidence

All numbers come from the 15 usable known FluCam files (14 different frames; one frame exists twice). `Unknown/` was never read.

**Measurement.** Δα and Δβ equal `results/report/tables/tilt_corrections.csv` within 0.003°. The geometric solver lies up to about 0.25° from them and the neural network up to about 0.40° (distance in the α–β plane). The HAADF-blocked frames are refused.

**Comparison.** Each structure was placed as the page does it: at the measured position, then fitted in position. The limits above were chosen on these same frames, so this table describes them and does not test them independently. The numbers come from `tests/evidence.py`.

| Theory placed on the image | Agrees | Partial | No agreement | No verdict | Mean correlation | Largest distance of Δα, Δβ from the Measured page |
|---|---|---|---|---|---|---|
| GaAs (a = 5.6533 Å) | 15 | 0 | 0 | 0 | 0.59 | 0.002° |
| Supplied GaAs.cif (a = 5.7502 Å) | 15 | 0 | 0 | 0 | 0.60 | 0.017° |
| Al<sub>0.3</sub>Ga<sub>0.7</sub>As | 14 | 1 | 0 | 0 | 0.60 | 0.011° |
| AlAs | 14 | 1 | 0 | 0 | 0.57 | 0.046° |
| Si | 15 | 0 | 0 | 0 | 0.59 | 0.014° |
| Ge | 15 | 0 | 0 | 0 | 0.57 | 0.011° |
| InAs | 14 | 1 | 0 | 0 | 0.58 | 0.041° |
| NaCl | 8 | 7 | 0 | 0 | 0.50 | 0.149° |
| Al | 13 | 2 | 0 | 0 | 0.46 | 0.150° |
| Cu | 8 | 5 | 2 | 0 | 0.44 | 0.156° |
| Fe (body-centred) | 0 | 11 | 3 | 1 | 0.36 | 0.050° |
| GaAs, 9 wrong zone axes at their best rotation (not fitted) | 1 | 15 | 68 | 51 | 0.27 | |
| GaAs, turned by 45° or 90° (not fitted) | 0 | 0 | 30 | 0 | 0.03 | |
| GaAs, shifted by 3 px (0.13°, not fitted) | 4 | 9 | 2 | 0 | 0.48 | |
| GaAs, shifted by 6, 10 or 20 px (not fitted) | 0 | 0 | 45 | 0 | 0.01 | |

- **Agreement supports the zone axis and the orientation, not the material.** The angles between bands are the same for every cubic crystal.
- Agreement is no proof. One of the 135 wrong zone axes also reached "Agrees", and a theory shifted by 3 px (0.13°) still did in 4 of 15 files.
- Δα and Δβ from a loaded structure stay within 0.02° of the Measured page for GaAs, the supplied CIF, AlGaAs, Si and Ge, and within 0.16° for every structure tried. This is agreement between two fits of the same image, not an independent test of accuracy.
- With GaAs, *Test the zone axes* put [110] first for all 15 files. The next axis reached 55 to 83% of its correlation.
- The fitted scale measures neither the lattice parameter nor the camera. The two cannot be told apart, and the true angular scale is itself only known to 0 to 6%. With InAs (a = 6.058 Å) the fit of the example pattern gives a scale of 0.948. Δα, Δβ and Tilt therefore do not use the fitted scale.

## Confirmed, assumed, unknown

| Statement | Status |
|---|---|
| Both the page (lines) and the server (images) calculate the same theory | Confirmed by tests for cubic, hexagonal and triclinic cells |
| GaAs and AlGaAs structure factors and band profiles equal `src/simulator` | Confirmed by tests |
| Sign of β (pattern moves right as β rises) | **Assumed.** The images cannot decide it; the switch on the left reverses it |
| Sign of α | Assumed: follows the α labels of the calibration sweep, whose size agrees within about 2% |
| No 180° turn and no mirror | Assumed: both give the same bands. The page lists the equivalent solutions |
| 300 kV | Assumed: read from HAADF files of the same session |
| Angular scale | Unknown within 0 to +6% of the EMI value |
| Absolute accuracy on real frames | Unknown. Only the agreement between methods is known |

## Limits

- The measurement is calibrated for this FluCam setup and for patterns within about 5.6° of [110]. It always looks for the [110] pattern of GaAs; the loaded CIF does not change the measured result.
- Corrections are relative moves from the tilt at which the image was taken. Backlash, drift and holder limits are not included.
- Δα, Δβ and Tilt use the calibrated angular scale only. A fitted scale or another voltage on the Compare page changes the calculated pattern, not these numbers.
- All angles assume 300 kV. For an image recorded at another voltage every angle scales with the electron wavelength (27% larger at 200 kV), and the voltage field of the Compare page does not correct this.
- An image that was turned or mirrored on its way here (possible with a PNG, a JPG or a TIF saved again by other software) gives moves in a wrong direction. A turn by 180° cannot be seen in the pattern, so the program can only remind you of it.
- The crystal directions before the move depend slightly on an entered tilt: the in-plane rotation is calibrated on the zone axis, and the α and β rotations do not commute. For the example pattern they turn by 0.2° about the zone axis at α = 5° and by 1.2° at α = 30°, β = 25°, and the table of nearby zone axes turns with them. This turn does not enter Tilt, Δα or Δβ, which do not use the in-plane rotation. (Δα and Δβ do change a little with an entered tilt for another reason, the coupling of α and β in the stage model; the page shows the move from zero tilt beside them.)
- The tables of zone axes list indices up to 3. A higher-index axis that you type, such as [4 2 1], is compared but not listed.
- The calculated image is an approximate band model, not a full dynamical simulation. Band positions are physical; grey levels are a guide. Coupling between bands, thickness, absorption and HOLZ lines are missing.
- Scattering factors are tabulated for Al, Ga and As only. Every other element uses a formula (Thomas–Fermi); for Al, Ga and As it would be 5 to 41% too high at small angles. It ranks bands but gives no accurate contrast. The page names the elements concerned.
- The cross-checks use their own calibration, fitted to the file-name tilts of known frames. They are independent methods, but not independent data.
- Structures up to 800 atom positions and 25 Å per cell edge. Large cells are slow (about 40 s for the first picture at 25 Å).

## What was merged

| Part | Comes from | Here |
|---|---|---|
| Measurement: upload, zone axis, checks, stage moves, directions | `zone_axis_finder/` with `src/kikuchi_align` and `src/simulator` | `workbench/` (`decode`, `imaging`, `fitting`, `bandmodel`, `optics`, `stage`, `calibration`, `analysis`, `server`), `static/js/measured.js` |
| Cross-checks: geometric solver and neural network | `Kikuchi Line Identification for On-Axis Alignment Code.zip` | `workbench/solver.py`, `workbench/network.py`, `models/` (trained weights copied, nothing was trained) |
| CIF reader, lattice, projection, band geometry | `viewer/` | `static/js/` (`cif`, `crystal`, `linalg`, `electron`, `projection`) |
| Any crystal system, overlay, comparison, verdict, zone-axis test, export | new | `workbench/crystal.py`, `workbench/compare.py`, `static/js/` (`theory`, `theorypage`, `comparepage`, `view`, `profile`) |

Neither the zip nor `zone_axis_finder/` reads CIF files; that part came from `viewer/`.

Left out on purpose: the training code, the batch scripts and notebooks of the zip, and from the viewer the list and family modes, the diagnostics panel, the CSV comparison, flips and the stereographic projection. The originals are unchanged and still work.

## Tests

Inside this folder:

```powershell
..\.venv\Scripts\python.exe -m pytest                  # everything, about 7 minutes
..\.venv\Scripts\python.exe -m pytest -m "not slow"    # without the analysis of all known frames
```

| File | Checks |
|---|---|
| `test_engine.py` | crystal model against `src/simulator`, stage moves rebuilt with scipy, the way from a pixel to a stage direction written out again, the same report as `zone_axis_finder`, stored calibration against the result tables, file decoding |
| `test_frames.py` | all known frames against the report table, refusals, verdicts, tilts from a loaded structure, tilts that do not depend on a fitted scale or the voltage, a structure with too few bands, fit, rotation search, zone-axis test |
| `test_server.py` | who may call the server, bad requests, starting the program, a copy with other program files, handing the address to the browser, the `.bat` file with a stand-in for the browser |
| `test_browser.py`, `unit.js` | the page in headless Chrome or Edge: CIF reader, geometry against the engine, the whole way from upload to export, values withheld for a theory that cannot be checked or for stage settings that cannot be read, refused images |

Tests that need the project's data are skipped when this folder is used alone.

## Data

`examples/FluCam CCD -518 +329.tif` is an unchanged copy from the hackathon data set: R. E. Diaz, *Kikuchi patterns*, Zenodo, doi:10.5281/zenodo.25202751, CC BY 4.0 (as stated in the README of the zip). `examples/GaAs_supplied.cif` is the supplied `GaAs.cif`; the other two CIF files come from `viewer/examples/`.
