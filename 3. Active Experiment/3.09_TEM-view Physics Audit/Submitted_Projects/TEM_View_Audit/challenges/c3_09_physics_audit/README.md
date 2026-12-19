# 3.9 Physics audit of TEM-view

> **In one sentence:** we looked for wrong physics in the teaching simulator TEM-view and found two physics errors that can be reproduced; the main one is that the phase shift of the same gold particle grows 16 times when the field of view goes from 10 to 60 nm, while it should not change at all.

| | |
|---|---|
| Status | Two physics findings and one remark, each with evidence and a suggested fix. Not yet reported to the author |
| Data | The simulator itself, through the organisers' kit; published scattering tables and a published holography experiment as references |
| Checked by a microscopist of the team | finding 1: the phase on the particle minus the phase on the support beside it is the usual measure on a real hologram, so the finding stays as it is |

## The problem
TEM-view computes electron microscope images in a browser. Students and algorithms learn from it, so an error in its physics becomes a wrong habit, or a method that works only there. The challenge asks for errors that can be reproduced, with the correct value, their importance and a fix.

## What we did
We read the simulator's formulas, compared them with textbook expressions and published tables, and then checked through the public interface that a user really sees the error.

## Results

![Findings 1 and 2](findings.png)
*Top: one gold particle at four magnifications, same colour scale; it should look equally bright. Bottom left: its phase against the field of view; a correct simulator gives a flat line inside the grey band. Bottom right: how far TEM-view's scattering factors are from the published ones.*

### Finding 1: the phase of a specimen changes with the magnification
Off-axis holography measures the phase that the specimen adds to the electron wave. It is proportional to thickness and inner potential, and has nothing to do with magnification. At 200 kV, focus 0, about 23 Å of gold:

| Field of view (nm) | 10 | 15 | 20 | 30 | 40 | 60 | 80 | Expected |
|---|---|---|---|---|---|---|---|---|
| Phase (rad) | 0.05 | 0.10 | 0.16 | 0.37 | 0.59 | 0.83 | 0.79 | 0.5, always |

- **Expected value.** Tabulated scattering factors give an inner potential of 29.9 V, so 0.5 rad. Measured potentials of gold (16.8 to 32.2 V) give 0.28-0.54 rad. TEM-view is outside this range on both sides.
- **Cause.** Every atom is drawn as a Gaussian of fixed height whose width is never below 0.6 pixels (`projectMaps` in `js/physics.js`). With pixels larger than 0.5 Å (field above 11 nm) the area grows with the pixel squared. Read directly from that function, the mean phase of a 4 nm square of gold is 0.061 rad at 10 nm of field and 2.8 at 80 nm: 47 times more. SrTiO3 and graphene behave in the same way. A later step limits the phase and hides part of this.
- **Importance.** A thickness or potential measured by holography depends on the magnification. The same phase enters TEM images, and a method tuned at one field meets a different specimen at another.
- **Fix.** Keep the sum of each Gaussian constant, then set the scale once from a table. The limit on the phase must be raised or removed.

### Finding 2: electron scattering factors have the wrong size and shape
TEM-view / table (Lobato and Van Dyck), in Å, with s = sin θ / λ:

| | s = 0 | s = 0.2 | s = 0.4 per Å |
|---|---|---|---|
| C | 1.40 / 2.51 | 1.23 / 1.46 | 0.84 / 0.61 |
| Si | 2.81 / 5.84 | 2.48 / 2.59 | 1.70 / 1.02 |
| Au | 11.8 / 10.6 | 10.4 / 7.0 | 7.3 / 4.0 |

C, Si, Ti and Sr are about half as strong as they should be at small angles (oxygen is 13 % low, gold 11 % high). At s = 0.4 all six elements tested are 1.4-1.8 times too strong. A second table (Kirkland) agrees with the first within 2 %.

This changes the *extinction distances*, the depths over which the beam is exchanged between reflections (200 kV, nm):

| | Si 111 | Si 220 | Si 400 | Au 111 | Au 220 | SrTiO3 110 |
|---|---|---|---|---|---|---|
| TEM-view | 117 | 96 | 122 | 17.9 | 23.1 | 81 |
| From the table | 79 | 99 | 166 | 23.0 | 35.1 | 71 |

- **Importance.** In silicon the 111 reflection is the strongest; by TEM-view's own functions it would be 220. With textbook extinction distances, a thickness read from diffraction fringes would come out a third too small (Si 111) or half too large (Au 220).
- **Fix.** Use a published table (a few numbers per element). The extinction distance, ξ_g = π V_c / (λ γ F_g) (`extinction` in `js/physics.js`), has 3.7 where theory has π; the code comment says the scale was set by hand on Au 111.

### Remark (not a physics error): every "new" specimen is the same one
A noise-free image of gold on carbon, before and after the command for a fresh specimen, and in a newly started microscope, is identical (largest difference exactly zero): the carbon grain comes from a fixed random seed. A method can learn this one film by heart; changing the seed with each fresh specimen avoids it.

The two findings and the remark are also written in the organisers' report template, one each, in `REPORTS.md` (not sent to anyone).

## Why we believe it
- Finding 1 and the remark were measured through the official kit and the numbers were obtained again for this page; finding 2 was recomputed with freshly downloaded tables.
- In finding 1 the resolution of the hologram also gets worse at large fields (4 to 33 Å). Blur spreads the phase of a small particle and lowers it, so it cannot explain the growth.

## Limits and open doubts
- **Finding 1** rests on the phase not being constant, not on the exact 0.5 rad. In very small particles the measured potential scatters and can be higher.
- **No full reference simulation.** We compared with tables and with one experiment, not with a complete calculation of the same gold atoms (for example with abTEM). Its curve should be flat; if it were not, finding 1 would need revision.
- **Finding 2** was checked on the functions, not on a simulated diffraction pattern. The thickness errors are calculated, not observed.
- **Looked right, not tested:** wavelength, interaction constant, aberration function, envelopes and focal spread were only read in the code.

## How to run it
Clone the [kit](https://github.com/Advanced-EM/TEM-view-hackathon-2026) and [TEM-view](https://github.com/Advanced-EM/TEM-view) (at commit 54f8bba, the `TEMVIEW_COMMIT` set in the kit's notebooks; needs Node.js 20) into `ext/` at the repository root. Put `lobato.json` and `kirkland.json` from abTEM (`abtem/parametrizations/data`) in a folder. In this folder:

- `python audit.py`: finding 1 and the remark.
- `python reference.py FOLDER`: finding 2.
- `node probe.mjs ../../ext/TEM-view`: the simulator's own functions.
- `python figure.py FOLDER`: the figure.

All four were run again for this page from a copy of the folder, a few seconds each. Saved outputs of the first and third command: `audit_output.txt` (finding 1 and the remark) and `probe_output.txt`.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- TEM-view and kit: R. dos Reis, Northwestern University.
- Tables: [Lobato and Van Dyck 2014](https://doi.org/10.1107/S205327331401643X), and Kirkland, as stored in [abTEM](https://github.com/abTEM/abTEM).
- Phase of small gold particles by holography at 200 kV, with earlier values: [Popescu et al. 2007](https://doi.org/10.1103/PhysRevB.76.235411).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
