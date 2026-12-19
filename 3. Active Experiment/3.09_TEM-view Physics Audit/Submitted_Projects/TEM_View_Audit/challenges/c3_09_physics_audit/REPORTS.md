# Reports in the organisers' template (one per finding)

Filled from the README of this folder only; nothing here is new. Nothing has been sent to anyone.

---

# Finding: the phase of a specimen depends on the magnification (field of view)

**Team:** UCMerced-Team
**TEM-view commit:** 54f8bba (the `TEMVIEW_COMMIT` of the kit's notebooks)

## Reproduce

```bash
# kit and TEM-view cloned into ext/ (see "How to run it" in README.md), then in this folder:
python audit.py                       # findings 1 and 3, through the kit
node probe.mjs ../../ext/TEM-view     # the simulator's own functions (projectMaps)
```
Settings: 200 kV, focus 0, about 23 Angstrom of gold, noise-free; only the field of view changes (10 to 80 nm). The wrong number is the phase of the particle minus the phase of the carbon beside it.

## What should happen

Off-axis holography measures the phase the specimen adds to the wave. It is proportional to thickness and inner potential and does not depend on magnification. Tabulated scattering factors give an inner potential of 29.9 V, so 0.5 rad; measured potentials of gold (16.8 to 32.2 V) give 0.28-0.54 rad. TEM-view gives:

| Field of view (nm) | 10 | 15 | 20 | 30 | 40 | 60 | 80 | Expected |
|---|---|---|---|---|---|---|---|---|
| Phase (rad) | 0.05 | 0.10 | 0.16 | 0.37 | 0.59 | 0.83 | 0.79 | 0.5, always |

Read directly from `projectMaps`, the mean phase of a 4 nm square of gold is 0.061 rad at 10 nm and 2.8 at 80 nm (47 times more); SrTiO3 and graphene behave in the same way. A later limit on the phase hides part of this. Figure: `findings.png`, top and bottom left.

## How much it matters

A thickness or potential measured by holography depends on the magnification, and the same phase enters TEM images: a method tuned at one field meets a different specimen at another. Uncertain: we did not compare with a complete simulation of the same atoms (for example abTEM); the claim rests on the phase not being constant, not on the exact 0.5 rad.

## Suggested fix (optional)

In `js/physics.js`, `projectMaps`: every atom is a Gaussian of fixed height whose width is never below 0.6 pixels, so with pixels above 0.5 Angstrom (field above 11 nm) the area grows with the pixel squared. Keep the sum of each Gaussian constant and set the scale once from a table; raise or remove the limit on the phase.

---

# Finding: electron scattering factors have the wrong size and shape

**Team:** UCMerced-Team
**TEM-view commit:** 54f8bba

## Reproduce

```bash
python reference.py FOLDER     # FOLDER holds lobato.json and kirkland.json from abTEM (abtem/parametrizations/data)
node probe.mjs ../../ext/TEM-view
```
The numbers that are wrong are the scattering factors of TEM-view against the table, and the extinction distances computed from them (200 kV).

## What should happen

TEM-view / table (Lobato and Van Dyck 2014), in Angstrom, s = sin(theta)/lambda:

| | s = 0 | s = 0.2 | s = 0.4 per Angstrom |
|---|---|---|---|
| C | 1.40 / 2.51 | 1.23 / 1.46 | 0.84 / 0.61 |
| Si | 2.81 / 5.84 | 2.48 / 2.59 | 1.70 / 1.02 |
| Au | 11.8 / 10.6 | 10.4 / 7.0 | 7.3 / 4.0 |

C, Si, Ti and Sr are about half as strong as they should be at small angles (oxygen 13 % low, gold 11 % high); at s = 0.4 all six elements tested are 1.4-1.8 times too strong. A second table (Kirkland) agrees with the first within 2 %. Extinction distances (nm):

| | Si 111 | Si 220 | Si 400 | Au 111 | Au 220 | SrTiO3 110 |
|---|---|---|---|---|---|---|
| TEM-view | 117 | 96 | 122 | 17.9 | 23.1 | 81 |
| From the table | 79 | 99 | 166 | 23.0 | 35.1 | 71 |

Figure: `findings.png`, bottom right.

## How much it matters

In silicon the 111 reflection is the strongest; by TEM-view's own functions it would be 220. With textbook extinction distances a thickness read from diffraction fringes would come out a third too small (Si 111) or half too large (Au 220). Uncertain: checked on the functions, not on a simulated diffraction pattern; the thickness errors are calculated, not observed.

## Suggested fix (optional)

Use a published table (a few numbers per element) in the scattering-factor function. The extinction distance, xi_g = pi V_c / (lambda gamma F_g) (`extinction` in `js/physics.js`), has 3.7 where theory has pi; the code comment says the scale was set by hand on Au 111.

---

# Finding: every "new" specimen is the same one

**Team:** UCMerced-Team
**TEM-view commit:** 54f8bba

## Reproduce

```bash
python audit.py     # finding 3: image before and after the fresh-specimen command, and in a newly started microscope
```
Noise-free image of gold on carbon; the wrong result is that the largest difference between the images is exactly zero.

## What should happen

A fresh specimen should have a new carbon grain. In TEM-view the carbon grain comes from a fixed seed, so the image is identical after the command for a fresh specimen and in a newly started microscope.

## How much it matters

A method can learn this one film by heart and score well without learning anything about a microscope. One of our own solutions (3.7) uses the fixed specimen, and says so; in 3.8 we trained on random films instead. Students would not notice; someone building an algorithm on the twin would.

## Suggested fix (optional)

Change the seed with each fresh specimen in the simulator code, and keep the current fixed one as an option for lessons.
