# Graphene force-field discovery: a walk through the calculation

This is the working record of challenge 2.2. It starts from the two NumPy files, explains what they can and cannot support, and then follows the measurements, the PBE scans, and the MACE curves in the order they were actually done. Every number below is one we computed. Paths are on this machine.

The challenge asks for a quantitative interaction law, U(r) or F(r), for the Si–C bond and ideally for C–C as well, each checked against something that did not produce the curve. The reference paper is Valleti, Ziatdinov, and Kalinin, Science Advances 7, eabd5084 (2021).

## 1. What a force field means here

U(r) is the energy of a bond as a function of its length. F(r) = −dU/dr is the force. Near a minimum the useful form is a spring,

U(r) = ½ k (r − r₀)² ,

F(r) = −k (r − r₀) ,

with r₀ in Å and k in eV/Å². A stiffer bond has a larger k. Published C–C stretches in graphene sit between 25 and 45 eV/Å². That range is the yardstick for everything below.

One curve is not enough. A silicon with three carbon neighbours is a different bond from a silicon sitting on the rim of a hole. Each motif gets its own r₀ and k. The microscope records a projection onto the image plane, so a buckled silicon is compared to the movie through its in-plane length, not through the three-dimensional bond.

## 2. The two files

Both live in `data/` next to `graphene_force_field_discovery.ipynb`.

| File | What it is |
|---|---|
| `3DStack13-1-exp.npy` | The HAADF movie |
| `3DStack13-1-coord.npy` | Atom positions and species labels |

Load them with the system that has NumPy. On this machine that is `/home/Ubuntu/repro_venv/bin/python3`. The default `python3` does not have NumPy.

```python
import numpy as np

images = np.load("data/3DStack13-1-exp.npy")
raw = np.load("data/3DStack13-1-coord.npy", allow_pickle=True)
coords = raw[()]
```

`allow_pickle=True` is required. The coordinate file is not a numeric array.

### 2.1 The movie

`images` has shape `(50, 512, 512, 1)` and dtype `float32`. The values run from 0 to 1. Axis 0 is the frame, axes 1 and 2 are row and column, and the last axis is a single channel. Frame 0 is `images[0, :, :, 0]`.

The instrument is a Nion UltraSTEM 200, 100 kV, high-angle annular dark field. Each frame is an exposure of about 33.5 seconds. That number matters later: a vibration that takes a fraction of a picosecond is averaged away long before the frame ends.

The notebook text mentions a 16 nm field of view. Do not use that number. The lattice itself is the ruler, and it says the field is 8.04 nm across. Section 4 shows the arithmetic.

### 2.2 The coordinates

`raw` is a 0-dimensional object array. `raw[()]` unwraps it into a Python dict. The keys are the integers 0 through 49, one per frame. Each value is a `float64` array of shape `(N, 3)`:

| Column | Meaning |
|---|---|
| 0 | Row, in pixels, into the matching frame |
| 1 | Column, in pixels |
| 2 | Class. 0 is carbon. 1 is silicon. |

Frame 0 has 2042 rows, of which 14 are silicon. The last frame has 1363 atoms. The count falls because the beam damages the sheet and atoms leave the field, and because the detector misses atoms near holes. Raw silicon labels wander between 14 and 29 per frame. Most of those extra labels do not survive the test in section 6.

There is no fourth column. There is no height, no energy, no force, and no identity that persists from one frame to the next. Two rows with class 1 in neighbouring frames are not yet the same atom. That has to be established.

Holes and the bright amorphous silicon patches are already masked out of the coordinates. No listed atom sits inside those regions. The images still show them.

### 2.3 A first look, in pixels

The nearest carbon–carbon distances in an unregistered frame cluster near 9 pixels. Half a bond is about 4.5 pixels. The Bravais lattice vector of graphene is √3 times the bond, about 15.7 pixels. Those three lengths control the tracking:

- A drift larger than half a bond makes a nearest-neighbour match lock onto the wrong atom.
- A search window of ±8 pixels can correct that drift and still cannot reach the next lattice copy.

## 3. Why the movie cannot be the force field

The obvious move is Boltzmann inversion. If the bond lengths were thermal samples at temperature T, the histogram P(r) would satisfy

U(r) = −kT ln P(r) + constant,

and a Gaussian of width σ would be a spring with

k = kT / σ² .

At 300 K, kT is 0.02585 eV. The C–C histogram is 0.089 Å wide, so that formula returns 3.25 eV/Å². The published stretch is 25–45 eV/Å². The inverted spring is 8 to 14 times too soft.

The reason is the exposure. A bond with k = 25 eV/Å² vibrates by 0.032 Å, and one with k = 45 eV/Å² by 0.024 Å. A 33.5 s frame averages those vibrations into a point. Whatever width is left in the histogram is localization error and leftover distortion, not temperature. Section 8 measures that directly.

So the movie is a ruler for lengths. The energy scale has to come from a calculation, and the movie is then the test of that calculation.

## 4. The plan, and why it is this plan

Three stages, each answering a question the previous one cannot.

1. **Measure.** Put the movie in angstroms, remove the drift, keep silicon that is really silicon, and report bond lengths by coordination. This is `analysis/tiled.py`.
2. **Test the inversion.** Show, with the measured widths, that −kT ln P is not the force field. This uses the same script.
3. **Compute U(r).** A symmetric scan for each motif. PBE on the primitive graphene cell, because that cell is exact and cheap. A foundation machine-learned potential, MACE-OMAT-0, for the silicon motifs, because those cells are large and the GPU was busy. PBE scans of the same silicon cells are running now, so the silicon stiffness can be checked by the same functional that produced the C–C curve.

Dispersion is left off on purpose. A PBE-D3 rerun is reserved for one question only: how high the threefold silicon buckles. It is not a replacement for these curves.

Fourfold silicon is not a fitted motif. The movie has two such observations. Both PBE and MACE, asked to relax a substitutional silicon with one neighbour deleted, turn that cell into a flat four-coordinate site near 1.9 Å. The structure is real and rare. The populations the movie actually contains are threefold silicon and silicon at a hole edge.

## 5. Step by step: from pixels to angstroms

Run the measurement with

```bash
cd "/home/Ubuntu/2026_ML_for_Microscopy/2. Physics Discovery/2.2 Graphen Force-Field Discovery"
export MPLCONFIGDIR=/tmp/mplconfig
mkdir -p /tmp/mplconfig
/home/Ubuntu/repro_venv/bin/python3 -m analysis
```

`MPLCONFIGDIR` is required because the home Matplotlib directory is not writable in this environment. The script writes `results/phase_a.md`, `results/phase_a.json`, and the figures in `results/figures/`.

### 5.1 The scale

Graphene’s C–C bond is 1.42 Å. In the coordinates the nearest-neighbour carbon peak sits at 9.04 pixels. Therefore

scale = 1.42 / 9.04 = 0.1571 Å per pixel,

and a 512-pixel frame is 512 × 0.1571 = 80.4 Å = 8.04 nm across. Every length in the rest of this note uses that scale. The notebook’s 16 nm field is not used.

### 5.2 Why one global shift fails

The first attempt registered each frame with a single image phase correlation and then matched atoms. It looked plausible and it was wrong. The image shift and the shift of the atom coordinates disagreed, because the lattice and the holes alias a global correlation. After that “correction” only about 64% of atoms had a partner, the worst frame kept 21%, and the localization width came out as NaN. A NaN then leaked into a summary sentence that claimed the noise accounted for 100% of the width, because in Python `min(1.0, NaN)` is 1.0.

The drift is also not one translation. On clean patches the local shift is 1 to 4 pixels, and it changes across the field.

### 5.3 The registration that is actually used

`analysis/tiled.py` ignores the image and follows the coordinates.

For each consecutive pair of frames it lays down a 4×4 grid of tiles. In each tile it searches shifts on a coarse 1-pixel grid, then refines the best shift to 0.25 pixel, and keeps the shift that puts the most atoms onto an atom in the next frame within 1.8 pixels. A tile is kept only if at least 45% of its atoms land. The surviving tile shifts are interpolated across the field with a linear interpolator, and the fields are chained back to frame 0.

The search window is 7.5 pixels. That is past half a bond, so a real drift of 5 or 6 pixels is recovered, and it is short of the 15.7-pixel lattice vector, so the match cannot hop to the next cell.

What that produces:

- The frame-to-frame step has a median size of 0.45 Å.
- The same step already differs by 0.22 Å from one side of the field to the other.
- After the local shift, half the atoms have a partner within 2.2 pixels. The worst frame keeps a quarter.
- Tracks that run all 50 frames do not exist. The analysis does not invent them.

Figures: `results/figures/drift.png` and `results/figures/counts.png`.

## 6. Which silicon atoms are real

A silicon label is kept only when, after the tile shift, another silicon lies within 2.2 pixels (0.35 Å) on the next frame. About four labels per frame survive. There are 202 such confirmations in the whole movie.

Labels that do not repeat are mostly carbon that the classifier called silicon. Leaving them in pulls the Si–C peak down onto 1.42 Å, which is the carbon bond, not the silicon bond. `results/figures/silicon_overlay.png` shows one frame: the stars are the repeated labels, the crosses are the rejected ones.

## 7. Bond lengths and coordination

Neighbours are counted inside 1.823 Å. That radius is the valley between the first and second C–C peaks, so it separates the bonded shell from the next shell.

| Class | Rule | Count | Length | Ratio to 1.42 Å |
|---|---|---|---|---|
| C–C, the ruler | the peak itself | — | 1.42 Å | 1 |
| All repeated Si–C | any repeated silicon | 202 confirmations | 1.603 ± 0.010 Å | 1.129 ± 0.007 |
| Threefold | three carbons, and no gap between them wider than 150° | 68 | 1.540 ± 0.013 Å | 1.084 |
| Edge | fewer carbons than that | 114 | 1.627 ± 0.014 Å | 1.145 |
| Fourfold | four carbons | 2 | not used | — |
| Other | the rest | 2 | not used | — |

The ± is the standard error of the frame-by-frame medians. It says how stable the centre of the peak is. It is not the width of the bonds. The pooled Si–C histogram peaks at 1.600 Å and has a Gaussian width of 0.251 Å. The C–C histogram is 0.089 Å wide.

“Edge” mixes two things: a silicon that really sits on a hole, and a silicon whose third neighbour fell outside the 1.82 Å shell. That ambiguity comes back in section 14, when the calculated edge length sits just outside the shell.

Figures: `results/figures/bond_lengths.png` and `results/figures/silicon.png`.

## 8. The inversion, with the arithmetic written out

kT at 300 K is 8.617×10⁻⁵ × 300 = 0.02585 eV.

C–C histogram width σ = 0.08923 Å.

k_inverted = 0.02585 / (0.08923)² = 3.25 eV/Å².

A real spring of stiffness k vibrates with σ = sqrt(kT / k):

- k = 25 eV/Å² gives σ = 0.032 Å.
- k = 45 eV/Å² gives σ = 0.024 Å.

Both are smaller than the histogram, and both are averaged away by a 33.5 s frame.

The direct noise measurement uses atoms that do match across a frame. After the tile shift, the scatter of a bond is 0.126 Å. That number still contains whatever warp the tile did not remove, so it is an upper bound on localization error. It is already larger than the 0.089 Å histogram. The width of the histogram is accounted for without any thermal motion.

Figure: `results/figures/inversion.png`.

The conclusion of phase A is narrow and firm. The positions of the peaks are measurements. The widths are not energies.

## 9. Where the energy comes from

Two calculations, used for different jobs.

**UrsaDFT-PW**, the December 2025 build at `/home/Ubuntu/Ursa-XAS/UrsaDFT-PW`, for the C–C curve and for the silicon scans that are still running. It is a plane-wave PAW code. The datasets are JTH2. Carbon and silicon both list 25 Ha as the tight wavefunction cutoff. The functional key is `GGA-PBE`. Spin is a boolean, `spin_polarisation`, not an `nspin`. Energies in `ursadft_results.json` are in Hartree. The curve uses the free energy.

The binary does not run on the host. It runs in the container `ursadft-pw:dev`, with the source tree mounted at its host path because the PAW root is compiled in as that path. The launcher is `dft/launch.sh`. One case is a directory containing `input.json` and `structure.extxyz`. The container writes `ursadft_results.json` and, for a relaxation, `relaxed.extxyz`.

**MACE-OMAT-0-medium**, for the silicon curves that are already finished, and as a second C–C curve. The weights are at

`/home/Ubuntu/UrsaMLFF/mlff_model_finetuning/MACE/foundation_models/mace-omat-0-medium.model`

and the Python environment is `/home/Ubuntu/mace_pred/venv` (mace 0.3.15, torch 2.14, ASE 3.29). OMat24 is a PBE training set, so this is the same functional family as the DFT, evaluated by a different method. A two-atom energy takes a fraction of a second on CPU. The GPU was left to the DFT.

## 10. The C–C curve, and the definition of U(r)

A uniform stretch of graphene does not need a large cell. The primitive cell has two atoms and three bonds: each atom has three neighbours, and each bond is shared by two atoms, so 2 × 3 / 2 = 3. Scaling both in-plane lattice vectors by the same factor scales every bond by that factor. Fractional coordinates stay on the honeycomb, so a single SCF at each volume is the relaxed energy of that bond length.

The bond length is a / √3, with a the lattice constant. The vacuum along z is 18 Å. The boundary conditions are periodic in the plane and open along z (`coulomb_truncation: "2D"`). That kernel has forces and no stress, so a cell relaxation cannot use it. The scan does not need the stress. Ions do not need to move: the honeycomb is fixed by symmetry, and the forces on the finished points are numerical noise.

Settings for the production scan: wavefunction cutoff 25 Ha, dense cutoff 350 Ha, k-points 12×12×1, no spin, no dispersion, Fermi–Dirac smearing at 300 K. The dense cutoff is 350 Ha because 100 Ha leaves the carbon pseudo-core form factor ringing into the vacuum. The solver warns that this biases a slab by about 10⁻⁴ Ha per atom. The primitive cell is cheap enough to avoid that.

Bonds shorter than 1.32 Å overlap the carbon compensation spheres by more than 5%, and the solver refuses them. A uniform stretch does not dissociate one bond anyway. The window is 1.32 to 1.68 Å, fifteen points, denser near 1.42 Å.

Per bond,

U(r) = (E(r) − E_min) / 3 .

A quadratic fit on the points within 0.05 Å of the lowest sample gives

r₀ = 1.425 Å , k = 46.0 eV/Å² .

A Morse fit of the whole window gives 1.424 Å and 44.9 eV/Å². Its well depth is an extrapolation past 1.68 Å, where the energy is still climbing, so the depth is not a dissociation energy. The stiffness is the number to keep. It sits at the stiff end of the published 25–45 eV/Å² band, and it is about fourteen times the 3.25 eV/Å² from the histogram.

The points, the fit, and the figure are `dft/cc_scan/curve.json` and `results/figures/cc_curve.png`. Reproduce with `dft/cc_scan.py` followed by `dft/launch.sh` on each `dft/cc_scan/r_*` directory, then `dft/fit_cc.py`.

## 11. Threefold silicon, the geometry

The cell is a 5×5 sheet of the PBE lattice (50 atoms), one central carbon replaced by silicon and started 1 Å out of the plane. Spin-polarized, ions only, cell fixed, k-points 3×3×1, dense cutoff 100 Ha. The dense cutoff is lower than the primitive-cell value because a 50-atom cell at 350 Ha is a different calculation, and the vacuum ringing is nearly constant, so it cancels in an energy difference.

The relaxation converged. The three bonds are equal:

- 1.763 Å in three dimensions,
- 1.613 Å projected onto the sheet,
- the silicon is 1.286 Å above the mean carbon plane, and its three neighbours rise 0.58 Å with it.

The projected ratio to the PBE C–C length is 1.132. The movie’s mixed Si–C centre is 1.603 Å (ratio 1.129) and the threefold class is 1.540 Å (ratio 1.084). The projection matches the mixture and is 0.07 Å longer than the class. Section 14 explains why those are different comparisons.

Outputs: `dft/si3_relax/`. The constrained scan that turns this geometry into a curve is `dft/si3_scan/`. It is running.

## 12. The edge, and the cell that was the wrong edge

The first edge cell was the same 5×5 sheet with one of the three neighbours deleted. The hope was a twofold silicon. It was not. By step 56 of a 60-step limit the silicon was 0.03 Å out of the plane, with four Si–C bonds of 1.90 Å at right angles and the next carbons at 2.65 Å. The largest force was still 1.7×10⁻³ Ha/Bohr, about seventeen times the tolerance, and the energy was still falling. That run is `dft/si_edge_relax/`. It is not a curve.

MACE, given the same starting cell, relaxes it to the same motif: flat fourfold silicon, four bonds of 1.87 Å. Two independent methods agree, and the movie only has two fourfold observations. The reconstruction is kept as a fact about that cell. It is not used as the edge.

The edge that matches the movie’s definition, fewer than three carbons inside the first shell, is a silicon substituted for one carbon on the rim of a hexagonal hole. Each rim carbon keeps two bonds. In a 6×6 sheet of the PBE lattice that cell has 66 atoms and starts with two neighbours at 1.51 Å and nothing else until 2.52 Å. That relaxation is `dft/si_pore_relax/`, queued behind the threefold scan. MACE already relaxed the same motif. Section 13 has that result.

## 13. The MACE curves

`mlip/mace_curves.py` builds the cells with ASE, attaches `MACECalculator` on CPU in float64, and relaxes with LBFGS. A constrained point scales every Si–C vector of the motif by the same factor, holds those atoms fixed with `FixAtoms`, and relaxes the rest. Dividing the energy by the number of bonds that moved (3, or 2 at the edge) puts U on the same per-bond footing as the primitive-cell C–C curve.

Run it with

```bash
cd "/home/Ubuntu/2026_ML_for_Microscopy/2. Physics Discovery/2.2 Graphen Force-Field Discovery/mlip"
export OMP_NUM_THREADS=8
/home/Ubuntu/mace_pred/venv/bin/python3 -u mace_curves.py
```

### 13.1 Carbon, as the check

| | r₀ | k |
|---|---|---|
| MACE-OMAT-0 | 1.421 Å | 51.1 eV/Å² |
| This project’s PBE scan | 1.425 Å | 46.0 eV/Å² |
| Published range | 1.42 Å | 25–45 eV/Å² |

The minima differ by 0.004 Å. MACE is about 11% stiffer than the PBE scan and sits just above the published band, on the same side as the PBE result. That is close enough to trust the model for a geometry, and close enough to treat its silicon stiffness as a prediction waiting on the PBE silicon scans.

### 13.2 Silicon

| Motif | 3D bond | Projected | Height | k |
|---|---|---|---|---|
| Threefold | 1.773 Å | 1.596 Å | 1.31 Å | 40.7 eV/Å² |
| Hole edge | 1.829 Å | 1.829 Å | 0.08 Å | 34.9 eV/Å² |

The edge silicon stays twofold. It does not bridge the hole. The force law near each minimum is again F(r) = −k (r − r₀), with r the three-dimensional bond. The full curves are `mlip/mace_curves.json` and `results/figures/force_field.png`. The short parameter file is `mlip/force_field.json`.

## 14. Comparing a buckled bond to a flat image

The movie never sees the 1.77 Å bond. It sees the projection, and it only counts a neighbour inside 1.823 Å. The Si–C histogram is 0.251 Å wide. A calculated length μ is therefore recorded as the mean of a normal distribution of width 0.251 Å, conditional on the draw falling below 1.823 Å:

E[r | r < 1.823] = μ − σ φ(α) / Φ(α) , α = (1.823 − μ) / σ ,

with φ and Φ the standard normal density and cumulative. Nothing here was adjusted to the movie. σ and the cutoff were fixed in section 7, before MACE was run.

| | Calculated projection | After the shell | Movie |
|---|---|---|---|
| Threefold | 1.596 Å | 1.515 Å | 1.540 Å |
| Hole edge | 1.829 Å | 1.625 Å | 1.627 Å |

The edge equilibrium sits on the cutoff, so only about half of the measured draws fall inside the shell, and those are the short ones. Their mean lands on the movie’s edge class. The threefold bond is inside the shell (about 82% of draws are kept) and the censored mean is 0.025 Å below the class. That is the comparison. The raw 1.83 Å edge length looked wrong only because it was being compared to a sample the cutoff had already truncated.

## 15. A prediction the movie can test

The curves are static. A short Langevin trajectory of the relaxed threefold cell at 300 K, 1 fs steps, asks what thermal motion would look like. After equilibration the projected Si–C length is 1.599 ± 0.014 Å. The histogram is 0.25 Å wide, about eighteen times the thermal width. The movie’s scatter is not temperature. That is the same conclusion as section 8, now as a prediction from the potential rather than as an argument about the histogram.

## 16. The PBE silicon scans that are still running

These are the missing check: the silicon stiffness from the same functional and the same code as the C–C curve.

`dft/run_pbe_parallel.sh` keeps three UrsaDFT jobs on the A100 at once. Each 50-atom point uses about 15 GB, and a separate training job already holds about 8 GB of the 80 GB card. Containers share the host’s shared-memory namespace and each numbers its processes from 1, so two jobs started in the same instant both try to create `/ursadft_0_<pid>_0` and one dies with “File exists”. `dft/launch.sh` now sets a distinct `SLURM_JOB_ID` per launch, which is what the solver puts in that name.

The threefold scan is nine scales, 0.96 to 1.24 times the relaxed 1.763 Å bond. Silicon and its three carbons are fixed. The other 46 atoms relax. Dense cutoff 100 Ha, 3×3×1 k-points, spin on, force tolerance 10⁻⁴ Ha/Bohr, at most 50 ionic steps. The 0.96 point has already converged: 1.692 Å costs 0.096 eV per bond, which is what a stiffness near 40 eV/Å² predicts.

When `dft/si_pore_relax/relaxed.extxyz` exists, the same driver builds `dft/si_pore_scan/` and scans the two rim bonds. `dft/fit_pbe.py` then writes `dft/pbe_silicon.json` with r₀, the projected length, the length the shell would record, and k.

## 17. Reproducing the whole thing, in order

From the challenge directory

`/home/Ubuntu/2026_ML_for_Microscopy/2. Physics Discovery/2.2 Graphen Force-Field Discovery`.

1. Measurements and the inversion test.

```bash
export MPLCONFIGDIR=/tmp/mplconfig
/home/Ubuntu/repro_venv/bin/python3 -m analysis
```

2. The C–C PBE scan. `dft/cc_scan.py` writes one directory per bond length. `dft/launch.sh` runs one. `dft/fit_cc.py` fits r₀ and k.

3. The threefold relaxation is `dft/si3_relax/`, already converged. The scan and the hole-edge cell are what `dft/run_pbe_parallel.sh` is doing.

4. The MACE curves.

```bash
cd mlip
OMP_NUM_THREADS=8 /home/Ubuntu/mace_pred/venv/bin/python3 -u mace_curves.py
```

## 18. Where each result lives

| Path | What it is |
|---|---|
| `results/phase_a.md`, `results/phase_a.json` | Scale, drift, lengths, inversion |
| `results/figures/` | The figures for those measurements, plus `cc_curve.png` and `force_field.png` |
| `dft/cc_scan/curve.json` | The fifteen PBE C–C points and both fits |
| `dft/si3_relax/` | Converged threefold geometry |
| `dft/si_edge_relax/` | The unfinished fourfold reconstruction. Not a curve |
| `dft/si3_scan/`, `dft/si_pore_relax/`, `dft/si_pore_scan/` | The PBE silicon work in progress |
| `mlip/mace_curves.json` | Every MACE energy, the fits, and the 300 K width |
| `mlip/force_field.json` | The three springs, in one file |
| `Graphene_force_field.pptx` | The earlier slide deck. It was written before the MACE curves and still says the silicon scans have not been run |

## 19. What is solid, and what is still a check

Solid:

- The pixel scale, the local drift, and the repeated-silicon cut.
- The bond lengths, with the ± meaning what it says.
- The inversion test. The histogram is not an energy.
- The PBE C–C spring, 1.425 Å and 46 eV/Å², inside the setup of section 10.
- The MACE C–C spring agreeing with that PBE result to 0.004 Å.
- The threefold geometry from both methods: a bond near 1.77 Å, a projection near 1.60 Å, a buckle near 1.3 Å.
- The 300 K width of 0.014 Å against a histogram of 0.25 Å.

Still being checked, or fairly open:

- The silicon stiffness in PBE. MACE says 41 and 35 eV/Å². The scans in section 16 are the check.
- The edge identification. The censored-mean agreement is a consequence of the cutoff and the measured width. It is not a fit, but it does depend on reading the “edge” class as a truncated 1.83 Å bond rather than as a bond whose equilibrium is 1.63 Å.
- Dispersion, and therefore the last word on the buckling height.
- The beam. Atoms leave the sheet over the 50 frames. The potential says what a bond wants to do between frames. It does not simulate the electron beam.
