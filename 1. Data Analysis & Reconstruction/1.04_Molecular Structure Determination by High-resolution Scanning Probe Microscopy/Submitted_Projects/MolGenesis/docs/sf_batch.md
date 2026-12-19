# MolGenesis | Sulfur and fluorine series

Each archive has 100 simulated flexible CO HR-AFM scans on one scaffold. The first 80 are ten matched panels. Each includes H, F, CF3, SH, SCH3, OCF3 and SO2CH3. The eighth target is CHF2 in panels 00–02 and 06–07, and SO3H elsewhere. The sulfonic acid is modeled in its neutral, protonated form. Sulfur in a thiophene scaffold is separate from the target label. Every panel fixes the target carbon, other substituents, nominal pose and scan protocol. H leaves the target unsubstituted. Panels 00–02 share conformers at 0°, −6° and +6° tilt. Panels 03–04 change the site while keeping a spectator group. Use canonical SMILES to distinguish positional isomers from symmetry equivalents. The other panels include isolated, crowded and multifunctional edges.

There are 16 additional scans of panel 00 for F, CF3, SH and SO2CH3. For each, the same coordinates and charges are scanned at 0.25 and 0.50 N/m (60 pm) and at 50 and 70 pm (0.34 N/m). The shared baseline is 0.34 N/m and 60 pm. Four more scans are relaxed rotamers with an optimized target dihedral difference of at least 90° from their paired base.

These batches use panels 06–07 and 08–09 as pairs. Within each pair, the target carbon, other attachment sites, azimuth and tilt are fixed. Panels 06–07 swap F and SH. Panels 08–09 swap CF3 and SCH3. Selecting opposite target groups yields two positional isomers with the same molecular formula and different connectivity. This tests whether a model can assign a group to the correct position. The series index identifies these samples in swap_pairs.csv.

The five batches use perylene (232, train), dibenzothiophene (233, train), benzothiophene (234, validation), pentacene (235, test) and thiophene (236, train). Use the same scaffold splits across releases. Sulfur and fluorine use PPAFM radii 2.00 and 1.75 Å, respectively.

## Load a stack

After extracting the ZIP, run this from the directory containing manifest.csv.

```python
import csv
from pathlib import Path
import numpy as np

with open("site_labels.csv", newline="", encoding="utf-8") as f:
    labels = list(csv.DictReader(f))
sample = Path(labels[0]["sample_id"])
df = np.load(sample / "df_clean.npy", allow_pickle=False)
assert df.dtype == np.float32 and df.shape[0] == 16
```

- Raw Δf is in Hz. Order is (height, row, column) along (+z, +y, +x), closest first. Display with origin="lower". XY spacing is 0.18 Å. The 128 × 128 grid spans 22.86 Å between extreme pixel centers. Larger grids expand in steps of 16 pixels at fixed spacing. Read the actual origin and shape from metadata.json.
- Closest support heights are 6.8 to 8.3 Å at 0.1 Å steps, relative to the carbon-equivalent Lennard-Jones envelope. Oscillation centers are one amplitude higher. PPAFM amplitude is peak-to-peak travel. The unrelaxed O is 4 Å below the support.
- RDKit ETKDGv3 and converged MMFF94 with explicit H, core principal plane aligned to a common atom-indexed scaffold frame, no flattening. PPAFM uses LJ, MMFF94 point charges, dz2 (−0.025), flexible CO and Fz2df for an isolated molecule without a substrate or screening. Cantilever 1800 N/m, 30300 Hz, radial stiffness 20 N/m. Full settings, software versions, pose, sites, charges and heights are in each metadata.json. config.json gives defaults, designs.json records each case.
- df_exp.npy is a separate synthetic noisy stack (PSF σ 0.65 px, row flicker 0.012, detector noise 0.018). atomic_disks.npy is the normalized projected heavy-atom target. structure.xyz and structure.sdf share atom order, coordinates in Å and explicit H. Previews and galleries are for inspection.
- manifest.csv retains the complex-batch schema. Join site_labels.csv on sample_id. site_group refers only to the first attachment. site_index and group atom indices are zero-based in the SDF. fixed_groups lists other sites. row_px and column_px are floating pixel coordinates of the target carbon in the panel's H control, on the current grid. outward_x and outward_y give a unit vector away from the core. anchor_shift_A measures displacement after relaxation. base_id pairs variants, h_control identifies the H reference.
- For a known-site task use the common frame to sample a patch. Never input filenames, labels, atomic targets, graph information, per-sample geometry shifts, ordered row indices or exact H differences constructed from the true input. Shuffle rows. Evaluate on whole held-out scaffolds or partition by canonical SMILES across all archives before augmentation. Keep all variants of a graph together. Repeated graphs across panels and older datasets are intentional. Evaluate the 80 balanced baseline scans separately from the control variants. These are synthetic data, with no experimental identification implied.
