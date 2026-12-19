# `validation/`: MACE-MP-0 reference geometry for a heavy atom (Si) in graphene

Independent reference for Challenge 2.2: what a substitutional Si (SiC₃ site) looks like when
the relaxed 3-D structure is **viewed from above**, as STEM sees it. Computed with the universal
machine-learning potential MACE-MP-0 (trained on PBE DFT). The Quantum ESPRESSO (PBE) check of the same
site runs in Colab (`QE_Si_graphene_Colab_v3.ipynb`, in Drive `Validation_DFT_MLIP/`).

## Run

```bash
pip install mace-torch ase numpy scipy pandas matplotlib
python run_mace.py        # lattice constant, 5x5 + Si relaxation, rigid scans -> geometry.json, scan_*.csv, Si_graphene_5x5_relaxed.xyz
python scan_relaxed.py    # in-plane scans with the lattice relaxed            -> scanrelax_*.csv
python data_nn.py ../../data/3DStack13-1-coord.npy   # nearest-neighbour distances in the STEM data -> data_nn.json, cc_px.npy, sic_px.npy
python fig.py             # Fig_MACE_vs_STEM.png, stiffness.json

# after the QE runs in Colab (files in Drive Validation_DFT_MLIP/DFT_QE/):
python compare_qe.py SiG.out --scan QE_SiC_scan.csv   # qe_vs_mace_vs_stem.md/.json, Fig_QE_MACE_STEM.png
```

CPU only; `run_mace.py` takes a few minutes.

## Results (MACE-MP-0 medium, 5×5 supercell, 50 atoms, 1 Si)

| Quantity | Value |
|---|---|
| Graphene a₀ / C–C | 2.471 Å / 1.427 Å |
| Si–C bond, 3-D | 1.805 Å |
| Si height above the graphene plane | 1.54 Å (nearest C at 0.67 Å) |
| **Si–C seen from above (projected)** | **1.581 Å = 10.07 px** |
| Si–C if the Si were forced flat | 1.674 Å |
| Buckling energy (flat → buckled) | −1.18 eV |
| Si in-plane curvature, lattice frozen | **22.5 eV/Å² → ħω = 57.8 meV** (vibrational EELS measures 55 meV, Hage 2020) |
| In-plane curvature, relaxed lattice (rigid-atom scan) | Si 6.8 eV/Å², C 23.3 eV/Å² |

**Comparison with the STEM data** (loader `src/frametoforce/`, frames 1–32, strict SiC₃ sites, no overlapping
detections): projected heavy-atom–C = **1.593 Å** median (n = 103), against 1.581 Å for buckled Si and 1.674 Å
for flat Si. The image is consistent with the buckled site; it does not identify the element.

## Caveats

- `data_nn.py` is the first, unfiltered analysis: it mixes all heavy-atom sites (median 1.60 Å). Use
  `src/frametoforce/` for anything quantitative.
- The "stiffness" numbers come from moving one atom with the lattice relaxed; they are model curvatures, not
  measured ones. Do not compare them with spreads in the frames (Report 2: the spread is localization error and beam
  damage).
- Empirical and ML potentials can overestimate the buckling; the 1.54 Å height must be checked against QE before it
  is quoted.
