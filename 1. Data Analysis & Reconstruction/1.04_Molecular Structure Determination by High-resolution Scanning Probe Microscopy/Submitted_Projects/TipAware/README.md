# TipAware: side groups of meteoritic molecules from HR-AFM, with honest uncertainty

**Challenge 1.4** (Eric Altman, Yale; Percy Zahl, BNL) · Pedro A. Guzmán-Cacua and D. Aragón Giraldo · contact: pedroguzmanchem@gmail.com

We test candidate chemical structures against constant-height Δf stacks and Δf(z) point spectra of molecules from the
Murchison meteorite (CO-tip non-contact AFM). The focus is on side groups slightly out of the aromatic plane. Every
result carries its uncertainty, or the reason it cannot be estimated.

## Deliverables

| File | What it is |
|---|---|
| [`deliverables/slides.pdf`](deliverables/slides.pdf) | Presentation (11 main slides, backup and references) |
| [`deliverables/summary_2pages.pdf`](deliverables/summary_2pages.pdf) | Two-page summary |
| [`figures/`](figures/) | Every figure in the slides, each produced by a script in `scripts/` |
| [`notebooks/03_machine_learning.ipynb`](notebooks/03_machine_learning.ipynb) | Machine learning, step by step: design, out-of-domain validation, calibration, known molecules, the four pre-set criteria and the descriptor head |
| [`notebooks/02_method_and_results_molecule4.ipynb`](notebooks/02_method_and_results_molecule4.ipynb) | Template-matching method, synthetic test, the site of molecule 4, point spectra, PTCDA |
| [`notebooks/01_stacks_and_height_map.ipynb`](notebooks/01_stacks_and_height_map.ipynb) | The measured Δf stacks, their noise and drift, and a simulator-free height map |

## Main results

![Workflow](figures/flujo_en.png)

- **Molecule 4 (site R): no single group is assigned.** H, NH₂ and OH tie within the spread between heights;
  {H, NH₂, OH, SH, CHO, CN} are not excluded; bulky groups (ethyl, OCH₃, COOH) fit worse. The answer is a
  distribution, not a single group, and no probabilities are reported because they are not calibrated.
- **Validated before use.** Simulation vs simulation: right group in 82 % of cases with a charged tip, 64 % with
  another conformation (probabilities then uncalibrated). Known molecules measured with the same instrument (TOAT,
  H₂Pc on Au(111)): the true structure ranks first in 12/12 face–amplitude combinations; S and sp³ CH₂ are rejected,
  O vs NH and N vs CH are not separated.
- **Why the tie.** Separation between groups divided by how much one group changes with tip stiffness and rotamer:
  NH₂–OH 0.7 (not separable). Atom by atom, measured Δf follows the DFT electron density 3 Å above the molecule
  (Spearman 0.86), not the element.
- **Better physics.** Pauli repulsion from the DFT density (ppafm full-density model) fits measured TOAT better
  (ZNCC 0.84 vs 0.74). With DFT electrostatics added, all pairs at the site separate in simulation (NH₂–OH 2.4), but
  on the measured stack H and OH still tie: the real tip is not calibrated.
- **Machine learning.** A hierarchical classifier (presence, shape, attached atom, group) trained on simulated images
  and tested on a tip or conformer it never saw does not beat matching the right simulation (exact group, charged tip:
  0.49 vs 0.83). It ranks the true atom first on measured TOAT and H₂Pc (in effect one image each), but by the rule
  fixed before running (`configs/ml.yaml`) it gives no probabilities for molecule 4.
- **Other molecules.** Same workflow, no code changes: the proposed skeleton of molecule 2 fits (0.43) and its
  tentative OH is compatible but not distinguishable from H; molecules 13 and 1 do not fit (< 0.3), so their sites
  are not interpreted.

| | |
|---|---|
| ![](figures/fdbm_en.png) | ![](figures/nb02_sitio_M4_en.png) |
| ![](figures/p14_detectabilidad_en.png) | ![](figures/moleculas_en.png) |
| ![](figures/ml_en.png) | ![](figures/ml_descriptores_en.png) |

**What would settle it:** a tip calibrated on a known molecule measured the same day, electrostatic contrast (KPFM or
two-tip maps), the adsorption geometry on the metal, and point spectra on the site itself.

## Data (not redistributed)

- Murchison HR-AFM dataset, Zenodo 18891055 (CC-BY), GXSM format. Download into `data/raw/zenodo_18891055/` and check
  checksums with `python scripts/fase1_manifest.py` (compares with `data/raw/MANIFEST.csv`).
- Known molecules (PTCDA, H₂Pc, TOAT) shared by the organisers (BNL Box), unpacked into `data/raw/bnlbox_2026/`;
  checksums in `data/processed/bnlbox_2026_MANIFEST.csv`.

## Install and run

```bash
conda env create -f environment.yml   # numpy, scipy, RDKit, ASE, xTB, ppafm 0.4.1, pytest
conda activate afm
pytest -q tests
```

ORCA 6.1.1 and Multiwfn are installed separately (DFT/QTAIM layer only).

| Folder | Content |
|---|---|
| `src/afmstruct/` | Package: GXSM readers, Δf(x, y, z) stacks, simulation, registration and scoring, DFT cubes, plotting |
| `configs/` | All parameters (YAML); seeds are fixed in `configs/simulacion.yaml` |
| [`scripts/`](scripts/README.md) | One script per step, indexed by pipeline stage in `scripts/README.md`; the header of each says what it reads and writes |
| [`results/tables/`](results/tables/README.md) | Tables behind every number and figure; naming and versions in `results/tables/README.md` |
| `notebooks/` | Executed notebooks (read tables and figures; they do not recompute). Built by `scripts/construir_cuadernos_en.py` |
| `tests/` | Unit tests |

Order: `p1_construir_pilas.py` (stacks) → `p2_senuelos.py` (decoys) → `p2_variantes_sitio.py`,
`p3_recuperacion_sintetica.py` (group library, synthetic test) → `p4_aplicacion_sitio.py` (site on the measured
stack) → `p7`–`p9` (point spectra) → `p10` (PTCDA) → `p11`–`p15` (known molecules, atom descriptors, detectability)
→ `p17`, `p18` (DFT electrostatics) → `p20_fdbm.py` (full-density model) → `p21_ml_sitio.py` (classifier) → `fig_*.py` (figures).
Script and module headers are in English; inline comments, some identifiers and table column names are in Spanish; figures and deliverables are in English.

## License

Code under the MIT license (`LICENSE`). The Murchison and BNL data are not redistributed; see their sources.
Reference article: Frye-Jones et al., *Planet. Sci. J.* 7, 213 (2026), doi:10.3847/PSJ/ae9a8d.
