# Open SPM datasets and blind-tip-reconstruction code

Updated: 2026-12-15. Source: web survey by a subagent on PC 2, 2026-12-15 (one pass, not re-checked by us).
**V** = the subagent opened the page, API or archive; **U** = from a search snippet or memory. Nothing here was
downloaded into the project or loaded in Python yet. Licences must be re-read before anything is published.

Purpose: real images per sample type for the generalisation figure, and existing code for tip estimation
(context: [Auburn tip emulator](auburn-tip-emulator.md)).

## Datasets by sample type

| Type | Dataset | Licence | Format, size | Note |
|---|---|---|---|---|
| Gratings, lithography | doi.org/10.34808/129s-9c66 (TGQ1 grating) | CC BY-NC | NT-MDT `.mdt`, 3 scans | V |
| | zenodo.org/records/13744336 (TGX1 contact-AFM movie) | CC BY | `.h5`, 100x100 px | V |
| | zenodo.org/records/25200872 (grating under 60 scan conditions, Asylum Jupiter) | CC BY | 672 MB, format unchecked | V |
| | data.nist.gov/od/id/mds2-4056 (SiC staircase) | NIST | 4 trace/retrace `.txt` height maps | V |
| Single biomolecules | github.com/matsunagalab/ColabBTR `data/afm/` (`knot.npz`, `triangles.npz`, `dna_origami/height_nm.npy`) | CC BY | numpy, heights in nm | V; pixel size unchecked |
| | github.com/AFM-SPM/TopoStats `tests/resources` (`minicircle.spm`, `plasmids.spm`, ...) | repo GPL/LGPL, no data licence | `.spm`, `.ibw`, `.jpk`, `.asd`, `.gwy` | V; loader AFMReader |
| Many small objects | zenodo.org/records/15147607 (DNA origami on mica) | CC BY | `.jpk`, Bruker `.spm`, 436 MB | V; count unknown |
| | zenodo.org/records/17350453 (Au nanoparticle / polymer films) | CC BY | about 7 `.jpk` | V |
| | doi.org/10.34808/5rzc-8404 (Ni nanoparticles) | CC BY | 569 kB zip | V |
| Small molecules | zenodo.org/records/12752751 (pentacene/Cu(111) STM, 5 K) | CC BY | Createc 2007 format, 12 MB | V; loader fiddly |
| | zenodo.org/records/3693324 (molecular tilings on Ag(001), STM) | CC BY | 482 MB, format unchecked | V |
| | zenodo.org/records/10562769 (camphor HR-AFM) | CC BY | `.npy`, frequency shift, not height | V |
| Atomic | zenodo.org/records/16887158 (HOPG on a **Nanosurf NaioSTM**) | CC BY | 5 raw `.nid`, 128 px, 0.8-3.3 nm | V (archive listed) |
| | zenodo.org/records/10443995 (WSe2) | CC BY | 438 `.sxm` (9.3 GB) + 2,280 `.npy` crops | V |
| | doi.org/10.34808/xk25-9c74 (HOPG STM) | CC BY-NC-SA | `.mdt`, 4.6 MB | V |
| Tip condition | doi.org/10.34808/eyjz-2153 ("Destruction of AFM probes") | CC BY | `Set11.mdt`, 24 raw scans of a TGT1 tip characteriser with worn NSG30 probes plus a new one | V; best real hit for tip wear |
| | doi.org/10.34808/x8ak-ar50 (worn probes on a tip characteriser) | CC BY-NC | `.mdt`, 10 images | V |
| | zenodo.org/records/25115513 (synthetic 60-condition benchmark with true surfaces and tips) | CC BY | 4 MB | V |
| | iop.figshare.com/articles/dataset/9767282 (H:Si(100) STM, six tip-state classes) | CC BY | one 2.6 GB `.mat`, 128x128, probably no physical units | V (API) |
| | huggingface.co/datasets/calamity-CN/STM-bench (Au(111)/Cu(110), "tip problem" label) | CC BY | PNG, no units | V |

- QUAM-AFM (simulated HR-AFM of molecules): Lite version CC BY-NC-SA. U.
- Lithography and microelectronics are thin: simulate them.
- Loading: no Python `.mdt` reader found (open in Gwyddion and export). `.nid`: NSFopen (U).

## Code

| Code | Language, licence | What |
|---|---|---|
| github.com/matsunagalab/ColabBTR | Python / PyTorch, MIT | Masked and differentiable blind tip reconstruction, erosion; ships `single_tip/` and `double_tip/` test arrays. V |
| github.com/matsunagalab/differentiable_BTR | Julia, MIT | Original differentiable BTR. V |
| MDToolbox.jl | Julia, BSD-3 | README does not mention the AFM functions. V (licence only) |
| Gwyddion `tip_blind.c` | C, GPL (from memory) | Villarrubia blind estimation; reachable through pygwy. U |
| github.com/abred/DeepSPM | Python, BSD-3 | Tip-quality classifier, not tip shape. V |

No standalone NumPy port of Villarrubia's algorithm was found. No code was found for the 2024 learned
deconvolution paper (Bonagiri).
