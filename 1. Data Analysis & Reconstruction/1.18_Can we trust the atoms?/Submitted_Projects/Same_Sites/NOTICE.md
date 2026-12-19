# Licences and third-party material

The [MIT licence](LICENSE) covers the original code in this repository, written for Microscopy Hackathon 3 by Rohitdutt Pujari. It does not relicense anything listed here.

| Material | Where | Licence |
|---|---|---|
| Challenge 1.18 starter: finder and scoring rules | `studies/benchmark/evidence/atoms/upstream/`, `studies/benchmark/study/`, `studies/identity/history/`, `studies/pairs/evidence/Learned/` | MIT, © 2026 MIC Hackathon 3 local challenge contributors. The notice is kept beside each copy |
| [ParticleLocSeg](https://doi.org/10.5281/zenodo.10887716) images and weights, H. Eliasson | Experimental frames, synthetic variants and figures derived from them. `studies/method-118/` holds reference coordinates derived from the record's training file, `studies/ensemble-118/` and `studies/wide-118/` hold networks trained on its images, and `studies/score-118/` holds scores of spacings on its experimental frames | CC BY 4.0 |
| First SrTiO₃ stack, [Vasudevan and Duscher](https://zenodo.org/records/8190744) | `studies/uncertainty/`, `studies/reference-swap/`, `studies/repeat-118/`, `studies/equivalence-118/` (derived tables only), `studies/ensemble-118/` (derived tables and one 132 px crop in its figure), `studies/score-118/`, `studies/wide-118/` and `studies/judge-118/` (derived tables only) | CC BY 4.0 |
| Sm-BFO images, [Ghosh et al.](https://doi.org/10.5281/zenodo.4555979) | `studies/cells/` | CC BY 4.0 |
| 500-frame SrTiO₃ series and a repeated-scan series from the same record, [Zhang et al.](https://doi.org/10.18126/1H93-N56I) | `studies/acquisition-check/`, `studies/repeat-118/`, `studies/equivalence-118/`, `studies/ensemble-118/`, `studies/score-118/`, `studies/wide-118/` and `studies/judge-118/` (derived tables only, no images) | As stated in the source record |
| Three HAADF images, [PARADIM record mjbn-ym63](https://data.paradim.org/doi/mjbn-ym63/) | `studies/acquisition-check/` (derived tables only, no images) | As stated in the source record |
| 94 fields, [Wei, Blaiszik, Morgan and Voyles](https://doi.org/10.18126/E73H-3W6N) | `studies/pairs/`, `studies/neighbours/`, `studies/identity/`, `studies/benchmark/Spacing check/evidence/Transfer/Wei-94/`, `studies/ensemble-118/` and `studies/wide-118/` (derived tables only) | CC BY 4.0, as the starter's data notes record it |

Derived crops, converted coordinates, noise variants, filtered images and overlays keep the attribution and conditions of their source. Details and file hashes are in the [data, model and licence notes](studies/identity/Data.md).

The simulations use [abTEM](https://github.com/abTEM/abTEM) and [ASE](https://wiki.fysik.dtu.dk/ase/), which are not redistributed here. The networks in `studies/ensemble-118/` were trained with [PyTorch](https://pytorch.org/), which is needed only to run or retrain them.
