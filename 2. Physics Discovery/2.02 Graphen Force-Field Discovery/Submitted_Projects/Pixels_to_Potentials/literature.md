# Literature and Valency MCP search log

All references were found with the [Valency MCP](https://docs.valency.io/) literature search.

## Search log

| Date | Query | Key hits | Effect on the project |
| --- | --- | --- | --- |
| 15 Dec | Substitutional Si in graphene: out-of-plane buckling, Si–C bond length (DFT, STEM) | Hofer 2018; Nieman 2017 | Explains the short projected Si–C length; adds the Si-height step |
| 15 Dec | Extracting interatomic potentials from atomically resolved microscopy | Chakraborty 2020; Valleti 2019; Vlcek 2017; Nobakht 2020; Gienger 2016 | Chakraborty 2020 is the closest prior work; defines what we must add |
| 15 Dec | Si dopant dynamics in graphene under electron irradiation | Susi 2014; Tripathi 2018 | Motion is beam-driven: T_eff is an effective parameter only |
| 15 Dec | Precision of atom positions in HAADF-STEM | den Dekker 2013; Van Aert 2002; De Backer 2016 (StatSTEM) | Justifies explicit localisation-noise correction |
| 15 Dec | MACE-MP-0 foundation potential | Batatia et al. | Chosen as independent validation model |
| 15 Dec | Dataset source paper | Kalinin et al. 2021 | Correct author list for the dataset |

## References

- Kalinin, Dyck, Jesse, Ziatdinov. Exploring order parameters and dynamic processes in disordered systems via variational autoencoders. Sci. Adv. 7, eabd5084 (2021). [arXiv:2006.10267](https://arxiv.org/abs/2006.10267)
- Chakraborty et al. Reconstruction of the interatomic forces from dynamic STEM data. J. Appl. Phys. 127, 224301 (2020). [arXiv:2002.05689](https://arxiv.org/abs/2002.05689)
- Valleti et al. Inversion of lattice models from the observations of microscopic degrees of freedom (2019). [arXiv:1909.09244](https://arxiv.org/abs/1909.09244)
- Vlcek et al. Knowledge extraction from atomically resolved images. ACS Nano (2017). [PubMed 28953356](https://pubmed.ncbi.nlm.nih.gov/28953356/)
- Nobakht et al. Reconstruction of effective potential from statistical analysis of dynamic trajectories (2020). [arXiv:2002.12193](https://arxiv.org/abs/2002.12193)
- Gienger et al. Reconstructing interaction potentials in thin films from real-space images. Phys. Rev. E 93, 043306 (2016). [arXiv:1505.03011](https://arxiv.org/abs/1505.03011)
- Hofer et al. Direct visualization of the 3D structure of silicon impurities in graphene (2018). [arXiv:1809.08946](https://arxiv.org/abs/1809.08946)
- Susi et al. Silicon–carbon bond inversions driven by 60-keV electrons in graphene. PRL 113, 115501 (2014). [arXiv:1407.4274](https://arxiv.org/abs/1407.4274)
- Tripathi et al. Electron-beam manipulation of silicon dopants in graphene. Nano Lett. (2018). [PubMed 29945442](https://pubmed.ncbi.nlm.nih.gov/29945442/)
- den Dekker et al. Estimation of unknown structure parameters from high-resolution (S)TEM images: what are the limits? Ultramicroscopy (2013). [PubMed 23820594](https://pubmed.ncbi.nlm.nih.gov/23820594/)
- Van Aert et al. Optimal experimental design of STEM measurement of atom column positions (2002). [PubMed 11942646](https://pubmed.ncbi.nlm.nih.gov/11942646/)
- De Backer et al. StatSTEM. Ultramicroscopy (2016). [PubMed 27657649](https://pubmed.ncbi.nlm.nih.gov/27657649/)
- Batatia et al. A foundation model for atomistic materials chemistry (MACE-MP-0). [arXiv:2401.00096](https://arxiv.org/abs/2401.00096)

## Background-reading session (15 Dec)

13 further Valency queries; full log in [`literature/valency_query_log_background.md`](literature/valency_query_log_background.md),
BibTeX for 14 papers in [`literature/background_refs.bib`](literature/background_refs.bib).

Reference values used for calibration and validation:

| Quantity | Value | Source |
| --- | --- | --- |
| C–C stretching stiffness | ≈ 43.8 eV/Å² (k = 2Da², our derivation) | Kalosakas et al. 2013, [arXiv:1211.5095](https://arxiv.org/abs/1211.5095) |
| Si–C bond length (DFT) | 1.762 Å | Nosraty Alamdary et al. 2017, [arXiv:1704.08019](https://arxiv.org/abs/1704.08019) |
| Si height above lattice plane (DFT, far-field reference) | 1.676 Å | Nosraty Alamdary et al. 2017 |
| Si–C bond length (tilted STEM / theory) | 1.68 ± 0.07 Å / 1.74 Å | Hofer et al. 2018, [arXiv:1809.08946](https://arxiv.org/abs/1809.08946) |
| Si flip barrier | ≈ 1.1 eV | Susi et al. 2014, [arXiv:1407.4274](https://arxiv.org/abs/1407.4274) |

New references: Kalosakas 2013; Nosraty Alamdary 2017; Dyck et al. 2018, [arXiv:1804.03729](https://arxiv.org/abs/1804.03729);
Tripathi et al. 2018 preprint, [arXiv:1712.08755](https://arxiv.org/abs/1712.08755).
