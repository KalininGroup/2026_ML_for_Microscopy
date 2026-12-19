# Source check with the Valency MCP

Every row of [`sources.md`](sources.md) was looked up with the Valency MCP server (title, ID and abstract searches over its arXiv and
PubMed corpus), checked 2026-12-18. Valency returns each paper's metadata and abstract, not the full text, so a claim is marked
**yes** only when the abstract or metadata states it. Claims about a specific figure, a specific twist angle or a supplementary
detail cannot be seen in an abstract; those rows are marked **partly**, meaning the paper exists and is on the right topic but the
specific detail still needs a look at the paper itself. The verdicts in the table come from Valency alone; a follow-up checked by
hand is listed at the end.

| Source | Found | Link checked | Supports the claim | Note |
|---|---|---|---|---|
| Wong et al., Nature 582, 198 (2020) | yes | [1912.06145](https://arxiv.org/abs/1912.06145), [PubMed 32528095](https://pubmed.ncbi.nlm.nih.gov/32528095/) | partly | Journal ref (Nature 582, 198–202) and DOI 10.1038/s41586-020-2339-0 match. Abstract confirms high-resolution STM of the cascade of transitions with filling. Fig. 1c, the two data-file resolutions and the published twist angle are not visible in the abstract. |
| Oh et al., Nature 600, 240 (2021) | yes | [2109.13944](https://arxiv.org/abs/2109.13944), [PubMed 34670267](https://pubmed.ncbi.nlm.nih.gov/34670267/) | partly | Journal ref (Nature 600, 240–245) and DOI 10.1038/s41586-021-04121-x match; title "Evidence for unconventional superconductivity in twisted bilayer graphene". Abstract is about STM tunnelling/Andreev spectroscopy of superconductivity; it does not mention a cascade map, Fig. 1c or the 1.13° twist angle. |
| Y. Choi et al., Nat. Phys. 17, 1375 (2021), doi:10.1038/s41567-021-01359-0 | yes (preprint) | [2102.02209](https://arxiv.org/abs/2102.02209) | partly | Preprint "Interaction-driven band flattening and correlated phases in twisted bilayer graphene" found (Choi, …, Nadj-Perge; 4 figures). Valency has no journal ref or DOI for it and no PubMed record, so the Nat. Phys. 17, 1375 citation is not confirmed by Valency. Abstract confirms spatially resolved spectroscopy and cascade transitions vs twist angle; the AB-site map in Fig. 4a and its twist angle are not visible. |
| G. Rai, L. Crippa et al., Phys. Rev. X 14, 031045 (2024) | yes | [2309.08529](https://arxiv.org/abs/2309.08529) | partly | Journal ref (PRX 14, 031045) and DOI 10.1103/PhysRevX.14.031045 match; Rai, Crippa, Călugăru, … Wehling. Abstract confirms DMFT on the topological heavy-fermion model with doping-induced cascades. The IPT solver and the 86-point grid are not stated in the abstract. |
| D. Călugăru et al., arXiv:2303.03429 | yes | [2303.03429](https://arxiv.org/abs/2303.03429) | partly | "TBG as Topological Heavy Fermion: II. Analytical approximations of the model parameters" (Low Temp. Phys. 49, 640 (2023)). It is background for the heavy-fermion model that the cascade calculations use, not a paper about cascades itself; "theory background" is fair, but it does not cover cascades directly. |
| L. Crippa et al., Phys. Rev. B 113, L241112 (2026), doi:10.1103/x2mz-hm8y; arXiv:2509.19436 | yes | [2509.19436](https://arxiv.org/abs/2509.19436) | partly | "Interplay between many-body correlations, strain and lattice relaxation in twisted bilayer graphene". Valency lists an APS DOI (10.1103/x2mz-hm8y) but no journal ref, so "Phys. Rev. B" is not confirmed by name. Abstract confirms strain + correlations and STS; CT-QMC, 0.15 % heterostrain, the ±10 meV strain peak and the IPT vs CT-QMC comparison are not visible. |
| Y. Xie et al., Nature 572, 101 (2019) | yes | [1906.09274](https://arxiv.org/abs/1906.09274), [PubMed 31367031](https://pubmed.ncbi.nlm.nih.gov/31367031/) | partly | Journal ref (Nature 572, 101–105) and DOI 10.1038/s41586-019-1422-x match. Abstract covers STM spectroscopy of correlations vs carrier density; tip-induced gating and bias offsets of several meV are not mentioned, so that claim needs the full text/supplement. |
| N. P. Kazmierczak et al., Nat. Mater. 20, 956 (2021), doi:10.1038/s41563-021-00973-w | yes | [2008.09761](https://arxiv.org/abs/2008.09761), [PubMed 33859383](https://pubmed.ncbi.nlm.nih.gov/33859383/) | yes | Journal ref (Nat. Mater. 20(7), 956–963) and DOI match. Abstract states 4D-STEM Bragg interferometry mapping local twist angle and uniaxial heterostrain in twisted bilayer graphene. |
| Cascade Hunters starter kit, github.com/omniscale-ai/cascade-hunters (MIT) | no | none (Valency abstract search for "cascade hunters omniscale-ai": 0 results; comments search timed out) | not checked | Valency indexes papers, not code repositories, so it cannot confirm the repository, its licence or its contents. Not checked another way. |

## Summary

- 8 of 9 sources found; the GitHub repository is outside what Valency covers.
- 1 claim fully supported from the abstract (Kazmierczak et al.); 7 partly (paper exists and is on topic, but figure-level or numeric
  details need the full text).
- Two citation details Valency could not confirm: the Nat. Phys. 17, 1375 reference for Choi et al. (Valency holds only the
  preprint) and the "Phys. Rev. B" journal name for Crippa et al. (only an APS DOI). Both were confirmed by hand afterwards (see
  the follow-up section).
- Worth a second look: Oh et al.'s abstract is about superconductivity, not cascades, so the cascade map in Fig. 1c should be checked
  against the paper. Resolved (see the follow-up section).

## Follow-up by hand (not Valency)

- The Choi et al. journal reference was confirmed on nature.com (s41567-021-01359-0).
- The Crippa et al. reference was confirmed on journals.aps.org (Phys. Rev. B 113, L241112).
- The Oh et al. 2021 Fig. 1c map is the panel the organisers' dataset provides as `experiments/oh2021`, `fig1c`.
