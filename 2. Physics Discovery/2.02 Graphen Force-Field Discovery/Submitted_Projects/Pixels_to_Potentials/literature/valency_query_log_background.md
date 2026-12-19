# Valency query log: background reading for 2.2 (15 Dec 2026)

| # | Tool | Query | Key hits | What it taught us |
|---|------|-------|----------|-------------------|
| 1 | get_paper_by_id (x7) | 2006.10267, 1407.4274, 1809.08946, 2002.05689, 1909.09244, 2002.12193, 2401.00096 | All 7 found | Confirmed titles, venues, DOIs, citation counts; dataset paper authors = Kalinin, Dyck, Jesse, Ziatdinov (Sci. Adv. 7, eabd5084) |
| 2 | search_by_title (author Tripathi) | "Atom-by-atom assembly / directing Si dopants graphene electron beam" | 0 hits | Title guess wrong; switched to semantic search |
| 3 | search_by_title (author Vlcek) | "Knowledge extraction from atomically resolved images" | PubMed 28953356 (ACS Nano 2017, 35 cit.) | Statistical-distance framework for extracting interaction parameters from images |
| 4 | search_by_title (author den Dekker) | "precision atomic column positions electron microscopy" | 0 hits | Switched to semantic search |
| 5 | search_by_title | "StatSTEM quantitative model-based analysis" | PubMed 27657649 (313 cit.) | Standard Gaussian-peak fitting tool reaching best attainable precision |
| 6 | semantic_search_papers (2017-2019) | e-beam manipulation of Si dopants in graphene | 1712.08755 / PubMed 29945442 (Tripathi, Nano Lett 2018); 1708.01523, 1710.09416 (Dyck et al.) | Tripathi model includes vibrations of atoms near the dopant: spring stiffness affects beam-kick rates |
| 7 | semantic_search_papers (2012-2014) | precision of atomic column positions, Cramer-Rao bound | PubMed 23820594 (den Dekker 2013) | Fundamental limit on position precision; motivates noise subtraction |
| 8 | semantic_search_papers | DFT substitutional Si in graphene: Si-C bond length, out-of-plane | 1704.08019 (Nosraty-Alamdary 2017), 1711.07250 (Nieman 2017, Si-C4 non-planar +-0.2 A), 1509.00084 (Ervasti 2015), PubMed 26619146 (Chen 2016, elongated Si-C at edges) | Full text of 1704.08019: DFT Si-C 1.762 A, Si height 1.676 A above lattice plane |
| 9 | semantic_search_papers | C-C bond-stretching force constant in graphene | 1211.5095 (Kalosakas 2013), 0905.3718 (Perebeinos & Tersoff), 1010.5594, 1902.04855 (Lebedeva 2019) | Kalosakas Morse fit: r0 1.42 A, D 5.7 eV, a 1.96 1/A -> k = 2Da^2 ~ 43.8 eV/A^2 (derived) |
| 10 | search_by_abstract_batch (4 queries, FTS only) | Si-C bond length; substitutional Si out-of-plane; buckled sp3 height; bond-stretching eV/A^2 | Only PubMed 26619146 | Abstracts rarely state these numbers; full text needed |
| 11 | find_similar_papers | seed 2002.05689 (Chakraborty) | 1804.03729 (Dyck 2018 single-atom force measurements), 2002.12193 (Nobakht), 1901.09322 (Ziatdinov 2019 Markov transitions of Si), 1801.05860 | Same ORNL group dominates this niche; Nobakht 2020 corrects Dyck 2018 |
| 12 | get_citing_papers | 2002.05689, sorted by year | 5 citers (2 reviews, roadmaps); none redo the analysis | The gap (bulk Si springs with noise/height correction and validation) is open |
| 13 | export_papers_bibtex | 14 papers | 14 entries | Saved (cleaned) as 2.2/lit/background_refs.bib |

Full-text values (read from arXiv PDFs of Valency-returned papers):
- Susi 2014: Si displacement threshold ~13.25 eV; Si flip barrier ~1.1 eV (1.08 eV SI); Si-C3 ~1.02 eV more stable than Si-C4.
- Hofer 2018: Si-C 1.68 +- 0.07 A (experiment) vs 1.74 A (theory); tilt ~18-20 deg.
- Chakraborty 2020: 200 frames, 100 kV, edge Si; pair potentials only; no T value, no noise correction, no Si height, no error bars, no DFT validation; PMF "gives unreasonably large forces".

## 16 Dec additions
| 14 | semantic_search_papers | electron-beam hole growth in graphene: knock-on sputtering of edge C and chemical etching | PubMed 22188561 (Kotakoski 2012, edges less stable; <~50 keV to limit knock-on), 1203.2372 (Meyer 2012, knock-on cross sections, 522 cit.), 2012.03703 (Leuthner 2020, pores grow up to 100x faster at 1e-6 mbar than UHV), 1205.0838 (Ramasse 2012, holes start at Si impurities with oxygen/SiOx) | Explains why holes grow in our movie and why many Si sit at hole edges |

Figure observation (Chakraborty 2020 Fig. 3, read from the arXiv source): their C-C and C-Si potential wells sit near 3.5 A on their axis and are a few meV deep, vs real C-C 1.42 A and ~5.7 eV (Kalosakas Morse D). Useful contrast for the write-up.
Paper figures for the reading notes downloaded from arXiv e-print sources into 2.2/lit/figures/ (arxiv.org allowed in the environment on 16 Dec).
| 15 | semantic_search_papers | Si-C bond stretching force constant and bond length in SiC, valence force field / Tersoff parameters | 1301.2142 (Pastewka 2013 screened bond-order Si-C), PubMed 21386297 (Lucas 2010 EDIP SiC), 1908.11245 (Tanner 2019 VFF; no SiC entry in its tables) | No directly usable Si-C stretch constant in abstracts; Si-C stiffness taken from MACE instead |
| 16 | semantic_search_papers | phonons and local vibrational modes of substitutional Si in graphene, first principles | 2310.08399 (Bao et al. 2023, phonon vortices; Si-projected in-plane DOS peak ~55 meV for Si-C3, validated by vibrational EELS), 1304.7702, 1009.5328 | Gives an experimental-validated vibrational check of the Si-C stiffness (src/si_phonons.py) |
| 17 | semantic_search_papers | systematic softening of universal MLIP potential energy surfaces, underestimated phonons | 2405.07105 (Deng et al. 2024, systematic softening in universal MLIPs incl. MACE-MP-0, 349 cit.), 2412.16551 (Loew 2025, uMLIPs for phonons) | Explains why MACE Si vibration is softer than DFT/vEELS; MACE stiffness treated as a lower bound |
| 18 | semantic_search_papers | elastic constants of 3C-SiC measured (Brillouin) | PubMed 18352387 (Pestka 2008: film vs bulk literature c11 = 386, c12 = 136, c44 = 254 GPa) | Experimental reference for the bulk SiC check of MACE's Si-C stiffness |

## 17 Dec additions (reference checks for the final report)
| 18 | search_by_title | abTEM ab initio TEM image simulation | PubMed 37645137 (Madsen & Susi, Open Res Europe 2021, 384 cit.) | Citation for the multislice check (Step 16) |
| 19 | search_by_title | U-Net convolutional networks | 1505.04597 (Ronneberger 2015) | Citation for our atom finder architecture (Step 19) |
| 20 | semantic_search_papers | deep learning to locate atoms in STEM, trained on simulated images | 1802.03008 (Madsen 2018), 1801.05860 (Ziatdinov 2017 ACS Nano, graphene Si), 2207.10173 (Wei 2023 benchmark) | Prior DL atom finders; ours is trained only on simulated frames at our measured noise and checked on the twin |
| 21 | semantic_search_papers | iterative Boltzmann inversion from radial distribution functions | 1410.1853 (Moore 2014, multistate IBI), 2603.12081 (Coquand 2026, direct BI) | Citation for the textbook route we test in Step 20 |
| 22 | get_paper_by_id (x6) | 2310.08399, 2405.07105, 2401.00096, 1809.08946, 1704.08019, 2002.05689 | All found; titles, authors, venues confirmed | Every report reference checked against Valency before submission |
