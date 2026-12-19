# Validation: model versus experiment (Hanan Absike)

| File | What it is |
|---|---|
| `20261216_Hanan_Model_vs_Experiment_v2.md` | Frozen validation table for the isolated SiC₃ site. The projected Si–C distance from STEM, QE, GPAW, MACE and the Morse projection is kept separate from the stiffness, which comes only from DFT, EELS and phonons. Also lists departures (SiC₄, edges, pairs) and caveats. |
| `20261217_Hanan_SiC3_Morse_Validation_v4.png` (+ `.pdf`) | **Final figure (v4).** Left: GPAW relaxed Si–C stretch points with a Morse fit where D is a free parameter (r₀ = 1.766 Å, k = 24.2 eV/Å², a ≈ 1.51 Å⁻¹, D ≈ 5.3 eV extrapolated, rms 0.3 meV). Right: projected Si–C from every method, with 95 % CIs for STEM. Supersedes v1–v3 and the illustrative D = 2.5 eV curve. |
| `20261217_Hanan_SiC3_Morse_curve_v4.csv`, `20261217_Hanan_SiC3_validation_points_v4.csv` | Data behind the figure. |
| `20261217_Hanan_SiC3_Morse_Validation_v4.ipynb` | Notebook that makes the figure and the CSVs. |
| `20261217_Hanan_Valency_and_Beam_Damage_Literature_Note_v1.md` | How the Valency literature search was used, and why beam damage limits the frames to equilibrium geometry. |
| `20261216_Hanan_Valency_Zhou_Chen_notes_v1.md` | Notes on Zhou 2012 (PRL) and Chen 2016 (ACS Nano), found with the Valency MCP literature search, with the figure or page for each number. |
| `20261216_Hanan_Literature_Summary_v1.csv` | Papers with relevance ≥ 2 from the Claude Batch API extraction (`notebooks/literature_batch_extraction.ipynb`). |
| `20261216_Hanan_Literature_extraction_notebook_v1.ipynb` | Notebook that builds the CSV from the raw extraction JSON. |

The earlier Morse curve from Report 3 (D = 2.5 eV, k = 14.5 eV/Å²) was illustrative and is superseded by the D-free fit to the GPAW stretch scan.

![Model vs experiment](20261217_Hanan_SiC3_Morse_Validation_v4.png)
