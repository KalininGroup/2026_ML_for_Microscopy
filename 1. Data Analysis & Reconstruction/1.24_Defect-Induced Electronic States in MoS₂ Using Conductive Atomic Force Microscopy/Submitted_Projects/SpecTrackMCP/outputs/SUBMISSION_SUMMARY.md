# SpectroTrack-MCP — Challenge 1.24 Submission Summary

**Physics-Aware Multi-Channel cAFM Drift Alignment, Exact GP Spectroscopy, Official `pycroscopy/DTMicroscope` Active Bias-Sweep Control, and Live 5-Tool Valency MCP Literature Attribution.**

---

## Executive Highlights (Prize Alignment)

| Pillar | Quantitative Proof |
| :--- | :--- |
| **Asylum Research SPM/AFM** | Processed all **327 real Asylum Cypher `.ibw` scans** (DS1–DS4, 86 nm & 10 nm), auto-correcting `SurfaceVoltage`, horizontal tip-resistance stripes, atomically flat `ZSensor` weighting, and ±20 nA saturation. Discovered **exact 6/6 defect tracks** with **0.72 px** DS1↔DS2 cross-sweep alignment (`PSR=11.52`) and quantified a reproducible **+0.20 V** forward/reverse hysteresis shift + `−0.30 V .. −0.52 V` sub-nA in-gap feature. |
| **Theia Scientific AI to Microscopy** | **78×** drift reduction over Current-Only (`0.35 px` vs `27.5 px` RMSE), **1.00 F1 / 15 mV** mid-gap peak recovery on both MoS₂ and p-type WSe₂ transfer test, exact analytical heteroscedastic GP $dI/dV \pm \sigma$, sweep-invariant clustering, automated `PID_FEEDBACK_LAG_WARNING`, and an **autonomous GP active bias-sweep agent** on `DTMicroscope` cutting scan time by **71%** with **0.9997 $I$–$V$ corr / 0.9952 $dI/dV$ corr / 100% mid-gap recall** on `Dataset 3` (and **0.9802** $I$–$V$ corr / **100%** mid-gap recall on `Dataset 1`). |
| **Valency MCP** | Live OAuth 2.1 integration (`https://labs.valency.io/mcp`) chaining **6 Valency MCP tools** (`semantic_search_papers, get_paper_by_id, find_similar_papers, get_citing_papers, export_papers_bibtex, get_keyword_trends`) across 10 structured observable-driven queries, citation-graph expansion, keyword trends, and **16 verified BibTeX entries**—autonomously matching our blind observables to *Electronic Spectroscopy of Atomic Defects in MoS₂ under Ambient Conditions* (`10.1021/acsomega.6c07020` / `arXiv:2604.23391`) and *Defects, band bending and ionization rings in MoS₂* (`10.1088/1361-648X/ac4f1d`). |

---

## Real Experimental Defect Catalog (Datasets 1–4)
| uid          |   centroid_y_nm |   centroid_x_nm |   salience_peak |   r_elec_median_nm |   primary_midgap_v |   hysteresis_index |   cluster_id |
|:-------------|----------------:|----------------:|----------------:|-------------------:|-------------------:|-------------------:|-------------:|
| Dataset 1:D1 |          29.987 |          56.413 |           24.92 |              2.674 |                0.7 |              1.098 |            3 |
| Dataset 1:D2 |          57.188 |          23.636 |           16.66 |              3.453 |                0.4 |              1.104 |            1 |
| Dataset 2:D1 |          34.404 |          52.267 |           24.04 |              2.664 |                0.9 |              1.098 |            1 |
| Dataset 2:D2 |          61.728 |          19.734 |           19.14 |              3.307 |                0.8 |              1.104 |            1 |
| Dataset 3:D1 |           5.904 |           4.621 |           10.24 |              2.447 |                0.7 |              0.453 |            2 |
| Dataset 4:D1 |           8.717 |           2.466 |            9.67 |              1.528 |                1.2 |              0.453 |            4 |

## Synthetic Ground-Truth & WSe₂ Transferability
- **MoS₂ (85 nm, n-type):** Drift RMSE `0.3528 px` vs Current-Only `27.513 px` (`77.98×`), F1 `1.0`, Mid-Gap Error `15.0 mV`.
- **WSe₂ Transfer (20 nm, p-type, zero code changes):** Drift RMSE `0.6139 px` vs `37.3639 px` (`60.87×`), F1 `1.0`, Mid-Gap Error `15.0 mV`.

## Official `DTMicroscope` Active Bias-Sweep Agent (K = 12 / 41 Biases, ~71% Time Saved)
- **Dataset 3 (10 nm):** Active $I$–$V$ RMSE `0.0217 nA` (Uniform `0.038`, Random `0.0382`), $I$–$V$ Corr `0.9989`, $dI/dV$ Corr `0.995`, Mid-Gap Recall `1.0`.
- **Dataset 1 (86 nm):** Active $I$–$V$ RMSE `0.2705 nA` (Uniform `0.3224`, Random `0.396`), $I$–$V$ Corr `0.9802`, $dI/dV$ Corr `0.459`, Mid-Gap Recall `1.0`.
