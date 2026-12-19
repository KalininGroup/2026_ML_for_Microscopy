# Submission review and evidence

The 2025 awards recognize projects using different specimens, instruments and tasks. This review compares how the projects communicate and expose evidence. Localization F1, aberration correction and EBSD acquisition efficiency measure different outcomes. [Official awards and submissions](https://kaliningroup.github.io/mic_hackathon_2/awards/)

| Reference project | What we adopted in this submission |
| --- | --- |
| [RL_STEM, overall winner H-051](https://github.com/tyh0123/RL_STEM/tree/main) | Document the workflow from input to decision. Provide a separate evaluation entry point and show the evidence used to interpret failures. |
| [NanORange, microscopy analysis prize H-043](https://github.com/MJRaei/NanORange) | Provide a runnable image-to-quantification path, visual overlays and analysis-ready tables. |
| [RONIN, prize winner H-064](https://github.com/msunda17/RONIN) | Explain the physical assumptions explicitly and distinguish controlled tests from experimental images. |
| [Autonomous EBSD, second overall H-065](https://kaliningroup.github.io/mic_hackathon_2/submissions/#h-065) | Connect the decision criteria to an experimental question and report the operational consequences. This comparison uses the public submission description. |

## Evidence for judging

| Question | Evidence |
| --- | --- |
| Does refinement help? | On ten ParticleLocSeg experimental views, the same 677 matched columns have lower mean error after refinement. [Paired measurement audit](refinement-results.md#frozen-readout-audit) |
| Could a clean image hide a failure? | Smoothing alone lowers pooled F1 in this cohort. Controlled stress variants and a separate real acquisition series show failures and their review rates. [Stress and transfer audit](refinement-results.md) |
| Which confidence rule is supported? | V6 is the retained scoped perovskite review experiment. It missed two finite localization failures in the 120-view Sm-BFO evaluation. V7 added six false rejections in its separate holdout without improving failure rejection there. [V6 results](confidence-v6-spacing.md) · [V7 decision](confidence-v7-local.md) |
| Can a reviewer rerun and rescore? | The README runs the fixed methods and the official scorer, generating a portable HTML report, per-image metrics and challenge-format CSV. CI runs the same entry point on the small offline fixture. |
| What remains uncertain? | General microscope and material transfer remains open. Experimental reference coordinates are approximate and crops within each acquisition are dependent. Report each cohort separately. |

The CPU submission tracks localization and agreement. Its frozen comparison uses three deterministic readouts and no external trained weights. Optional confidence studies use the annotated Wei and Sm-BFO cohorts as documented in their individual reports. The [data guide](../data/README.md) records provenance, licensing and checksum checks.

![Raw image and annotated refined detections from the lowest-F1 experimental view](submission-overlay.png)

Image credit: Eliasson and Erni, ParticleLocSeg experimental dataset (CC BY 4.0). The overlay adds project detections, agreement scores and two-pixel matching categories to the original and Gaussian views. [Dataset and license](https://doi.org/10.5281/zenodo.10887716)
