# F01_workflow

Reconstruction workflow of the frozen model (Figure 1 of the final report). B3 generates and scores physics-constrained candidates: lattice from periodicity, atomic columns, elements from Z-contrast weights under the stoichiometry, and 306 Wyckoff-orbit templates, giving about 170 candidates per image. H3 (ExtraTrees) estimates thickness h and vacuum v, with c = h + v and template heights rescaled by h. LightGBM ranks the Top-10 candidates using 55 features and selects one.

**Source:** team-made diagram, extracted unchanged from `00_FINAL_DELIVERABLES/CrystalForge_Submission_Report.docx`.
