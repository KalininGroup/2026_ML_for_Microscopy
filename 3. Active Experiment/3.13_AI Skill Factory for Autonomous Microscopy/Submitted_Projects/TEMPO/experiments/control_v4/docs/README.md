# PARALLAX × MICRA | Control V4

Start with EXECUTIVE_SUMMARY.md and DECISION.md. The recommended three standalone control files are in recommended/. The five files tested together are in integrated_skills/. Load only that folder into the official evaluator. The package targets the local simulator only.

- FINAL_REPORT.md contains the measured comparisons, intervention results and limitations on attribution.
- SOURCE_AUDIT.md, SCIENTIFIC_BACKGROUND.md and FAILURE_ANALYSIS.md document the diagnosis and methods.
- results/ includes trial-level CSVs, paired estimates and synthetic data. figures/ compares the isolated original and locked challenger arms.
- experiments/raw/ contains the original evaluator object under official and observation records under events. experiments/configurations/ contains hashes and exact run schedules. Invalid observer sessions are retained and flagged.
- diagnostics/ contains the offline classifier, tests and observed examples. The module is not part of the exported skills.
- REPRODUCE.md gives verification and rerun commands. INTEGRATION_GUIDE.md covers staging and rollback. LIMITATIONS.md describes remaining risks.

hashes.json covers every archived file other than itself, relative to this root.
