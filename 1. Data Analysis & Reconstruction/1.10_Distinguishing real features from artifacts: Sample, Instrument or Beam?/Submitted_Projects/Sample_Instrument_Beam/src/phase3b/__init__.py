"""Phase 3B: modular, leakage-controlled machine-learning pipeline (B1-B4).

Modules
-------
config            Paths, constants and YAML configuration loading.
data              Data loading, frozen-schema verification and case-ID joins.
extract_frozen_features  Frozen 26-feature extraction for development or test splits.
scoring           Official challenge scoring (imports the official scorer).
models            Model zoo, class-admissibility prior and hierarchical classifiers.
validation        Repeated stratified, leave-one-specimen-out and nested CV protocols.
reproduce_phase2  B1: reproduction and audit of Phase 2 / contingency results.
experiments       B2/B3: model comparison, ablations and uncertainty analysis.
predict           Final frozen-model fit and test prediction export.
report            Tables and figures.
"""
