"""trust118: end-to-end pipeline for challenge 1.18 "Can we trust the atoms?".

Modules
-------
config      paths, frozen parameters, configuration fingerprint
store       atomic on-disk cache used for resumable stages
data        manifests, development sub-splits, clean bases for network training
enhance     classical enhancers (Gaussian, median, TV, wavelet, NLM, BM3D) and perturbations
detect      fixed detectors: v1 (starter, unchanged) and v2 (spacing-adaptive)
nets        small CPU U-Nets: supervised denoiser, Noise2Void, heatmap detector ensemble
external    published ParticleLocSeg localisation U-Net (declared external model)
lattice     spacing estimate, local lattice residual, missed-column candidates
evaluate    official metrics, error attribution, threshold-free PR, scene bootstrap
selective   risk-coverage metrics (AURC, E-AURC, AUGRC, AUROC) and the Learn-then-Test rule
confidence  image and column features, calibrated models, one-sided domain guard
crlb        per-column Cramer-Rao position bound and empirical noise model
study       cached feature, attribution, PR and bias/variance tables
pipeline    resumable detection stage
analysis    summaries, model fitting/application, contract rows
freeze      freeze record written before any evaluation data are opened
io          prediction CSV contract and official evaluator call
figures     report figures
run_all     one-command orchestration
"""

__version__ = "2.0.0"
