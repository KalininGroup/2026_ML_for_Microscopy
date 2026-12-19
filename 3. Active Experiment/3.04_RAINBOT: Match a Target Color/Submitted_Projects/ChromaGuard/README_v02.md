# ChromaGuard v0.2 experimental patch

Extract into the existing project. Does not replace v0.1 filter.py or benchmark.py.
`python smoke_v02.py` checks the hybrid on synthetic input.
`python benchmark_v02.py --mode hard --seeds 17 --candidates starter hybrid hybrid_fast --out tuning_v02.json --resume` runs the official scorer unchanged. Completed runs are saved atomically; failures are logged and may be retried with --resume. No timeout limit changed.

- hybrid: starter-equivalent global correction, original spatially corrected anomaly detector.
- hybrid_fast: global correction for both output and detection; avoids a second full-frame normalization.
- spatial_fast: original spatial correction and detector, with optimized sector median and limited OpenCV threads.
- hybrid_sensitive / hybrid_conservative, and corresponding hybrid_fast variants: anomaly threshold experiments.

The global LUT was tested for exact pixel equivalence to the starter operation on random 720x1280 input. Synthetic smoke test passed; official scores and runtime stability remain unverified here. The benchmark uses official seed 17 for development and other previously untested seeds for validation; these are augmentation seeds, not independent original photographs. Each variants_v02/*.py is a standalone candidate for upload after selection. Do not upload benchmark scripts. No dataset or pretrained model is bundled.
