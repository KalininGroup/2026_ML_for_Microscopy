# Environment

- `environment.yml` / `requirements.txt`: the pinned specification shipped in the frozen package (unchanged copy).
- **The environment the frozen package was actually run and checked in** (2026-12-17):
  - Machine: macOS 26.6.2 x86_64, Intel Core i9-9880H, 32 GB RAM.
  - Python 3.13.5 (Anaconda build).
  - Packages: numpy 2.1.3, scipy 1.18.1, pandas 2.2.3, scikit-learn 1.6.1, joblib 1.4.2, Pillow 11.1.0, pymatgen-core 2026.12.15, spglib 2.6.0.
  - LightGBM 4.7.0 and xgboost 2.1.4 loaded from the vendored `deps/`.
- HF parquet reading: a separate venv with pyarrow 26.0.1, because pyarrow 19 fails on this parquet.
- **Not verified:** a fresh `conda env create -f environment.yml` on another machine, and any Linux or Windows run. Report the result if you try either.
- Threads: run with `OMP_NUM_THREADS=1` (also OPENBLAS/MKL). The picker uses `num_threads=1`. Two worker processes are safe in 32 GB.
