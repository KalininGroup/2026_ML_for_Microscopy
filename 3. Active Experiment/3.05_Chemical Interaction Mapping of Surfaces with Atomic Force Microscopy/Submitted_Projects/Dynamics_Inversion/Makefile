# make install && make replay && make verify-stats && make dashboard && make test
PYTHON = python
EVAL_CMD = OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $(PYTHON) scripts/reconstruct_3d_pes.py --mode real-copc --hdf5 artifacts/data/CoPc_Current_FrequencyShift_clean.h5 --tipvoxel third_party/TipVoxel --out runs/real_copc
DASHBOARD_INPUT = runs/replay
DASHBOARD_OUT = runs/replay/dashboard.html

.PHONY: install test replay verify-stats fetch-eval eval dashboard clean

install:
	$(PYTHON) -m pip install -e ".[test]"

test:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $(PYTHON) -m pytest -q

# Offline 5-strategy 3D PES reconstruction & core tests on CPU (< 20 s, 100% MIT, zero neural weights)
replay:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $(PYTHON) scripts/reconstruct_3d_pes.py --mode synthetic --seed 0 --out runs/replay
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $(PYTHON) -m pytest -q tests/test_recompute_benchmark_stats.py tests/test_afm_3_5_baseline.py tests/test_isolation.py

# Independently recompute all Wilcoxon, bootstrap CI, Holm, calibration & stress statistics
verify-stats:
	$(PYTHON) scripts/recompute_benchmark_stats.py --per-case results/per_case_metrics.json --summary results/benchmark_summary.json

# External pinned experimental CoPc/Au(111) dataset (SHA-256 verified)
fetch-eval:
	$(PYTHON) scripts/fetch_artifacts.py --manifest artifacts/manifest.json --tier eval

eval: fetch-eval
	$(EVAL_CMD)

# Build offline self-contained HTML summary dashboard from replay output (keeps committed docs/dashboard/index.html untouched)
dashboard:
	mkdir -p $(dir $(DASHBOARD_OUT))
	$(PYTHON) scripts/build_review_dashboard.py "$(DASHBOARD_INPUT)" -o "$(DASHBOARD_OUT)"

clean:
	rm -rf build dist .pytest_cache src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
