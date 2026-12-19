# make install && make test && make replay
PYTHON = python
# Commands of this challenge: one shell line each. `make eval` and `make train` stop with an error until they are set.
EVAL_CMD =
TRAIN_CMD =

.PHONY: install test replay eval train clean
.PHONY: fetch-eval fetch-train

install:
	$(PYTHON) -m pip install -e ".[test]"

test:
	$(PYTHON) -m pytest -q

# Tier 1: offline synthetic replay on a CPU, under 30 s.
replay:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python solve.py --help && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python scripts/build_column_2_4_dashboard.py --unified --repo-root . --out runs/replay/dashboard.html

# Tier 2 and tier 3 inputs: pinned revisions, SHA-256 checked.
fetch-eval:
	$(PYTHON) scripts/fetch_artifacts.py --tier eval

fetch-train:
	$(PYTHON) scripts/fetch_artifacts.py --tier train

eval: fetch-eval
train: fetch-train

eval:
	$(if $(EVAL_CMD),$(EVAL_CMD),@echo "eval: EVAL_CMD is not set in the Makefile" >&2; exit 2)

train:
	$(if $(TRAIN_CMD),$(TRAIN_CMD),@echo "train: TRAIN_CMD is not set in the Makefile" >&2; exit 2)

# Build and test leftovers only. Downloaded artifacts, runs/ and the committed dashboard are kept.
clean:
	rm -rf build dist .pytest_cache src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

verify-stats:
	$(PYTHON) scripts/verify_column_2_4_stats.py --readme README.md --mutation-test

dashboard:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 $(PYTHON) scripts/build_column_2_4_dashboard.py --unified --repo-root . --out runs/replay/dashboard.html
