PY ?= uv run --extra dev python
export MLFLOW_EXPERIMENT_NAME ?= mic3-temview-audit
export MLFLOW_TRACKING_URI ?= http://127.0.0.1:5000

.PHONY: test eval findings multislice verify-patches replay-mcp \
        verify-v1 verify-v2 verify-v3 replay-v3 score-v3 \
        report report-figures sync-reqs verify

test:
	$(PY) -m pytest -q

eval:
	$(PY) -m mic3.evals.run --output results/eval_summary.json
	$(PY) campaign/plot_eval.py

findings:
	@set -e; for file in findings/[0-9][0-9]-*/repro.py; do $(PY) "$$file"; done

multislice:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 $(PY) campaign/check_multislice.py

verify-patches:
	OPENBLAS_NUM_THREADS=1 $(PY) campaign/verify_patches.py

replay-mcp:
	$(PY) campaign/replay_mcp.py

verify-v1:
	$(PY) -m mic3.validator.replay --execute
	OPENBLAS_NUM_THREADS=1 $(PY) campaign/open_checks.py
	OPENBLAS_NUM_THREADS=1 $(PY) campaign/replay_open_patches.py

verify-v2:
	$(PY) -m mic3.validator.audit_log --execute
	OPENBLAS_NUM_THREADS=1 $(PY) -m mic3.validator.repair --retest results/native

verify-v3:
	$(PY) -m mic3.validator.unhobbled_replay results/unhobbled

replay-v3:
	$(PY) -m mic3.validator.unhobbled_replay results/unhobbled --replay

score-v3:
	$(PY) campaign/score_unhobbled.py

report:
	cd docs && lualatex -interaction=nonstopmode report.tex && lualatex -interaction=nonstopmode report.tex
	mv docs/report.pdf docs/PhysAudit_Report.pdf
	rm -f docs/report.aux docs/report.log docs/report.out

report-figures:
	$(PY) scripts/make_report_figures.py

sync-reqs:
	uv export --no-hashes --no-dev -o requirements.txt

verify: test verify-v3 eval findings multislice
