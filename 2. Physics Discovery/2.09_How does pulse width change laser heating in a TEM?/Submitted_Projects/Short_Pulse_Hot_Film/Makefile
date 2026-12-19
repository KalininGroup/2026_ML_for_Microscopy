PY ?= python
REPORT = Waviks_Laser_Heating_Report

.PHONY: test run figures report

test:
	pytest -q

run:
	$(PY) -m mic3.cli --download-movies

figures:
	$(PY) scripts/make_report_figures.py

report:
	cd docs && lualatex -interaction=nonstopmode -jobname=$(REPORT) report.tex && lualatex -interaction=nonstopmode -jobname=$(REPORT) report.tex && rm -f $(REPORT).aux $(REPORT).out
