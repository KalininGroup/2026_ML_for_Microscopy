# Run from the project root. No default download or prediction job.
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.ONESHELL:
.NOTPARALLEL:
.PHONY: help install theory environment check figures test verify custody

help:
	@echo 'make install      Create a new locked environment with uv'
	echo 'make check        Check packages, tracked files, evidence and documentation'
	echo 'make figures      Rebuild comparison figures in scratch and compare bytes'
	echo 'make theory       Provision the pinned theory subset if absent'
	echo 'make test         Run unit and integration tests with local theory'
	echo 'make verify       Run check, figures and test sequentially'
	echo 'make custody      Verify private records and both CSVs on the original machine'

setup = source env.sh; umask 077; mkdir -p scratch; export TMPDIR="$$PWD/scratch"
offline = $(setup); export UV_OFFLINE=1 HF_HUB_OFFLINE=1
python := .venv/bin/python

install:
	@$(setup)
	if [[ -e .venv || -L .venv ]]; then
	    uv sync --locked --check
	else
	    uv sync --locked --python 3.12.3
	fi

theory:
	@$(setup)
	if [[ ! -e "$$CASCADE_HUNTERS_DATA/theory" ]]; then
	    .venv/bin/hf download omniscale-ai/cascade-hunters --repo-type dataset \
	        --revision "$$CASCADE_REVISION" --include 'theory/*' \
	        --local-dir "$$CASCADE_HUNTERS_DATA" --max-workers 2
	fi
	$(python) -m evaluation.check theory

environment:
	@$(offline)
	uv lock --offline --check
	uv sync --offline --locked --check
	uv pip check --offline
	$(python) -c 'from notes.phase2.provenance import check_starter; check_starter()'

check: environment
	@$(offline)
	$(python) -m release.check

figures:
	@$(offline)
	$(python) -m release.figures

test: environment
	@$(offline)
	$(python) -m evaluation.check theory
	$(python) -m unittest discover -s tests -v
	$(python) -m unittest discover -s approaches/a1/tests -v
	$(python) -m unittest -v approaches.a2.test_a2 approaches.a3.test_a3 approaches.a4.test_a4 notes.phase2.test_stats
	$(python) -m unittest discover -s approaches/phase4 -t . -v
	$(python) -m unittest discover -s release -t . -v

verify: check figures test

custody:
	@$(offline)
	$(python) -m release.submissions
	$(python) -m release.plot_sources
