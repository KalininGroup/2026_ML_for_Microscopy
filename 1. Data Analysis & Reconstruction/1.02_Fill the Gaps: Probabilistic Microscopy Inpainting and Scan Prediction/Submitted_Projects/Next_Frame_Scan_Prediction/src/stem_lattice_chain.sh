#!/bin/sh
# Periodic constraint for STEM: bank (same images and masks as stemC, plus the lattice part), then the two planned runs.
set -e; cd "$(dirname "$0")/.."; PY=.venv/bin/python
CONTAMINATE=1 LATTICE=1 $PY src/make_bank.py stem 5000 55 stemCP > logs/make_bank_stemCP.log 2>&1
LATTICE=1 $PY src/train.py stem_v4a stem 28 7 32 logmse stemCP > logs/train_stem_v4a.log 2>&1
LATTICE=1 LATW=0.05 $PY src/train.py stem_v4b stem 28 7 32 logmse stemCP > logs/train_stem_v4b.log 2>&1
