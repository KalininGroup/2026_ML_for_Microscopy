#!/usr/bin/env bash
# Usage:  export STEM_DATA=/path/to/data ; bash run.sh      (needs Python 3.12 or newer)
set -e
cd "$(dirname "$0")"
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
bash code/run_all.sh
