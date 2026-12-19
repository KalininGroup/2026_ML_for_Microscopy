#!/usr/bin/env bash
# Reproduces the AI-AtomGen-stem_structure*-c2db_stem-test-*.csv.zip files (about 70 minutes on 2 CPU cores).
# Needs the code package (stem_submission.zip) and the dataset parquet files:
#   export STEM_DATA=/path/to/data      # train-00000-of-00001.parquet and test-00000-of-00001.parquet
cd stem_submission && bash run.sh
