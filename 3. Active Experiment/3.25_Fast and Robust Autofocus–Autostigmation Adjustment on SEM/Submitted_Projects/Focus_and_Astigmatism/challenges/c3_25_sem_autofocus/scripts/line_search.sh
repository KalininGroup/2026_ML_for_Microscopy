# The kit's own untrained searches on the same folds and starts, on a CPU (4 processes). Run from the repository root, after tables.sh.
. venv325/bin/activate; pip install -q pandas scipy scikit-learn
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
cd ext/SEM-FASTGym; export PYTHONPATH=$PWD
python -m baselines.tables --workers 4 | tail -1; python -m baselines.tables_open --workers 4 | tail -1      # sharpness of every image, then of the steps outside the range
python scripts/run_baselines.py --methods quadratic_line_search hill_climb --budgets 50 --main-budget 50 --workers 4 --no-plot
cd ../../challenges/c3_25_sem_autofocus; python line_search.py
