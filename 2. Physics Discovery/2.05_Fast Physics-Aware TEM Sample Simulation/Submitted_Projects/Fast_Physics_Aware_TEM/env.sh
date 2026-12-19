# Environment for all scripts. Expected under $HK: EDMORE/ (the TEM twin, commit 82263a1), MLM3_Challenges/ (commit 7043f1d),
# venv/ (Python environment), work/ (the folder src of this repository), data/, logs/.
export HK=/path/to/hakthon EDMORE=/path/to/hakthon/EDMORE TEM_TWIN_WAVE_CACHE=1
export PYTHONPATH=/path/to/hakthon/MLM3_Challenges:/path/to/hakthon/work PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source /path/to/hakthon/venv/bin/activate
