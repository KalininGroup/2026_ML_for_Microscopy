# Kit, dataset (public, Zenodo) and spectra tables, on a CPU (30 processes). Run from the repository root.
[ -d ext/SEM-FASTGym ] || git clone -q https://github.com/zzy-kevin/SEM-FASTGym ext/SEM-FASTGym; git -C ext/SEM-FASTGym checkout -q 95d5048c8623050ba747a8a16940952c23c87350
[ -d venv325 ] || python -m venv --system-site-packages venv325      # takes PyTorch from the system's Python
. venv325/bin/activate; pip install -q opencv-python-headless==4.11.0.86 gymnasium; pip install -q --no-deps -e ext/SEM-FASTGym
cd ext/SEM-FASTGym; [ -d data/sem_fastgym_v1/vol_40 ] || python scripts/download_dataset.py 2>&1 | tail -3; ls data/sem_fastgym_v1 | wc -l; cd ../..
mkdir -p data/3.25; ln -sfn "$PWD/ext/SEM-FASTGym/data/sem_fastgym_v1" data/3.25/x
cd challenges/c3_25_sem_autofocus; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; python tables.py 30 | tail -1; du -sh ../../outputs/3.25/tables
