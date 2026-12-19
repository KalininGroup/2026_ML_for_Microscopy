#!/bin/bash
# Everything from the data to the figures and the page. First argument: folder of the data set (downloaded there if missing, 0.7 GB); second: processes.
set -e; cd "$(dirname "$0")"; D=${1:-$PWD/dtspm}; N=${2:-2}; PY=${PYTHON:-python}; export OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
if [ ! -f "$D/DT-SPM_R1/splits/grating_split_manifest.csv" ]; then
  mkdir -p "$D"; gdown 1ckGptfEbkKzbnl_eHDzDHCAU6Hjbhyce -O "$D/data.zip"; echo "8500a8e0b506b0d552da7a29cbd6882bbbca3811321863a5f6e38f9f94715fa6  $D/data.zip" | sha256sum -c
  unzip -qo "$D/data.zip" "DT-SPM_R1/data/*.npz" "DT-SPM_R1/output/Tap300_AlScN.npz" "DT-SPM_R1/output/cali_fd.npz" "DT-SPM_R1/data/250315/pickles/250315_Cali1_MOBO.pickle" "DT-SPM_R1/splits/grating_split_manifest.csv" -d "$D"
fi
export DTSPM="$D/DT-SPM_R1"
$PY check_theory.py 150; $PY loop_gain.py
for sample in grating alscn; do for model in first detuned loss; do $PY fit_curves.py $sample $model 2 $N; done; done
$PY energy_loss.py; $PY grating.py fit $N; $PY grating.py $N; $PY alscn_scans.py $N; $PY evaluate.py; $PY checks.py $N; $PY demo.py; $PY figure.py; $PY make_page.py
