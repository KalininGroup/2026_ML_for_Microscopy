# The agent on the training samples (train/), seed 4, one process per sample. Run from the repository root, after train.sh.
. venv/bin/activate; cd challenges/c3_06_nanotube_diameters; export TEM_GPU=0 RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
O=../../outputs/3.06/ev4; mkdir -p $O; ls ../../ext/tem_cnt_data/train/*.toml | xargs -n1 basename -s .toml |
  xargs -P 33 -I{} sh -c 'python evaluate.py train ../../outputs/3.06/ev4/train_{} 300 {} 4 2>&1 | grep -v MEAN | tail -2'
python - <<P
import numpy as np,glob,re
print("files",len(glob.glob("../../outputs/3.06/ev4/*_300.0s.npz")+glob.glob("../../outputs/3.06/ev4/*_300s.npz")))
P
echo EVAL DONE
