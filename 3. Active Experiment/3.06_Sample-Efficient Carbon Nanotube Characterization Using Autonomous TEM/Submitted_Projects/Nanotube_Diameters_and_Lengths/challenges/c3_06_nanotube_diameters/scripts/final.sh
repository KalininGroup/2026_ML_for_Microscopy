# Frozen agent, once on eval/ (seed 5); the comparison also on the train runs of eval_b.sh (seed 4). Run from the repository root.
. venv/bin/activate; cd challenges/c3_06_nanotube_diameters; export TEM_GPU=0 RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
O=../../outputs/3.06/final; mkdir -p $O; sha256sum agent.py infer.py prior.py net.py scope_modes.py
python compare.py train ../../outputs/3.06/ev4/train_
ls ../../ext/tem_cnt_data/eval/*.toml | xargs -n1 basename -s .toml |
  xargs -P 25 -I{} sh -c 'python evaluate.py eval ../../outputs/3.06/final/eval_{} 300 {} 5 2>&1 | grep -v MEAN | tail -2'
python compare.py eval ../../outputs/3.06/final/eval_
echo FINAL DONE
