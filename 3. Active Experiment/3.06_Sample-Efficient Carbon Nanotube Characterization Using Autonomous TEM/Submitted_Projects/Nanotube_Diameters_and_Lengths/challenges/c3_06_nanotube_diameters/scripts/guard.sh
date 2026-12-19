# With and without the guard against false thick readings: train/ only, two noise seeds (9, 10), same seeds for both. Run from the repository root.
. venv/bin/activate; cd challenges/c3_06_nanotube_diameters; export TEM_GPU=0 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for s in 9 10; do for g in 0 1; do mkdir -p ../../outputs/3.06/g${g}_$s; done; done
for s in 9 10; do for g in 0 1; do for f in ../../ext/tem_cnt_data/train/*.toml; do echo $g $s $(basename $f .toml); done; done; done |
  xargs -P 33 -L1 sh -c 'echo "GRD $0 $1 $(GUARD=$0 python evaluate.py train ../../outputs/3.06/g$0_$1/train_$2 300 $2 $1 2>&1 | grep -v MEAN | tail -1)"'
for s in 9 10; do for g in 0 1; do echo "== guard $g seed $s"; python compare.py train ../../outputs/3.06/g${g}_$s/train_ | grep -E "ours|objects"; done; done; echo GUARD DONE
