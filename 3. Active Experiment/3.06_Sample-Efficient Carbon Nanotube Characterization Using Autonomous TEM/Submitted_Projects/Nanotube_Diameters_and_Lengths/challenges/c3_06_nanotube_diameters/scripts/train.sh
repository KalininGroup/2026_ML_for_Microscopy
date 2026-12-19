# Both networks side by side on one GPU. Run from the repository root, after gen.sh.
. venv/bin/activate; cd challenges/c3_06_nanotube_diameters
export OMP_NUM_THREADS=6
for m in survey zoom; do python train.py $m 16000 2>&1 | awk -v m=$m '{print m, $0; fflush()}' & done
wait
ls -la ../../outputs/3.06/*.pt; echo TRAINED
