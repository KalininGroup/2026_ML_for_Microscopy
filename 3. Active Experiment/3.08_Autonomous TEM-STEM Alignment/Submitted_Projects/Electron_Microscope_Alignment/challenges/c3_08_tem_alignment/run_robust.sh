# The coarse network trained (random films only, 30 min), then the robustness cases, three processes on one GPU.
# Run from the repository root. VENV: environment to use (default venv325, if present).
[ -f "${VENV:-venv325}/bin/activate" ] && . "${VENV:-venv325}/bin/activate"; cd challenges/c3_08_tem_alignment; mkdir -p ../../outputs/3.08; export OMP_NUM_THREADS=2
python train.py --out ../../outputs/3.08/coarse8.pt --minutes 30 --coarse --offsets=-300,-200,-100,-50,50,100,200,300 2>&1 | tail -2 | cut -c1-300
for k in 0 1 2; do python robust.py $k 3 12 2>&1 | grep --line-buffered -E "ROB|Error|error" & done; wait; echo ROBUST DONE
