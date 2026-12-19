# The fine grid of trial movements, three processes on one GPU. Run from the repository root, after run_robust.sh.
[ -f "${VENV:-venv325}/bin/activate" ] && . "${VENV:-venv325}/bin/activate"; cd challenges/c3_08_tem_alignment; export OMP_NUM_THREADS=2
for k in 0 1 2; do python grid_test.py $k 3 0 6 2>&1 | grep --line-buffered -E "GRID|start|Error|error" & done; wait; echo GRID DONE
