# The submitted method (drift and focus spread fitted) on new cases (seeds 12-17, not used to choose anything). Run from the repository root, after run_robust.sh.
[ -f "${VENV:-venv325}/bin/activate" ] && . "${VENV:-venv325}/bin/activate"; cd challenges/c3_08_tem_alignment; export OMP_NUM_THREADS=2
for k in 0 1 2; do python robust.py $((12+k)) 3 18 full,plus "ideal,dose 30,drift,focus,mild" 2>&1 | grep --line-buffered -E "ROB|Error|error" & done; wait; echo FULL DONE
