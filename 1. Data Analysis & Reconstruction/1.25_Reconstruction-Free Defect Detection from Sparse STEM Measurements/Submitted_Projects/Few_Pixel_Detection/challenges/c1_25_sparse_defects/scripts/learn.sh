# Two networks side by side on one GPU, then thresholds on dev and numbers on val (test only later, once).
# Run from the repository root. VENV: environment to use (default venv325, if present).
[ -f "${VENV:-venv325}/bin/activate" ] && . "${VENV:-venv325}/bin/activate"; python -c "import PIL, scipy" || pip install -q pillow scipy
mkdir -p data/1.25/image data/1.25/bbox data/1.25/label outputs/1.25; cd data/1.25; U=https://huggingface.co/datasets/gary23ai/EMSeek/resolve/main/atomic_defects/WSe2
seq 1 107 | xargs -P 8 -I{} sh -c "[ -s image/{}.png ] || curl -sfL -o image/{}.png $U/image/{}.png; [ -s bbox/{}.txt ] || curl -sfL -o bbox/{}.txt $U/bbox/{}.txt; [ -s label/{}.png ] || curl -sfL -o label/{}.png $U/label/{}.png"; ls image | wc -l; ls bbox | wc -l
cd ../../challenges/c1_25_sparse_defects; export OMP_NUM_THREADS=2; echo '{"width": 2.5335575141594613, "depth": 31.07812756406695, "noise": 14.38353539277959, "mean": 0.9506431047974049, "sd": 0.1414213562373095, "sd0": 0.18296629903950476, "prior": 0.030413668301924136}' > ../../outputs/1.25/par.json
for k in fill find; do python learn.py train $k 12000 2>&1 | grep --line-buffered -E "000 loss|TRAINED|Error|error" & done; wait
for k in fill find; do for s in dev val; do python learn.py eval $k $s 2>&1 | tail -9; done; done; echo LEARN DONE
