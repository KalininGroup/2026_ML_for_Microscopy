# Lengths, and the diameters of the same runs. Needs the kits and the environment of gen.sh; the networks are read from weights/. Run from the repository root.
. venv/bin/activate; cd challenges/c3_06_nanotube_diameters; export GUARD=0 RAYON_NUM_THREADS=4 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
O=../../outputs/3.06/lengths; mkdir -p $O/agent $O/wide
CLOSE=S25 python lengths_eval.py agent eval $O/agent/e 5; python lengths_eval.py table eval $O/agent/e    # 300 s of microscope time per sample
python lengths_eval.py rivals eval $O/agent/e | tee results_lengths_rivals.txt
python lengths_eval.py wide eval $O/wide/e 5; python lengths_eval.py table eval $O/wide/e                 # 30 s, wide views only
python figure.py $O/agent/e
