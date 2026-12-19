demo:
	python scripts/make_demo_data.py data/demo/demo_frame.npy
	python scripts/run_baseline.py data/demo results/demo

test:
	python -m pytest -q tests

baseline:
	python scripts/run_baseline.py data/raw/HRAFM-exp-images results/baseline

sim-ptcda:
	python -c "import sys; sys.path.insert(0,'src'); from pathlib import Path; from hrafm import simulate; import matplotlib.pyplot as plt; img=simulate.simulate_smiles('O=C1OC(=O)c2ccc3c4ccc5C(=O)OC(=O)c6ccc(c7ccc1c2c37)c4c56', Path('results/sim_ptcda')); plt.imsave('results/sim_ptcda.png', img, cmap='gray', origin='lower'); print('saved results/sim_ptcda.png')"

eval-cpt:
	python scripts/eval_coco.py data/raw/HRAFM-exp-images/CPTsample

distance:
	python scripts/run_distance.py

distance-claude:
	python scripts/run_distance.py --claude

rgroups-demo:
	python scripts/run_rgroups.py results/sim_ptcda.png --core "[*:1]c1ccc2ccc3cccc4ccc1c2c34" --options H,CH3,OH --max 3

eval-tip:
	python scripts/eval_tip_judge.py

eval-tip-claude:
	python scripts/eval_tip_judge.py --claude --n 10

batch-dry:
	python scripts/run_batch.py data/raw/HRAFM-exp-images/PTCDA data/raw/HRAFM-exp-images/H2Pc data/raw/HRAFM-exp-images/TOAT_exp data/raw/HRAFM-exp-images/TOAT-Cl-2Br --per-folder 4 --dry-run

blind-test:
	python scripts/run_batch.py data/raw/HRAFM-exp-images/PTCDA data/raw/HRAFM-exp-images/H2Pc data/raw/HRAFM-exp-images/TOAT_exp data/raw/HRAFM-exp-images/TOAT-Cl-2Br --per-folder 4

split-cdxml:
	python scripts/split_cdxml.py $${CDXML:-data/raw/CPTsample/CDXMLs}

inspect-nc:
	python scripts/inspect_nc.py $${NC:-data/raw/HRAFM-exp-images/TOAT-Cl-2Br}

benchmark:
	python scripts/build_benchmark.py

eval-baseline:
	python scripts/run_eval.py --predictor shuffle --split all

eval-agent-dry:
	python scripts/run_eval.py --predictor agent --split dev --kinds exact --max-cases 3 --dry-run

eval-agent:
	python scripts/run_eval.py --predictor agent --split $${SPLIT:-dev} --kinds $${KINDS:-exact} --max-cases $${N:-4}
