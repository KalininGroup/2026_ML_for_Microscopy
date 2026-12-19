#!/usr/bin/env bash
# Rebuilds every number in SUMMARY.md. Needs 1 or 2 CUDA GPUs (24 GB each was used). Times are for 2x RTX A5000.
set -e; cd "$(dirname "$0")"; bash get_code_and_data.sh; . ./env.sh; mkdir -p results figures submissions
NG=$(python -c "import torch; print(torch.cuda.device_count())");
python src/make_synth.py 1000 1 results/synth_val.pkl                # 3000 planted items, public recipe, seed 1
python src/run_baseline.py results/synth_val.pkl                     # official baseline on planted items
python src/make_items.py dev results/dev.pkl; python src/make_items.py test results/test.pkl
python src/run_match.py results/test.pkl results/m_test.pkl 999 0    # about 7 min on 2 GPUs
python src/run_match.py results/dev.pkl results/m_dev.pkl 999 0 && python src/evaluate.py results/dev.pkl results/m_dev.pkl
python src/write_submission.py                                       # -> submissions/test_predictions.csv
python src/run_match.py results/synth_val.pkl results/m_val.pkl 200 40 && python src/evaluate.py results/synth_val.pkl results/m_val.pkl  # 600 held-out items
python src/task3.py; python src/features3.py; python src/qmc_gap.py; python src/gap_table.py   # tasks 1 and 3
python src/stress.py; python src/real_samples.py                     # true map removed, misfit alarm, real-sample file
if [ "$NG" -gt 1 ]; then python src/ablate.py 0 full,no_gate,no_nonlinear 200 & python src/ablate.py 1 no_axis,no_bias_axis 200 & wait
else python src/ablate.py 0 full,no_gate,no_nonlinear,no_axis,no_bias_axis 200; fi
python -c "import pickle,json,glob; d={}; [d.update(pickle.load(open(f,'rb'))) for f in sorted(glob.glob('results/ablate_*.pkl'))]; json.dump(d,open('results/ablation.json','w'),indent=1)"
python src/figures.py
sha256sum submissions/test_predictions.csv
