"""Reproduce every number and figure. CPU only.

    python run_all.py                  # uses the shipped weights (about 2 minutes on 2 cores)
    python run_all.py --train          # also retrain both U-Nets first (about 30-40 minutes)
    python run_all.py --agents         # also re-run the rule-based closed-loop batches (about 25 minutes)
The Claude-driven agent needs an API key and is run separately: see README.md.
"""
import argparse, subprocess, sys
ap = argparse.ArgumentParser(); ap.add_argument('--train', action='store_true'); ap.add_argument('--agents', action='store_true')
a = ap.parse_args()
def run(*cmd):
    print('\n$', ' '.join(cmd), flush=True); subprocess.run([sys.executable, *cmd], check=True)
run('tests/test_twin_torch.py'); run('tests/test_agent_mock.py')
if a.train:
    run('train.py', '--mode', 'nominal', '--iters', '2000', '--threads', '1', '--out', 'weights/unet_nominal.pt')
    run('train.py', '--mode', 'robust', '--iters', '3000', '--threads', '1', '--out', 'weights/unet_robust.pt', '--seed', '7')
run('evaluate.py', '--models', 'Hybrid-nominal=weights/unet_nominal.pt', 'Hybrid-robust=weights/unet_robust.pt', '--csv', 'results/benchmark_ours.csv')
run('evaluate_fresh.py')
if a.agents:
    for p, extra in (('public', []), ('hidden', []), ('freshA', ['--fresh-layouts']), ('freshB', ['--fresh-layouts'])):
        run('agent_eval.py', '--offline', '--process', p, *extra)
run('run_digital_twin.py'); run('make_main_figures.py'); run('make_failure_figure.py'); run('summarize_results.py')
print('\nDone. See results/RESULTS.md')
