"""Score the physics-trained CNN, alone and with a short margin-solver refinement.

Appends rows to results/benchmark.csv. Timing covers the forward pass (and the
refinement) only; training is outside the timer, as in the host protocol.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch
from tli import margin_inverse
from tli.bench import splits, score_method, summarise, write_csv, read_csv, twins
from tli.cnn import load, CNNPlanner

torch.set_num_threads(1)   # one layout at a time; fair single-core timing
nominal, _ = twins()
cnn = CNNPlanner(load(ROOT / 'models/unet_nominal.pt', cap=nominal.process.cap))
cnn(torch.zeros(80, 80).numpy())   # warm-up outside timing
methods = {
    'CNN (physics loss)': cnn,
    'CNN + margin refine 20': lambda m: margin_inverse(nominal, m, initial=cnn(m), maxiter=20)[0],
}
names = set(methods)
rows = [r for r in read_csv(ROOT / 'results/benchmark.csv') if r['method'] not in names]
for split, (cases, evaluator) in splits().items():
    for name, fn in methods.items():
        rows += score_method(split, cases, fn, name, evaluator)
write_csv(ROOT / 'results/benchmark.csv', rows)
for s in summarise(rows):
    print(f"{s['split']:17} {s['method']:36} IoU {s['IoU']:.3f} Dice {s['Dice']:.3f} "
          f"edge {s['edge_nm']:.2f} nm missing {s['missing']}/{s['n']} dose {s['mean_dose']:.3f} {s['ms']:.1f} ms")
