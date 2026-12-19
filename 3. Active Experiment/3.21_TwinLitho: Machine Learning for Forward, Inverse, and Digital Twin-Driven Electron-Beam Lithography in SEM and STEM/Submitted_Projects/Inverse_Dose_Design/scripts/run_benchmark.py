"""Score baselines and the margin solver on the host's three splits.

Writes results/benchmark.csv (host's per-layout format) and prints the summary.
Host ML rows are copied from the host's reference CSV (their regressor and
training sampling are not part of the vendored module).
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tli import margin_inverse
from tli.bench import splits, score_method, summarise, write_csv, read_csv, twins

nominal, shifted = twins()
methods = {
    'Uniform': lambda m: 1.6 * m,
    'Physics 35': lambda m: nominal.inverse(m)[0],
    'Margin L-BFGS': lambda m: margin_inverse(nominal, m)[0],
}
rows = []
for split, (cases, evaluator) in splits().items():
    for name, fn in methods.items():
        rows += score_method(split, cases, fn, name, evaluator)

# Check our reproduction of the host baselines against their reference CSV.
ref = read_csv(ROOT / 'third_party/twinlitho/reference_benchmark.csv')
for r in rows:
    if r['method'] in ('Uniform', 'Physics 35'):
        h = next(x for x in ref if (x['split'], x['family'], x['seed'], x['method']) ==
                 (r['split'], r['family'], r['seed'], r['method']))
        assert abs(h['IoU'] - r['IoU']) < 1e-9, (r, h)
rows += [dict(r, method='Host ML (reference CSV)' if r['method'] == 'ML' else 'Host ML + refine 5 (reference CSV)')
         for r in ref if r['method'] in ('ML', 'ML + refine 5')]

write_csv(ROOT / 'results/benchmark.csv', rows)
for s in summarise(rows):
    print(f"{s['split']:17} {s['method']:36} IoU {s['IoU']:.3f} Dice {s['Dice']:.3f} "
          f"edge {s['edge_nm']:.2f} nm missing {s['missing']}/{s['n']} dose {s['mean_dose']:.3f} {s['ms']:.1f} ms")
