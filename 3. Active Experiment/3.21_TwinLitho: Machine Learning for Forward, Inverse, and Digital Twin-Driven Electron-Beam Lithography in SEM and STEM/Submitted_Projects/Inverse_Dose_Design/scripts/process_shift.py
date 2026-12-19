"""Process-shift study: nominal vs robust vs calibrated vs oracle planning.

Validation: 8 shifts sampled from the tolerance prior x 12 validation layouts.
Test: the host's shifted process on the host's 12 held-out layouts.
Appends rows to results/benchmark.csv under clearly named methods and writes
results/process_shift_validation.csv and results/calibration.txt.
"""
import sys, csv
from pathlib import Path
from time import perf_counter
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tli import TwinLitho, geometry, metrics, margin_inverse
from tli.bench import (VALIDATION_CASES, TEST_CASES, SIZE, twins, score_method,
                       summarise, write_csv, read_csv)
from tli.shift import sample_prior, robust_ensemble, calibration_pattern, calibrate

nominal, shifted = twins()
ens = robust_ensemble(nominal.process)

def plan_nominal(m): return margin_inverse(nominal, m)[0]
def plan_robust(m): return margin_inverse(ens, m)[0]

def calibrated_twin(true_twin):
    pat = calibration_pattern()
    dose = margin_inverse(nominal, pat)[0]            # what the lab would expose
    observed = true_twin.forward(dose) >= 1           # the developed test print
    t0 = perf_counter()
    proc, fit_iou = calibrate(nominal.process, observed, dose)
    return TwinLitho(proc), fit_iou, perf_counter() - t0

# ---- validation over prior-sampled shifts (choose strategies here, not on test)
val_cases = VALIDATION_CASES[::3]   # 12 layouts
vrows = []
for i, proc in enumerate(sample_prior(nominal.process, 8, seed=7)):
    true = TwinLitho(proc)
    cal, fit_iou, _ = calibrated_twin(true)
    for f, s in val_cases:
        m = geometry(f, s, SIZE, 0.5)
        for name, d in [('nominal', plan_nominal(m)), ('robust', plan_robust(m)),
                        ('calibrated', margin_inverse(cal, m)[0]), ('oracle', margin_inverse(true, m)[0])]:
            vrows.append(dict(shift=i, family=f, seed=s, method=name,
                              IoU=metrics(true.forward(d) >= 1, m, 0.5)['IoU']))
    print('val shift', i, proc, 'fit IoU %.3f' % fit_iou,
          {k: round(np.mean([r['IoU'] for r in vrows if r['shift'] == i and r['method'] == k]), 3)
           for k in ('nominal', 'robust', 'calibrated', 'oracle')}, flush=True)
with open(ROOT / 'results/process_shift_validation.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(vrows[0])); w.writeheader(); w.writerows(vrows)
print('VALIDATION MEAN', {k: round(np.mean([r['IoU'] for r in vrows if r['method'] == k]), 3)
                          for k in ('nominal', 'robust', 'calibrated', 'oracle')})

# ---- host test shift
cal, fit_iou, cal_s = calibrated_twin(shifted)
with open(ROOT / 'results/calibration.txt', 'w') as fh:
    fh.write(f'true shifted process: {shifted.process}\nfitted process: {cal.process}\n'
             f'calibration fit IoU: {fit_iou:.4f}\ncalibration time (once per process): {cal_s:.2f} s\n')
print(open(ROOT / 'results/calibration.txt').read())
rows = [r for r in read_csv(ROOT / 'results/benchmark.csv')
        if r['method'] not in ('Margin robust (prior ensemble)', 'Margin calibrated (1 test print)',
                               'Oracle: margin with true process')]
rows += score_method('Process shift', TEST_CASES, plan_robust, 'Margin robust (prior ensemble)', shifted)
rows += score_method('Process shift', TEST_CASES, lambda m: margin_inverse(cal, m)[0],
                     'Margin calibrated (1 test print)', shifted)
rows += score_method('Process shift', TEST_CASES, lambda m: margin_inverse(shifted, m)[0],
                     'Oracle: margin with true process', shifted)
write_csv(ROOT / 'results/benchmark.csv', rows)
for s in summarise(rows):
    if s['split'] == 'Process shift':
        print(f"{s['method']:36} IoU {s['IoU']:.3f} missing {s['missing']}/{s['n']} {s['ms']:.1f} ms")
