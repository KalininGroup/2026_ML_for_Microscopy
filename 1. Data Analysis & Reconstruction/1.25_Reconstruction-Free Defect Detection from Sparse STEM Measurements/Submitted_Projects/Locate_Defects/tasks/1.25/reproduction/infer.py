"""Evaluate the frozen neural arms on identical masks with fixed thresholds."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parent
os.environ['WSE_DATA'] = str(ROOT / 'inputs/WSe2')
sys.path.insert(0, str(ROOT / 'model'))
from evaluate import detect, load, matches
from model import TEST, fixed_mask, frame, labels
import torch

torch.set_num_threads(2)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
# The frozen thresholds were fitted with full-precision convolutions.
torch.backends.cudnn.allow_tf32 = False
device = 'cuda' if torch.cuda.is_available() else 'cpu'
settings = json.loads((ROOT / 'thresholds.json').read_text())
models = {}
for arm, lock in settings.items():
    path = ROOT / f'model/{arm}-4500.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest() != lock['sha256']:
        raise SystemExit('Wrong network weights for ' + arm)
    models[arm] = load(arm, 4500, device)
with (ROOT / 'counts.csv').open('x', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['rate', 'aware_tp', 'aware_fp', 'aware_fn', 'direct_tp', 'direct_fp', 'direct_fn'])
    for i in TEST:
        x = frame(i)
        truth = labels(i)
        for seed in (2026121701, 2026121702, 2026121703):
            for rate in (10, 15, 20, 25, 30, 35, 40, 50):
                mask = fixed_mask(i, rate, seed)
                row = [rate]
                for arm in ('aware', 'direct'):
                    threshold = settings[arm]['threshold'][str(rate)]
                    peaks = detect(x * mask, mask, arm, models[arm], device, threshold)
                    hit, _, ids = matches(peaks, truth)
                    tp = int(hit.sum())
                    if len(set(ids[hit])) != tp:
                        raise ValueError('Duplicate label assignment')
                    row.extend([tp, len(peaks)-tp, len(truth)-tp])
                writer.writerow(row)
with (ROOT / 'counts.csv').open() as actual, (ROOT / 'evidence.csv').open() as reference:
    if list(csv.reader(actual)) != list(csv.reader(reference)):
        raise SystemExit('Counts differ from the frozen CUDA results. Inspect counts.csv.')
print('All 480 input pairs matched using', device)
