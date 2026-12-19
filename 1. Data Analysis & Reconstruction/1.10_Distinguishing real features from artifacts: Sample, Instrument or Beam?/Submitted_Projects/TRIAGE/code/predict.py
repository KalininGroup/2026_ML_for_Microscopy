"""Predict sample / instrument / beam for every case in a data folder with the saved model.

    python code/predict.py DATA_DIR OUT.csv [--split dev|test|all] [--labels LABELS.csv]

DATA_DIR needs cases.csv (case, file, specimen, kV, pixel_A, dose_e_per_A2_per_s) and the .npz series.
Writes case, origin (submission format) plus the three class probabilities. With --labels it also prints the score.
Specimens must be one of the 6 the model knows (gr, bio, mof, au, si, sto): the dose and phase references are per material.
"""
import argparse, csv, sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'code'))
import features as F
from model import macro, official, prf  # noqa: F401  (model module must be importable for joblib)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('data_dir'); ap.add_argument('out_csv')
    ap.add_argument('--split', default='all', choices=['all', 'dev', 'test']); ap.add_argument('--labels')
    a = ap.parse_args()
    m = joblib.load(ROOT / 'model' / 'lr_model.joblib')
    rows = F.compute(a.data_dir, a.labels, a.split)
    pred, P = m.predict(rows)
    with open(a.out_csv, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['case', 'origin', 'p_sample', 'p_instrument', 'p_beam'])
        for r, p, q in zip(rows, pred, P): w.writerow([r['case'], p, *[f'{v:.3f}' for v in q]])
    print(len(rows), 'cases ->', a.out_csv)
    if a.labels:
        y = [r['origin'] for r in rows]
        print(f'{sum(p == t for p, t in zip(pred, y))}/{len(y)} right | macro-F1 {macro(y, pred):.3f} | official-style {official(rows, pred):.1f}')
