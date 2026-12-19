"""python -m method --data data/prepared/ladder-30 --split validation --out outputs/validation"""
import argparse

import matplotlib

matplotlib.use("Agg")
from .report import figure, run

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--split", default="validation", choices=["validation", "test"])
p.add_argument("--out", required=True)
a = p.parse_args()
for name, table in run(a.data, a.split, a.out).items():
    print(f"\n{name}\n{table.round(4).to_string(index=False)}")
figure(a.data, a.split, a.out)
