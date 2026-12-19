"""Print how many tokens each model has used so far (from results/usage.csv).

    python scripts/usage.py
Compare with the Spending & usage page in the Claude Console for the money side.
"""
import sys
from pathlib import Path

import pandas as pd

f = Path(sys.argv[1] if len(sys.argv) > 1 else "results/usage.csv")
if not f.exists():
    sys.exit(f"No usage logged yet ({f}).")
df = pd.read_csv(f)
t = df.groupby(["role", "model"])[["input_tokens", "output_tokens"]].sum()
t["calls"] = df.groupby(["role", "model"]).size()
print(t.to_string())
print(f"\nTotal: {int(df.input_tokens.sum()):,} input + {int(df.output_tokens.sum()):,} output tokens in {len(df)} calls")
