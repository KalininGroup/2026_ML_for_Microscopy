"""mean of evaluate.py CSV columns. usage: summ12.py eval.csv [...]"""
import sys, pandas as pd
for f in sys.argv[1:]:
    d = pd.read_csv(f); cols = [c for c in ("PSNR", "SSIM", "Pearson", "gradient_Pearson", "uncertainty_vs_error_Pearson", "coverage_90") if c in d]
    print(f"{f:60s} n={len(d)} " + " ".join(f"{c}={d[c].mean():.4f}" for c in cols))
