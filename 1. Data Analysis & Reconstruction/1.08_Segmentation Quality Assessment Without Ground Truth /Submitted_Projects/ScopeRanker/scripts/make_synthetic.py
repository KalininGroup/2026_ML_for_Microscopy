import argparse, sys
sys.path.insert(0, ".")
from src.data_loader import generate_dataset
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="outputs/synthetic_demo")
ap.add_argument("--n-rois", type=int, default=8)
ap.add_argument("--ndim", type=int, default=2, choices=[2, 3])
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
print("SYNTHETIC dataset written to", generate_dataset(a.out, a.n_rois, a.ndim, seed=a.seed))
