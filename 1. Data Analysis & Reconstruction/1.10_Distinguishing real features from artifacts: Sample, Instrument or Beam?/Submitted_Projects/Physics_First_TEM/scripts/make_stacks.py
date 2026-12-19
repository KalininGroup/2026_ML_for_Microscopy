"""Registered-stack tensors for the P3b student CNN.

    python scripts/make_stacks.py --feat results/raw/feat_v3.csv --series sim_data/v3/series --out results/raw/stack_v3.npz
    python scripts/make_stacks.py --feat results/raw/feat_challenge.csv --dev --out results/raw/stack_dev.npz

Input per series: the registration shifts already computed by the feature extraction (aux column), so the student
sees exactly the registration the rules use. Channels (56 x 56 after 2x2 binning):
  0-3: Poisson z-maps of consecutive registered differences, (r_k - r_{k-1}) / sqrt(r_k + r_{k-1}), zero outside
       the common overlap; for bio, step 1->2 is zeroed (the declared nuisance step, as in the features);
  4:   frame-0 contrast, (f0 / mean - 1) * sqrt(counts_per_px) (structure in noise units).
Scalars: the 7 declared prior/metadata features (pri_*), as in the classifier.
The 60 test series are never read (--dev keeps split == 'dev' only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sib.io import DATA, load_cases  # noqa: E402
from sib.models import PRIOR  # noqa: E402
from sib.registration import fshift  # noqa: E402

N = 112


def _mask(dy: float, dx: float) -> np.ndarray:
    m = np.ones((N, N), bool)
    iy, ix = int(np.ceil(abs(dy))) + 1, int(np.ceil(abs(dx))) + 1
    if dy >= 0:
        m[:iy] = False
    else:
        m[N - iy:] = False
    if dx >= 0:
        m[:, :ix] = False
    else:
        m[:, N - ix:] = False
    return m


def stack(frames: np.ndarray, shifts: np.ndarray, cpp: float, bio: bool) -> np.ndarray:
    f = frames.astype(np.float64)
    reg = [f[0]] + [fshift(f[k], *shifts[k]) for k in range(1, len(f))]
    masks = [np.ones((N, N), bool)] + [_mask(*shifts[k]) for k in range(1, len(f))]
    out = np.zeros((5, N // 2, N // 2), np.float32)
    for k in range(1, len(f)):
        if bio and k == 2:
            continue
        a, b = np.clip(reg[k], 0, None), np.clip(reg[k - 1], 0, None)
        z = (a - b) / np.sqrt(a + b + 1.0)
        z[~(masks[k] & masks[k - 1])] = 0.0
        out[k - 1] = z.reshape(N // 2, 2, N // 2, 2).sum((1, 3)) / 2.0  # 2x2 sum / 2 keeps unit variance
    c = (f[0] / f[0].mean() - 1.0) * np.sqrt(cpp)
    out[4] = c.reshape(N // 2, 2, N // 2, 2).mean((1, 3))
    return np.clip(out, -20, 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True)
    ap.add_argument("--series", default=None)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = pd.read_csv(ROOT / a.feat)
    if a.dev:
        df = df[df.split == "dev"].reset_index(drop=True)  # never the test split
        files = {c.case: DATA / c.file for c in load_cases() if c.split == "dev"}
    else:
        files = {n: ROOT / a.series / f"{n}.npz" for n in df.case}
    cpp = {c.case: c.counts_per_px for c in load_cases()} if a.dev else None
    X, keep = [], []
    for i, r in df.iterrows():
        aux = json.loads(r["aux"])
        d = np.load(files[r["case"]])
        c = cpp[r["case"]] if a.dev else float(10 ** r["pri_log_counts"])  # log10 in physics_priors
        X.append(stack(d["frames"], np.asarray(aux["shifts"]), c, r["specimen"] == "bio"))
        keep.append(i)
    df = df.loc[keep].reset_index(drop=True)
    np.savez_compressed(ROOT / a.out, X=np.stack(X).astype(np.float16), S=df[PRIOR].to_numpy(np.float32),
                        case=df.case.to_numpy(str), specimen=df.specimen.to_numpy(str),
                        label=df.label.fillna("").to_numpy(str))
    print(len(df), "stacks ->", a.out)


if __name__ == "__main__":
    main()
