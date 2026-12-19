"""Capacity-matched placebo: the same 17 channels, but per frame
the four orientation sectors are randomly permuted within each band and xx/yy swapped at random,
so orientation identity is destroyed while magnitudes and channel count are kept."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    src, dst = args.source, args.destination
    dst.mkdir()
    for f in sorted(src.glob("vol_*.npz")):
        z = dict(np.load(f))
        F = z["feats"].copy()
        for i, h in enumerate(z["hashes"]):
            r = np.random.default_rng(int(str(h), 16) % (2**63))
            for b in (2, 6):
                F[i, b : b + 4] = F[i, b + r.permutation(4)]
            for a in (10, 13):
                if r.random() < 0.5:
                    F[i, [a, a + 1]] = F[i, [a + 1, a]]
        z["feats"] = F
        np.savez_compressed(dst / f.name, **z)
    print("ok")


if __name__ == "__main__":
    main()
