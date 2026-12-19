"""How well does where the sample moved last predict where it moves next?

Both negative results in this entry (uncertainty-guided line choice barely
beats even spacing, and the intervals under-cover where the cell moved) have
the same candidate cause: the motion signal available from frames t-2 and t-1
says little about the motion between t-1 and t. This measures that directly.
"""
import os
import sys
import csv
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES, IMG = os.path.join(ROOT, "results"), os.path.join(ROOT, "data", "Images")


def main():
    seqs = C.index_sequences(IMG)
    out = []
    for split, sess in (("dev", C.DEV_SESSIONS), ("held", C.HELD_SESSIONS)):
        for ti, (day, p0, p1, p2) in enumerate(C.triplets(seqs, sess)):
            f0, f1, f2 = C.load_frame(p0), C.load_frame(p1), C.load_frame(p2)
            past = C.motion_proxy(f1, f0)            # t-2 -> t-1, available
            a, b = C.fit_affine(f1, f2, np.ones(f2.shape, bool))
            fut = np.abs(f2 - (a * f1 + b))          # t-1 -> t, the truth
            fut_s = C.motion_proxy(f2, f1)           # same smoothing as `past`
            rp = float(np.corrcoef(past.ravel(), fut_s.ravel())[0, 1])
            rr = float(np.corrcoef(past.mean(1), fut_s.mean(1))[0, 1])
            # how much of the next interval's movement sits in the rows that
            # moved most in the previous interval
            k = max(1, past.shape[0] // 10)
            top = np.argsort(-past.mean(1))[:k]
            share = float(fut.mean(1)[top].sum() / fut.mean(1).sum())
            out.append(dict(split=split, session=day, triplet=ti,
                            r_pixelwise=rp, r_rowwise=rr,
                            share_top10pct_rows=share, chance_share=k / past.shape[0]))
    with open(os.path.join(RES, "motion_persistence.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        for r in out:
            wr.writerow(r)
    summ = {}
    for split in ("dev", "held"):
        s = [r for r in out if r["split"] == split]
        summ[split] = dict(
            n_triplets=len(s),
            r_pixelwise_mean=float(np.mean([r["r_pixelwise"] for r in s])),
            r_rowwise_mean=float(np.mean([r["r_rowwise"] for r in s])),
            share_top10pct_rows=float(np.mean([r["share_top10pct_rows"] for r in s])),
            chance_share=0.1)
    with open(os.path.join(RES, "motion_persistence.json"), "w") as fh:
        json.dump(summ, fh, indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
