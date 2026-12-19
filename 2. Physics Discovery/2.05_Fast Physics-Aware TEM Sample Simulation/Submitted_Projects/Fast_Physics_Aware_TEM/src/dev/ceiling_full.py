"""Ceiling of the track-1 score: the reference image scored against itself on the official draw. ceiling_full.py SEED OUTDIR"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from mlm3 import hrtem_desc as hd


def one(c):
    s, x, y, sseed, df = c
    desc = hd.describe(s, x, y, specimen_seed=sseed, defocus_nm=df)
    truth = hd.render_truth(desc)
    r = hd.score_frame(truth.copy(), truth, desc)
    return dict(sample=s, x_nm=x, y_nm=y, specimen_seed=sseed, score=float(r["score"]))


if __name__ == "__main__":
    seed = int(sys.argv[1])
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(one, hd.test_set(seed)))
    score = sum(max(r["score"], 0.0) for r in rows) / len(rows)
    json.dump(dict(seed=seed, score=score, cases=rows), open("%s/ceiling__%d.json" % (sys.argv[2], seed), "w"), indent=1)
    print("ceiling", seed, round(score, 4))
