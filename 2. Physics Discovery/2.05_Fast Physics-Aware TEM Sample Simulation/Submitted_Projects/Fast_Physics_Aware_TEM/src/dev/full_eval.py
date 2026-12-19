"""Official draw and score of one seed, specimens in parallel: full_eval.py SOLUTION SEED OUT WORKERS (same cases as the CLI)."""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def one(a):
    path, (s, x, y, sseed, df) = a
    from mlm3 import hrtem_desc as hd
    desc = hd.describe(s, x, y, specimen_seed=sseed, defocus_nm=df); c = os.environ.get("TRUTH")   # TRUTH: folder that keeps the reference images
    f = c and os.path.join(c, "%s_%d_%.0f_%.0f_%.1f.npy" % (s, sseed, x, y, df))
    if f and os.path.exists(f): truth = np.load(f)
    else:
        truth = hd.render_truth(desc)
        if f: np.save(f + ".%d.npy" % os.getpid(), truth); os.replace(f + ".%d.npy" % os.getpid(), f)
    g = hd.load_solution(path).generate; t0 = time.time()
    try: r = hd.score_frame(g(desc), truth, desc)
    except Exception as e: r = dict(score=0.0, note="error: %r" % e)
    r.update(sample=s, x_nm=x, y_nm=y, specimen_seed=sseed, defocus_nm=df, solution_seconds=time.time() - t0)
    return hd._jsonable(r)


if __name__ == "__main__":
    from mlm3 import hrtem_desc as hd
    path, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    with ProcessPoolExecutor(int(sys.argv[4])) as ex: rows = list(ex.map(one, [(path, c) for c in hd.test_set(seed)]))
    score = sum(max(r["score"], 0) for r in rows) / len(rows)
    json.dump(dict(seed=seed, score=score, cases=rows), open(out, "w"), indent=1)
    print(path, seed, "%.4f" % score); [print("  %-24s %.3f %s" % (r["sample"], r["score"], r.get("note", ""))) for r in rows]
