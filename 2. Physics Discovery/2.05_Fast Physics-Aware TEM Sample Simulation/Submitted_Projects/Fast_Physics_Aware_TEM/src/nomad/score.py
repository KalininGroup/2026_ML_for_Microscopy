"""Official score on the NOMAD frames kept for testing: score.py SOLUTION|ceiling OUT.json WORKERS [FRAMES per specimen]"""
import json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))


def one(a):
    sol, k, files = a
    import common as Q
    from mlm3 import hrtem_desc as hd
    try:
        T, p = Q.truth(files); d = Q.description(p, True)
        r = hd.score_frame(T.copy() if sol == "ceiling" else hd.load_solution(sol).generate(d), T, d)
    except Exception as e: r = dict(score=0.0, note="error: %r" % e)
    r.update(sample=k.rsplit("_s", 1)[0], frame=k)
    return hd._jsonable(r)


if __name__ == "__main__":
    import common as Q, os
    sol, n = sys.argv[1], int(sys.argv[4]) if len(sys.argv) > 4 else 10
    g = defaultdict(list)
    for k, v in sorted(Q.frames(Path(os.environ["HK"]) / "data/nomad", True).items()): g[k.rsplit("_s", 1)[0]].append((sol, k, v))
    with ProcessPoolExecutor(int(sys.argv[3])) as ex: rows = list(ex.map(one, [c for v in g.values() for c in v[:n]]))
    m = {s: [r["score"] for r in rows if r["sample"] == s] for s in g}; mean = sum(max(0, sum(v) / len(v)) for v in m.values()) / len(m)
    json.dump(dict(score=mean, cases=rows), open(sys.argv[2], "w"), indent=1)
    print(sol, "NOMAD test frames %d, mean over %d specimens %.4f" % (len(rows), len(m), mean), [r["note"] for r in rows if str(r.get("note", "")).startswith("error")][:5])
    for s, v in m.items(): print("  %-24s %.3f  %s" % (s, sum(v) / len(v), " ".join("%.2f" % x for x in v)))
