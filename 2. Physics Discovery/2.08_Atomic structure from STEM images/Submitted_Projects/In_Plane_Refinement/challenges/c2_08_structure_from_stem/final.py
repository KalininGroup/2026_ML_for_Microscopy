"""Puts the learned heights into the answers of solve.py and scores them. python final.py val | test     (test: predictions only are written; export.py scores them)"""
import collections, json, pickle, sys
import numpy as np
from solve import ROOT, EDGE, count, score, split
from data import load
from cell import Cell
from heights import blend, learn, predict, prepare, tables
TAU = .01                                       # chosen on the first half of validation


def replaced(p, h, gap=EDGE):
    h = h - (h.max() + h.min()) / 2; c = float(np.ptp(h)) + gap; x = np.array(p["x"]); x[:, 2] = h / c + .5; return dict(p, x=x.tolist(), abc=[*p["abc"][:2], c])


def show(nm, S):
    m = [s for s in S if s and s["rms"] is not None]; a = np.array([s["rmsA"] for s in m])
    print(f"{nm:26s} n {len(S)} matched {len(m) / len(S):.3f} | RMSD {a.mean():.3f} A, median {np.median(a):.3f}, below .1 A {(a < .1).sum() / len(S):.3f} | normalised {np.mean([s['rms'] for s in m]):.4f} | a {np.mean([s['a'] for s in S if s]):.3f}")


if __name__ == "__main__":
    what = sys.argv[1]; rad, ms, n = learn("full" if what == "test" else ""); O = [o for o in pickle.load(open(ROOT / f"outputs/2.08/transfer_{what}{'full' if what == 'test' else ''}.pkl", "rb")) if o["refs"]]; prepare(O); R = tables(O, rad)
    new = {o["id"]: blend(o, r[1], r[2], predict(ms, r[0]), TAU) for o, r in zip(O, R)}; sure = {o["id"]: float(predict(ms, r[0]).min()) for o, r in zip(O, R)}
    T = [o for o in pickle.load(open(ROOT / f"outputs/2.08/transfer_train{'full' if what == 'test' else ''}.pkl", "rb")) if o["refs"]]; cell = Cell(T, load("train") if what == "test" else split()[0]); gap = {o["id"]: cell(o, float(np.ptp(new[o["id"]]))) for o in O}
    old = json.load(open(ROOT / f"outputs/2.08/chosen_{what}.json")); out = []
    for i, p, e, t, s in old: q = None if p is None else replaced({k: v for k, v in p.items() if k != "others"}, new[i], gap[i]) if i in new else p; out.append([i, q, e, t, None, sure.get(i)])
    if what == "val":
        tr, va = split(); D = {d["id"]: d for d in va}; seen = {tuple(sorted(count(d["formula"]).items())) for d in tr}; B = [s for *_, s in old]; S = [score(q[1], D[q[0]]) for q in out]
        for q, s in zip(out, S): q[4] = s
        show("before", B); show("learned heights", S); k = np.array([tuple(sorted(count(D[q[0]]["formula"]).items())) in seen for q in out])
        for nm, w in (("formula in training", k), ("formula new", ~k)): show(nm + ", before", [s for s, j in zip(B, w) if j]); show(nm, [s for s, j in zip(S, w) if j])
        show("first 175", S[:175]); show("second 175", S[175:]); u = np.array([q[5] if q[5] else 9 for q in out]); r = np.array([s["rmsA"] if s and s["rmsA"] is not None else 1.5 for s in S]); o = np.argsort(u)
        print("sorted by the predicted error, mean RMSD of each fifth (no match = 1.5):", [round(float(r[q].mean()), 3) for q in np.array_split(o, 5)])
        for j in np.argsort(-r)[:22]: print(out[j][0][:24], D[out[j][0]]["formula"], "before %s now %s predicted %.3f" % (B[j] and B[j]["rmsA"], S[j] and S[j]["rmsA"], u[j]))
    json.dump(out, open(ROOT / f"outputs/2.08/final_{what}.json", "w"), default=float)
