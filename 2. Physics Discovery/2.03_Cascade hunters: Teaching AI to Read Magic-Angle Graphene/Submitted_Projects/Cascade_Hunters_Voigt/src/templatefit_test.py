"""Second opinion: run method B (physics template fit, no learning) on TEST items as an
independent second opinion on the CNN's picks. Order: items where CNN and baseline disagree beyond near
tolerance, then other disagreements, then a random sample of agreements. Time-boxed. Truth stays hidden:
this measures agreement between two methods, not accuracy.
Writes the per-item rows; results/templatefit_test.json also holds a "summary" block (counts of these rows)."""
import sys, os, time, json, csv
HERE = os.path.dirname(os.path.abspath(__file__)); SOLDIR = os.path.dirname(HERE); sys.path.insert(0, HERE)
import common, numpy as np, torch, cascade_hunters as ch
from fit import Library, fit_map
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 1200.0
torch.cuda.set_per_process_memory_fraction(0.3)
rd = lambda p: {r["id"]: r for r in csv.DictReader(open(p))}
A = rd(f"{SOLDIR}/predictions/submission_test.csv"); Bl = rd(f"{SOLDIR}/predictions/baseline_test.csv")
def rel(a, b):
    dt = abs(float(a["theta"]) - float(b["theta"])); de = abs(float(a["eps"]) - float(b["eps"])); w = abs(float(a["w0w1"]) - float(b["w0w1"])) < 1e-6
    return "exact" if dt < 1e-6 and de < 1e-6 and w else ("near" if dt <= 0.0201 and de <= 1.0001 and w else "far")
ids = ch.pseudo_ids("test"); grp = {i: rel(A[i], Bl[i]) for i in ids}
rng = np.random.default_rng(0); ex = [i for i in ids if grp[i] == "exact"]; rng.shuffle(ex)
order = [i for i in ids if grp[i] == "far"] + [i for i in ids if grp[i] == "near"] + list(ex)
lib = Library(); idx = {r["name"]: r for r in ch.theory_index()}; out = []; t0 = time.time()
for pid in order:
    if time.time() - t0 > BUDGET: break
    pe = ch.load_pseudo(pid, "test"); b = fit_map(lib, pe["didv"], pe["bias"], pe["gate"] / 9.5, n_rand=256, n_ref=2)
    c = np.asarray(b["corr"]); o = np.argsort(-c); r = idx[b["names"][o[0]]]
    row = dict(id=pid, level=pe["meta"].get("level", ""), cnn_vs_baseline=grp[pid], theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"],
               corr=float(c[o[0]]), gap=float(c[o[0]] - c[o[1]]), fit_vs_cnn=rel(r, A[pid]), fit_vs_baseline=rel(r, Bl[pid]))
    out.append(row); print(len(out), pid, row["cnn_vs_baseline"], row["fit_vs_cnn"], row["fit_vs_baseline"], round(time.time() - t0), flush=True)
from collections import Counter as C
W = {"easy": 1, "medium": 2, "hard": 3}; lv = C(r["level"] for r in out)
wn = lambda key: sum(W[l] * sum(1 for r in out if r["level"] == l and r[key] != "far") / lv[l] for l in W if lv[l]) / sum(W[l] for l in W if lv[l])
summary = dict(n=len(out), seconds=time.time() - t0, fit_vs_cnn=dict(C(r["fit_vs_cnn"] for r in out)),
    by_level={l: dict(C(r["fit_vs_cnn"] for r in out if r["level"] == l)) for l in W},
    by_cnn_vs_baseline={k: dict(C(r["fit_vs_cnn"] for r in out if r["cnn_vs_baseline"] == k)) for k in ("exact", "near", "far")},
    fit_vs_baseline_where_cnn_baseline_far=dict(C(r["fit_vs_baseline"] for r in out if r["cnn_vs_baseline"] == "far")),
    weighted_near_agreement_fit_vs_cnn=wn("fit_vs_cnn"), weighted_near_agreement_fit_vs_baseline=wn("fit_vs_baseline"),
    far_items=[r for r in out if r["fit_vs_cnn"] == "far"],
    evaluated_on="agreement between two methods on the hidden-answer test split; NOT accuracy")
os.makedirs(f"{SOLDIR}/results", exist_ok=True)
json.dump(dict(note="Method B on test items; agreement only, truth hidden", summary=summary, rows=out),
          open(f"{SOLDIR}/results/templatefit_test.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in summary.items() if k != "far_items"}, indent=1))
