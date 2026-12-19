"""Summarise the self-driving sessions: accuracy and calibrated confidence against the number of spectra.

Probabilities on partial maps get their own temperature, fitted by two-fold cross-fitting on the coarse-to-fine
sessions (maps split by parity of their index): each half is scored with the temperature fitted on the other half,
with the same rule as the scored task (maximum likelihood, never sharper than the rule of three allows).

    python scripts/sd_summary.py runs/sd_a.json runs/sd_b.json --out results/self_driving.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from court.posterior import calibrate, posterior, decide
from court.autonomy import near, exact

POL = ("agent", "c2f", "sweep")


def Lvec(step):
    return np.array([-np.inf if x is None else x for x in step["L"]], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop", type=float, default=0.95)
    a = ap.parse_args()
    parts = [json.loads(Path(f).read_text()) for f in a.runs]
    meta = parts[0]
    maps = sorted(sum((p["maps"] for p in parts), []), key=lambda m: m["id"])
    names, labels = meta["names"], np.array(meta["labels"])
    budget = meta["budget"]
    fold = {m["id"]: i % 2 for i, m in enumerate(maps)}

    temps = {}
    for f in (0, 1):
        Ls, tr = [], []
        for m in maps:
            if fold[m["id"]] == f:
                continue
            ci = names.index(m["cascade"])
            for st in m["c2f"]["steps"]:
                Ls.append(Lvec(st)); tr.append(ci)
        temps[f] = calibrate(Ls, tr)
        print(f"fold {f}: temperature from the other half {temps[f]['T']:.3f} "
              f"(ML {temps[f]['T_ml']:.3f}, rule of three {temps[f]['T_rule3']:.3f}, n = {temps[f]['n']})")

    ns = list(range(1, budget + 1))
    table = {p: {n: dict(exact=[], near=[], p_near=[]) for n in ns} for p in POL}
    stops = {p: [] for p in POL}
    per_map = []
    for m in maps:
        ci = names.index(m["cascade"])
        truth = tuple(labels[ci])
        T = temps[fold[m["id"]]]["T"]
        row = dict(id=m["id"], level=m["level"], profile=m["profile"], cascade=m["cascade"], n_avail=m["n_avail"])
        for p in POL:
            seq = []
            for st in m[p]["steps"]:
                L = Lvec(st)
                post = posterior(L, T)
                d = decide(post, labels)
                ans = (d["theta"], d["eps"], d["w0w1"])
                top = np.argsort(-post)[:3]
                rec = dict(n=st["n"], exact_cascade=int(np.argmax(L)) == ci, near=bool(near(ans, truth)),
                           exact=bool(exact(ans, truth)), p_near=float(d["p_near"]), answer=list(ans),
                           top3=[[float(labels[k][0]), float(labels[k][1]), float(labels[k][2]), float(post[k])] for k in top])
                seq.append(rec)
                if st["n"] in table[p]:
                    t = table[p][st["n"]]
                    t["exact"].append(rec["exact_cascade"]); t["near"].append(rec["near"]); t["p_near"].append(rec["p_near"])
            stop = next((s for s in seq if s["p_near"] >= a.stop), None)
            stops[p].append(dict(n=stop["n"] if stop else None, near=stop["near"] if stop else None))
            row[p] = dict(order=m[p]["order"], steps=seq, stop=stops[p][-1])
        per_map.append(row)

    curves = {p: dict(n=ns,
                      exact=[float(np.mean(table[p][n]["exact"])) for n in ns],
                      near=[float(np.mean(table[p][n]["near"])) for n in ns],
                      p_near=[float(np.mean(table[p][n]["p_near"])) for n in ns]) for p in POL}
    summary = {}
    for p in POL:
        st = stops[p]
        done = [s for s in st if s["n"] is not None]
        summary[p] = dict(stopped=len(done), maps=len(st),
                          median_n=float(np.median([s["n"] for s in done])) if done else None,
                          mean_n=float(np.mean([s["n"] for s in done])) if done else None,
                          near_at_stop=float(np.mean([s["near"] for s in done])) if done else None,
                          first_n_all_exact=next((n for i, n in enumerate(ns) if all(v >= 1.0 - 1e-9 for v in curves[p]["exact"][i:])), None),
                          first_n_all_near=next((n for i, n in enumerate(ns) if all(v >= 1.0 - 1e-9 for v in curves[p]["near"][i:])), None))
        print(p, summary[p])
        print("   exact cascade by n:", " ".join(f"{v:.2f}" for v in curves[p]["exact"]))
        print("   near hit by n:     ", " ".join(f"{v:.2f}" for v in curves[p]["near"]))
        print("   mean P(near) by n: ", " ".join(f"{v:.2f}" for v in curves[p]["p_near"]))

    # the operator's knob: stop as soon as P(near hit) >= t; a session that never gets there ends at the budget
    from scipy.stats import beta
    def lower95(k, n):
        """One-sided 95 % lower confidence bound on a success rate (Clopper-Pearson)."""
        return float(0.05 ** (1.0 / n)) if k == n else (float(beta.ppf(0.05, k, n - k + 1)) if k > 0 else 0.0)
    thresholds = {}
    for p in POL:
        rows_t = []
        for t in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99):
            ns_, ok_, reached = [], [], 0
            for row in per_map:
                seq = row[p]["steps"]
                hit = next((s_ for s_ in seq if s_["p_near"] >= t), None)
                reached += hit is not None
                s_ = hit or seq[-1]
                ns_.append(s_["n"]); ok_.append(s_["near"])
            k = int(sum(ok_)); nn = len(ok_)
            rows_t.append(dict(t=t, median_n=float(np.median(ns_)), mean_n=float(np.mean(ns_)), near=k, maps=nn,
                               reached=reached, lower95=lower95(k, nn)))
        thresholds[p] = rows_t
        print(p, "knob:", "  ".join(f"t={r['t']:.2f}: {r['mean_n']:.2f} spectra, {r['near']}/{r['maps']} near (>= {100*r['lower95']:.0f} %)" for r in rows_t))

    # replays for the page: the maps that kept full traces
    shows = []
    for m, row in zip(maps, per_map):
        if "trace" not in m:
            continue
        shows.append(dict(id=m["id"], level=m["level"], profile=m["profile"], cascade=m["cascade"],
                          truth=m["truth"], gate=m["gate"], V=m["V"], map_q8=m["map_q8"],
                          agent=row["agent"], sweep=row["sweep"], c2f=row["c2f"],
                          D=[t["D"] for t in m["trace"]]))
    n_avail = [m["n_avail"] for m in maps]
    out = dict(seed=meta["seed"], n_maps=len(maps), n_per_level=meta["n_per_level"], budget=budget, init=meta["init"],
               working_temperature=meta["working_temperature"], stop_p=a.stop,
               temperatures={str(k): v["T"] for k, v in temps.items()},
               n_avail=dict(min=int(min(n_avail)), max=int(max(n_avail)), mean=float(np.mean(n_avail))),
               curves=curves, summary=summary, thresholds=thresholds, maps=per_map, showcase=shows,
               levels={lv: sum(1 for m in maps if m["level"] == lv) for lv in ("easy", "medium", "hard")})
    Path(a.out).write_text(json.dumps(out))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
