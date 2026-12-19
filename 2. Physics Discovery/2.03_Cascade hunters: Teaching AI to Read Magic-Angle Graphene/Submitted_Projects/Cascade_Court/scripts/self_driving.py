"""Self-driving STS on the organisers' virtual instrument: how many spectra does the Court need for a verdict?

Fresh pseudo-experiments (our seed, the official recipe) are measured one gate column at a time under three
policies that share nothing but the instrument:
  agent  - first three columns coarse-to-fine, then always where the plausible cascades disagree most (court/autonomy.py)
  c2f    - coarse-to-fine, non-adaptive: every prefix is a near-uniform gate grid
  sweep  - the usual sequential gate sweep from one end of the window
After each spectrum the Court refits all 86 cascades with the scored task's search and temperature.

    python scripts/self_driving.py --calibrate --known-window --n 6 --seed 404 --budget 20 --out runs/partial_cal.json
    python scripts/self_driving.py --n 8 --seed 303 --budget 10 --init 1 --shard 0/2 --out runs/sd_a.json
    python scripts/self_driving.py --n 8 --seed 303 --budget 10 --init 1 --shard 1/2 --out runs/sd_b.json
    python scripts/sd_summary.py runs/sd_a.json runs/sd_b.json --out results/self_driving.json
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cascade_hunters.forward import Grid
from court.library import Bank, EMAX
from court.match import Matcher, Hypotheses, PSEUDO, prep
from court.synth import make_set
from court.autonomy import run_session

ROOT = Path(__file__).resolve().parents[1]


def q8_map(didv, bias, V):
    """Display copy of a map: per-column z-score on the compared window, clipped to +-3, stored as 0..255."""
    b = np.round(np.asarray(bias, float), 1)
    o = np.argsort(b)
    X = np.asarray(didv, float)[o]
    b = b[o]
    X = np.stack([np.interp(V, b, c) for c in X.T], 1)
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    return np.clip(np.round((X + 3) / 6 * 255), 0, 255).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6, help="maps per level")
    ap.add_argument("--seed", type=int, default=303)
    ap.add_argument("--budget", type=int, default=10)
    ap.add_argument("--init", type=int, default=1, help="spectra taken before the policy starts choosing")
    ap.add_argument("--showcase", type=int, default=3, help="keep full agent traces for the first k maps")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out")
    ap.add_argument("--merge", nargs="+")
    ap.add_argument("--calibrate", action="store_true",
                    help="coarse-to-fine sessions only; fit the temperature for partial maps -> --out")
    ap.add_argument("--cal", default=str(ROOT / "runs" / "partial_cal.json"), help="partial-map temperature file")
    ap.add_argument("--known-window", action="store_true",
                    help="calibrate mode: give the fits the accessible gate window (how runs/partial_cal.json was made; it only "
                         "sets the working temperature the agent uses to choose, reported probabilities are cross-fitted later)")
    a = ap.parse_args()

    if a.merge:
        parts = [json.loads(Path(f).read_text()) for f in a.merge]
        out = dict(parts[0])
        out["maps"] = sorted(sum((p["maps"] for p in parts), []), key=lambda m: m["id"])
        Path(a.out).write_text(json.dumps(out))
        print(f"merged {len(out['maps'])} maps -> {a.out}")
        return

    si, sn = map(int, a.shard.split("/"))
    T_full = json.loads((ROOT / "submission" / "metrics.json").read_text())["temperature"]
    T = T_full
    if not a.calibrate and Path(a.cal).exists():
        T = json.loads(Path(a.cal).read_text())["T"]
    print(f"temperature {T:.3f} (whole maps: {T_full:.3f})", flush=True)
    grid = Grid.like("wong2020-low")
    V = np.round(grid.bias[np.abs(np.round(grid.bias, 1)) <= EMAX], 1)
    bank = Bank(V, PSEUDO["shifts"])
    m = Matcher(bank, Hypotheses())
    names, labels = bank.names, bank.labels
    items = make_set(names, a.n, a.seed, cascades=dict(zip(names, bank.casc)))
    for k, it in enumerate(items):
        it["k"] = k
    items = items[si::sn]
    if a.calibrate:
        from court.posterior import calibrate, posterior, decide
        Ls, tr, rows = [], [], []
        for it in items:
            ci = names.index(it["cascade"])
            truth = tuple(labels[ci])
            r = run_session(m, it, labels, truth, T, "c2f", a.budget, keep_L=True, known_window=a.known_window)
            for st in r["steps"]:
                L = np.array([np.nan if x is None else x for x in st["L"]])
                L[~np.isfinite(L)] = -np.inf
                Ls.append(L); tr.append(ci); rows.append(dict(id=it["id"], level=it["level"], n=st["n"]))
            print(it["id"], it["level"], it["cascade"], "near", [int(s["near"]) for s in r["steps"]], flush=True)
        cal = calibrate(Ls, tr)
        # reliability of the stated near-hit probability at the calibrated temperature
        rel = []
        for L, ci, row in zip(Ls, tr, rows):
            d = decide(posterior(L, cal["T"]), labels)
            from court.autonomy import near
            rel.append(dict(n=row["n"], level=row["level"], p_near=d["p_near"],
                            near=bool(near((d["theta"], d["eps"], d["w0w1"]), tuple(labels[ci])))))
        out = dict(cal, seed=a.seed, n_per_level=a.n, budget=a.budget, policy="c2f", reliability=rel,
                   note="temperature for maps measured in part, fitted on coarse-to-fine sessions of fresh draws")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out))
        print({k: v for k, v in cal.items()}, flush=True)
        return
    maps = []
    for it in items:
        t0 = time.time()
        ci = names.index(it["cascade"])
        truth = tuple(labels[ci])
        rec = dict(id=it["id"], level=it["level"], profile=it["profile"], cascade=it["cascade"],
                   truth=list(truth), n_avail=len(it["gate"]))
        show = it["k"] % a.n == 0 and it["k"] // a.n < a.showcase        # first map of each level
        for pol in ("agent", "c2f", "sweep"):
            r = run_session(m, it, labels, truth, T, pol, a.budget, init=a.init, keep_trace=(show and pol == "agent"),
                            keep_L=True)
            rec[pol] = dict(steps=r["steps"], stop=r["stop"], order=r["order"])
            if show and pol == "agent":
                rec["trace"] = [dict(n=t["n"], next=t["next"], top=t["top"], p_near=t["p_near"], answer=t["answer"],
                                     D=[None if not np.isfinite(x) else round(float(x), 4) for x in t["D"]])
                                for t in r["trace"]]
        if show:
            rec["gate"] = [float(g) for g in it["gate"]]
            rec["V"] = V.tolist()
            rec["map_q8"] = q8_map(it["didv"], it["bias"], V).tolist()
        maps.append(rec)
        s = {p: rec[p]["stop"]["n"] if rec[p]["stop"] else None for p in ("agent", "c2f", "sweep")}
        last = {p: rec[p]["steps"][-1]["near"] for p in ("agent", "c2f", "sweep")}
        print(f"{it['id']} {it['level']:6s} {it['cascade']:26s} stop {s}  near@budget {last}  {time.time()-t0:5.1f}s",
              flush=True)
    out = dict(names=names, labels=labels.tolist(), working_temperature=T, budget=a.budget, seed=a.seed, init=a.init,
               n_per_level=a.n, known_window=False, maps=maps)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    print(f"wrote {a.out}: {len(maps)} maps")


if __name__ == "__main__":
    main()
