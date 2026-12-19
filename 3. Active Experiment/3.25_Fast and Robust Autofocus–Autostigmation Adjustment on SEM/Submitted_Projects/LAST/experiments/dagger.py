"""Grouped DAgger training and table-twin evaluation for plain vs directional-feature policies."""

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from last import features as afasfeat
from last.observations import load_table
from last.training import batch_rollout, fit

ARMS = {
    "plain": afasfeat.PLAIN,
    "rich": list(range(afasfeat.F)),
    "placebo": list(range(afasfeat.F)),
}


def load(vols, tdir):
    T = {}
    for v in vols:
        table, half, z = load_table(Path(tdir) / f"{v}.npz")
        T[v] = (table, half, z)
    return T


def starts_of(T):
    return [
        (v, t[0], t[1], tuple(int(q) for q in p))
        for v, t in T.items()
        for p, r in zip(t[2]["pos"], t[2]["recorded"])
        if r
    ]


def summarize(out):
    byv = {}
    for v, s, o, k in out:
        byv.setdefault(v, []).append((o == "success", k))
    per = {v: float(np.mean([a for a, _ in r])) for v, r in byv.items()}
    return dict(
        macro=float(np.mean(list(per.values()))),
        pooled=float(np.mean([o == "success" for _, _, o, _ in out])),
        mean_charges=float(np.mean([k for *_, k in out])),
        per_volume=per,
        outcomes={
            o: sum(1 for x in out if x[2] == o)
            for o in ("success", "wrong_stop", "truncated", "left_area")
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--per-round", type=int, default=8000)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--tables", default=str(Path(__file__).parent / "tables"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(a.seed)
    ch = ARMS[a.arm]
    T = load(a.train, a.tables)
    rec = np.concatenate([t[2]["feats"][t[2]["recorded"]] for t in T.values()])
    mean, std = rec[:, ch].mean(0), rec[:, ch].std(0) + 1e-8
    S = starts_of(T)
    log = []
    t0 = time.time()
    vols = sorted(T)
    half = set(rng.permutation(vols)[: len(vols) // 2].tolist())

    def pick(n, pool=None):
        P = [s for s in S if pool is None or s[0] in pool]
        return [P[i] for i in rng.choice(len(P), min(n, len(P)), replace=False)]

    # The original pilot consumed this sample before collecting tagged oracle rows.
    pick(a.per_round)

    def collect_oracle(jobs):
        Xs, Ys, Vs = [], [], []
        for v in sorted({j[0] for j in jobs}):
            _, x, y = batch_rollout(
                [j for j in jobs if j[0] == v], 50, ch, mean, std, collect=True
            )
            Xs.append(x)
            Ys.append(y)
            Vs += [v] * len(y)
        return np.concatenate(Xs), np.concatenate(Ys), np.array(Vs)

    X, Y, V = collect_oracle(pick(a.per_round))
    log.append(dict(round=0, n=len(Y), secs=time.time() - t0))
    print(log[-1], flush=True)
    for r in range(1, a.rounds):
        A = np.isin(V, list(half))
        new = []
        for fitmask, pool in ((A, set(vols) - half), (~A, half)):
            m = fit(X[fitmask], Y[fitmask], a.seed + r, a.iters)
            for cap in (25, 50):
                jobs = pick(a.per_round // 4, pool)
                for v in sorted({j[0] for j in jobs}):
                    res, xr, yr = batch_rollout(
                        [j for j in jobs if j[0] == v],
                        cap,
                        ch,
                        mean,
                        std,
                        model=m,
                        collect=True,
                    )
                    new.append((xr, yr, [v] * len(yr), res))
        X = np.concatenate([X] + [n[0] for n in new])
        Y = np.concatenate([Y] + [n[1] for n in new])
        V = np.concatenate([V] + [np.array(n[2]) for n in new])
        succ = [o == "success" for n in new for _, _, o, _ in n[3]]
        log.append(
            dict(
                round=r,
                n=len(Y),
                crossfit_success=float(np.mean(succ)),
                secs=time.time() - t0,
            )
        )
        print(log[-1], flush=True)
    model = fit(X, Y, a.seed, a.iters)
    log.append(dict(final_fit=True, n=len(Y), secs=time.time() - t0))
    print(log[-1], flush=True)
    with open(out / f"model-{a.arm}.pkl", "wb") as f:
        pickle.dump(
            dict(
                model=model,
                ch=ch,
                mean=mean,
                std=std,
                train=a.train,
                arm=a.arm,
                log=log,
            ),
            f,
        )
    summ = dict(arm=a.arm, train=a.train, test=a.test, log=log, eval={})
    if a.test:
        TT = load(a.test, a.tables)
        ST = starts_of(TT)
        for cap in (25, 50):
            for reserve in (False, True):
                res, _, _ = batch_rollout(
                    ST, cap, ch, mean, std, model=model, reserve=reserve
                )
                key = f"cap{cap}{'_reserve' if reserve else ''}"
                summ["eval"][key] = summarize(res)
                with open(out / f"episodes-{a.arm}-{key}.json", "w") as f:
                    json.dump([[v, list(s), o, k] for v, s, o, k in res], f)
                print(
                    key,
                    {
                        k: summ["eval"][key][k]
                        for k in ("macro", "pooled", "mean_charges", "outcomes")
                    },
                    flush=True,
                )
    (out / f"summary-{a.arm}.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
