"""Fit every map of a split and save the evidence of all 86 grid cascades per map.

    python scripts/fit_set.py --split dev   --out runs/dev.npz
    python scripts/fit_set.py --split test  --out runs/test.npz
    python scripts/fit_set.py --split synth --n 40 --seed 101 --out runs/synth_101.npz   # fresh draws, our seed
    add --shard 0/2 and --shard 1/2 to split the work over two processes (merge with scripts/merge.py)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cascade_hunters.io import pseudo_ids, load_pseudo, dev_answers, theory_index
from cascade_hunters.forward import Grid
from court.library import Bank, EMAX
from court.match import Matcher, Hypotheses, PSEUDO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test", "synth"])
    ap.add_argument("--n", type=int, default=40, help="synth: maps per level")
    ap.add_argument("--seed", type=int, default=101, help="synth: seed")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))

    grid = Grid.like("wong2020-low")
    V = np.round(grid.bias[np.abs(np.round(grid.bias, 1)) <= EMAX], 1)
    t0 = time.time()
    bank = Bank(V, PSEUDO["shifts"])
    m = Matcher(bank, Hypotheses())
    print(f"bank: {len(bank.names)} cascades, {bank.N} rows, {time.time()-t0:.1f} s", flush=True)

    if a.split == "synth":
        from court.synth import make_set
        items = make_set(bank.names, a.n, a.seed, cascades=dict(zip(bank.names, bank.casc)))
    else:
        ans = dev_answers() if a.split == "dev" else {}
        items = []
        for pid in pseudo_ids(a.split):
            pe = load_pseudo(pid, a.split)
            it = dict(id=pid, level=pe["meta"].get("level", ""), bias=pe["bias"], gate=pe["gate"], didv=pe["didv"])
            if pid in ans:
                it.update(cascade=ans[pid]["cascade"], profile=ans[pid].get("profile", ""))
            items.append(it)
    items = items[si::sn]

    rows = []
    for k, it in enumerate(items):
        t1 = time.time()
        r = m.fit(it["didv"], it["bias"], it["gate"])
        best = int(np.nanargmax(r["L"]))
        inf = r["info"][best]
        rows.append(dict(id=it["id"], level=it["level"], profile=it.get("profile", ""), cascade=it.get("cascade", ""),
                         L=r["L"].tolist(),
                         best=dict(name=bank.names[best], variant=inf["variant"], V_cnp=inf["V_cnp"], dV=inf["dV"],
                                   c_nl=inf["c_nl"], dE0=inf["dE0"], gamma=inf["gamma"]),
                         truth_params={k2: float(v) for k2, v in it.get("params", {}).items()}))
        tag = "" if not it.get("cascade") else ("ok " if bank.names[best] == it["cascade"] else "MISS")
        print(f"[{k+1}/{len(items)}] {it['id']} {it['level']:6s} {bank.names[best]:26s} {tag} {time.time()-t1:4.1f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(names=bank.names, labels=bank.labels.tolist(), rows=rows)))
    print(f"wrote {a.out}: {len(rows)} maps")


if __name__ == "__main__":
    main()
