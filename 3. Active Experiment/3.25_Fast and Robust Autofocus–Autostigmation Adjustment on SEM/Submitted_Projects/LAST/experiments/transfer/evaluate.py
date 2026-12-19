"""Table-twin rollouts: A (L+E) vs B/C (L+E plus one CNN jump at scan 3). Cap 25, steer_lmin reserve.
Usage: python -m experiments.transfer.evaluate G1 output.json [--predictions DIR] [--tables DIR]"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from last.observations import MOVES, Episode, load_table, observe

from ..checkpoints import ROOT
from ..checkpoints import load as load_checkpoint
from ..groups import GROUPS

CAP = 25


def episode(table, half, start, cap, ch, mean, std, jump):
    """episode_gen(reserve=True, rscore='lmin') plus, when jump is given, one paid move to J after scan 2."""
    pos = tuple(start)
    ep = Episode(table[pos], cap)
    first = None
    while True:
        x = observe(ep, ch, mean, std)
        a, p = yield x
        ep.pstop[ep.u] = p
        if ep.steps == 1:
            first = a
        if a != 0 and ep.steps == cap - 1:  # reserve: return to best lmin and stop
            best = max(ep.seen, key=lambda q: ep.seen[q][0])
            if best != ep.u:
                d = tuple(b - c for b, c in zip(best, ep.u))
                pos = tuple(q + e for q, e in zip(pos, d))
                ep.acquired(best, table[pos])
            return ("success" if pos == (0, 0, 0) else "wrong_stop"), ep, first
        if a == 0:
            return ("success" if pos == (0, 0, 0) else "wrong_stop"), ep, first
        if ep.steps >= cap:
            return "truncated", ep, first
        d = MOVES[a]
        npos = tuple(q + e for q, e in zip(pos, d))
        if any(abs(npos[i]) > half[i] + 2 for i in range(3)):
            ep.steps += 1
            return "left_area", ep, first
        pos = npos
        ep.acquired(tuple(q + e for q, e in zip(ep.u, d)), table[pos])
        if jump is not None and ep.steps == 2 and ep.steps < cap - 1:
            assert MOVES[jump["a1"]] == ep.u, (
                "jump was predicted for a different first move"
            )
            J = tuple(int(np.clip(np.rint(c), -6, 6)) for c in jump["pred"])
            delta = tuple(j - u for j, u in zip(J, ep.u))
            if sum(abs(c) for c in delta) >= 2:
                npos = tuple(q + e for q, e in zip(pos, delta))
                if any(abs(npos[i]) > half[i] + 2 for i in range(3)):
                    ep.steps += 1
                    return "left_area", ep, first
                pos = npos
                ep.acquired(J, table[pos])
                ep.jumped = True


def rollout(group, jumps, tables=ROOT / "tables"):
    pol = load_checkpoint(group)
    m = pol["model"]
    cls = list(m.classes_)
    gens, cur, meta = {}, {}, {}
    for v in GROUPS[group]:
        table, half, z = load_table(tables / f"{v}.npz")
        for p, r in zip(z["pos"], z["recorded"]):
            if not r:
                continue
            s = tuple(int(c) for c in p)
            k = f"{v}|{s[0]},{s[1]},{s[2]}"
            g = episode(
                table,
                half,
                s,
                CAP,
                pol["ch"],
                pol["mean"],
                pol["std"],
                None if jumps is None else jumps.get(k),
            )
            gens[k] = g
            cur[k] = next(g)
            meta[k] = (v, s)
    res = {}
    while gens:
        ids = list(gens)
        P = m.predict_proba(np.stack([cur[i] for i in ids]))
        acts = [cls[j] for j in P.argmax(1)]
        ps = P[:, cls.index(0)]
        for i, a, p in zip(ids, acts, ps):
            try:
                cur[i] = gens[i].send((int(a), float(p)))
            except StopIteration as e:
                out, ep, first = e.value
                v, s = meta[i]
                res[i] = dict(
                    vol=v,
                    start=s,
                    dist=sum(abs(c) for c in s),
                    outcome=out,
                    success=out == "success",
                    scans=ep.steps,
                    ever=tuple(-c for c in s) in ep.seen,
                    jumped=getattr(ep, "jumped", False),
                    first=first,
                )
                del gens[i], cur[i]
    return res


def summarize(res, group):
    vols = GROUPS[group]
    rows = list(res.values())

    def macro(f, sel=lambda r: True):
        vals = [
            np.mean([f(r) for r in rows if r["vol"] == v and sel(r)])
            for v in vols
            if any(r["vol"] == v and sel(r) for r in rows)
        ]
        return round(100 * float(np.mean(vals)), 2)

    bins = {
        "near<=3": lambda r: r["dist"] <= 3,
        "mid4-6": lambda r: 4 <= r["dist"] <= 6,
        "far>=7": lambda r: r["dist"] >= 7,
    }
    return dict(
        n=len(rows),
        exact=macro(lambda r: r["success"]),
        ever=macro(lambda r: r["ever"]),
        mean_scans=round(float(np.mean([r["scans"] for r in rows])), 2),
        left_area=sum(r["outcome"] == "left_area" for r in rows),
        jumped=sum(r["jumped"] for r in rows),
        by_distance={
            b: dict(
                n=sum(f(r) for r in rows),
                exact=macro(lambda r: r["success"], f),
                ever=macro(lambda r: r["ever"], f),
            )
            for b, f in bins.items()
        },
    )


def main():
    parser = argparse.ArgumentParser(
        description="Replay the held-out pair jumps from saved predictions"
    )
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--predictions", type=Path, default=ROOT.parent / "evidence" / "transfer"
    )
    parser.add_argument("--tables", type=Path, default=ROOT / "tables")
    args = parser.parse_args()
    summary = {}
    episodes = {}
    for arm, init in (("A", None), ("B", "scratch"), ("C", "df")):
        jumps = None
        if init:
            name = args.predictions / f"pred-{args.group}-{init}.json"
            source = (
                name.open("rt", encoding="utf-8")
                if name.is_file()
                else gzip.open(name.with_suffix(".json.gz"), "rt", encoding="utf-8")
            )
            with source:
                jumps = json.load(source)["jumps"]
        rows = rollout(args.group, jumps, args.tables)
        summary[arm] = summarize(rows, args.group)
        episodes[arm] = list(rows.values())
        print(args.group, arm, json.dumps(summary[arm]), flush=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(dict(group=args.group, summary=summary, episodes=episodes), output)


if __name__ == "__main__":
    main()
