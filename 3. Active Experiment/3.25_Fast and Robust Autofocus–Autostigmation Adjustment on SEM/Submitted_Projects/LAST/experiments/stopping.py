"""Early stopping A (L+E) vs full budget F (STOP masked until the reserve) on the date groups, table twin, cap 25."""

import argparse
import json
from pathlib import Path

import numpy as np

from last.observations import MOVES, Episode, load_table, observe

from .checkpoints import ROOT
from .checkpoints import load as load_checkpoint
from .groups import GROUPS
from .transfer.evaluate import summarize

CAP = 25


def episode(table, half, start, cap, ch, mean, std, full):
    pos = tuple(start)
    ep = Episode(table[pos], cap)
    while True:
        a, p = yield observe(ep, ch, mean, std), ep
        if (
            a != 0 or full
        ) and ep.steps == cap - 1:  # A: reserve unless policy stops; F: reserve always
            best = max(ep.seen, key=lambda q: ep.seen[q][0])
            if best != ep.u:
                d = tuple(b - c for b, c in zip(best, ep.u))
                pos = tuple(q + e for q, e in zip(pos, d))
                ep.acquired(best, table[pos])
            return ("success" if pos == (0, 0, 0) else "wrong_stop"), ep
        if a == 0:
            return ("success" if pos == (0, 0, 0) else "wrong_stop"), ep
        if ep.steps >= cap:
            return "truncated", ep
        d = MOVES[a]
        npos = tuple(q + e for q, e in zip(pos, d))
        if any(abs(npos[i]) > half[i] + 2 for i in range(3)):
            ep.steps += 1
            return "left_area", ep
        pos = npos
        ep.acquired(tuple(q + e for q, e in zip(ep.u, d)), table[pos])


def rollout(group, full, tables=ROOT / "tables"):
    pol = load_checkpoint(group)
    m = pol["model"]
    cls = list(m.classes_)
    si = cls.index(0)
    gens, cur = {}, {}
    for v in GROUPS[group]:
        table, half, z = load_table(tables / f"{v}.npz")
        for p, r in zip(z["pos"], z["recorded"]):
            if r:
                s = tuple(int(c) for c in p)
                k = (v, s)
                gens[k] = episode(
                    table, half, s, CAP, pol["ch"], pol["mean"], pol["std"], full
                )
                cur[k] = next(gens[k])
    res = {}
    while gens:
        ids = list(gens)
        P = m.predict_proba(np.stack([cur[i][0] for i in ids]))
        ps = P[:, si].copy()
        if full:
            for r, i in enumerate(ids):
                if cur[i][1].steps < CAP - 1:
                    P[r, si] = -1.0
        acts = [cls[j] for j in P.argmax(1)]
        for i, a, p in zip(ids, acts, ps):
            try:
                cur[i] = gens[i].send((int(a), float(p)))
            except StopIteration as e:
                out, ep = e.value
                v, s = i
                res[i] = dict(
                    vol=v,
                    start=s,
                    dist=sum(abs(c) for c in s),
                    outcome=out,
                    success=out == "success",
                    scans=ep.steps,
                    ever=tuple(-c for c in s) in ep.seen,
                    jumped=False,
                )
                del gens[i], cur[i]
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tables", type=Path, default=ROOT / "tables")
    args = parser.parse_args()
    historical = json.loads(
        (ROOT.parent / "evidence/development/historical-stopping.json").read_bytes()
    )
    per_group = {}
    premature = {}
    pooled = {arm: dict(starts=0, scans=0) for arm in ("A", "F")}
    for group in GROUPS:
        summaries = per_group[group] = {}
        for arm in pooled:
            rows = rollout(group, arm == "F", args.tables)
            found = summarize(rows, group)
            if found != historical["per_group"][group][arm]:
                raise ValueError(f"Development replay differs: {group} {arm}")
            found["scans_total"] = sum(row["scans"] for row in rows.values())
            pooled[arm]["starts"] += found["n"]
            pooled[arm]["scans"] += found["scans_total"]
            summaries[arm] = found
            if arm == "A" and group == "G1":
                scans = [
                    row["scans"]
                    for row in rows.values()
                    if row["outcome"] == "wrong_stop" and row["scans"] < CAP - 1
                ]
                premature = dict(
                    count=len(scans), total=len(rows), median=float(np.median(scans))
                )
            print(group, arm, found, flush=True)
    for arm in pooled:
        pooled[arm]["mean_scans"] = pooled[arm]["scans"] / pooled[arm]["starts"]
    results = dict(
        per_group=per_group,
        means=historical["means"],
        pooled=pooled,
        g1_premature_wrong_stops=premature,
        source="regenerated frozen development table replay",
    )
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(results, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
