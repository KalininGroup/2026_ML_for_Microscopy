"""Retraining for sparse samples (2026-12-16): the night recipe plus 12,000 new sparse scans. Reference: model C (= model_v2).

    F:/Anaconda/envs/microhack/python.exe results/track_a/d7_sparse.py --detach --hours 5.3 --workers 8   (resumable)
    ... --smoke       the whole chain on small lists (needs the smoke folder of d2_mixed.py)

New lists: `sparse_train` 12,000 scans, sparse kinds only, seeds from 15 million, otherwise drawn as mix_train;
`mix_final3` 4,800 fresh scans of all kinds, seeds from 16 million, otherwise drawn as mix_final.

Fixed before any result:
  Level      per model: 5 % false alarms over official and mixed clean scans, one half each (`d2_mixed.common_level`).
  Candidates S1 as model C (600 trees); S2 sparse scans weighted x2; S3 1200 trees. All with the new scans.
  Choice     on the old choosing lists at that level: mean delay cost on `tune` and on the dense scans of mix_choose at
             most 2 % above model C's; among those the lowest mean cost on sparse scans (average of `tune_sparse` and the
             sparse scans of mix_choose), which must be below model C's. (These lists also chose C: slightly in its favour.)
  Adoption   once, on mix_final3, candidate against model C on the same scans, each at its level:
             sparse: fewer missed and fewer "missed or premature", sign test p < 0.05 each;
             dense scans, and the organisers' recorder: upper 95 % limit of the change at most +3 points for missed and for
             missed or premature; false alarms: the same limit on all, on dense, on sparse and on the organisers' clean scans;
             false alarms on track B's loop below 10 %. Anything else: model_v2 stays.
  Official val is a check only. Output: <data>/d2/sparse/ (verdict.md, verdict.json, models, scores). Nothing is written
  into the repo and no model is switched.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import d2_mixed as d  # first: sets the DLL folder and the repo path

import numpy as np

from copilot.control.false_alarms import paired_diff, sign_p, wilson
from copilot.official.sparse import SPARSE_KINDS

d.BASES.update({"sparse_train": 15_000_000, "mix_final3": 16_000_000, "smoke_sparse_train": 19_500_000, "smoke_final3": 19_600_000})
_KINDS = d.datasets.LISTS["mix_train"]["kinds"]
for _name, _n, _kinds in (("sparse_train", 12_000, SPARSE_KINDS), ("mix_final3", 4800, _KINDS),
                          ("smoke_sparse_train", 48, SPARSE_KINDS), ("smoke_final3", 48, _KINDS)):  # in every worker
    d.datasets.LISTS.setdefault(_name, {"base": d.BASES[_name], "n": _n, "kinds": _kinds, "classes": d.CLASSES})

CANDIDATES = {"S1": dict(sparse=1.0, trees=600, features="v1"), "S2": dict(sparse=2.0, trees=600, features="v1"),
              "S3": dict(sparse=1.0, trees=1200, features="v1")}
ROW_LIMIT = 4_200_000   # about 8 GB peak
EXTRA = "sparse_train"
MARGIN, SLACK = 3.0, 1.02
d.MAX_OUT_GB = 5.0      # the lists of the night (2.5 GB) lie in the same folder
_breakdown = d.breakdown


def is_sparse(labels: list[dict]) -> np.ndarray:
    return np.array([lab["sample_category"] in SPARSE_KINDS for lab in labels])


def breakdown(s: dict, tau: float) -> dict[str, dict]:
    """The night's table plus dense and sparse scans."""
    sp = is_sparse(s["labels"])
    return {**_breakdown(s, tau), "dense": d.stats(s, tau, ~sp), "sparse": d.stats(s, tau, sp)}


def training_rows(features: str, mixed: bool = True) -> dict:
    """`d2_mixed.training_rows` with the extra list and a sparse flag per row (night lists and extra list thinned alike)."""
    names, temporal = d.FEATURE_SETS[features]
    count = lambda name: sum(len(lab) for _, _, lab in d.read_chunks(name))
    parts = [(name, d.OLD_LIMIT) for name in d.train.FIT_LISTS]
    parts += [(name, (d.OLD_LIMIT or count(name)) // 2) for name in d.train.CLEAN_LISTS]
    n_old = sum(sum(len(lab) for _, _, lab in d.read_chunks(*p)) for p in parts)
    new = [d.LISTS["train"], EXTRA]
    n_new, span, step = sum(map(count, new)), d.datasets.N - d.te.FIRST_LINE, 6
    while n_old * span / 6 + n_new * span / step > ROW_LIMIT:
        step += 1
    cap = n_old * (span // 6 + 1) + n_new * (span // step + 1)
    X, y, sparse = np.empty((cap, len(names))), np.empty(cap, bool), np.empty(cap, bool)
    Xc, yc, sc, n, k = [], [], [], 0, 0
    for name, stop in parts + [(name, None) for name in new]:
        for F, vis, labels in d.read_chunks(name, stop):
            for i, (lab, sp) in enumerate(zip(labels, is_sparse(labels))):
                xd, yd, xc, c = d.train._rows(F[i:i + 1], vis[i:i + 1], [lab], k, step if name in new else 6, temporal)
                m = n + len(yd)
                X[n:m], y[n:m], sparse[n:m] = xd, yd, sp
                Xc.append(xc), yc.append(c), sc.append(np.full(len(c), sp))
                n, k = m, k + 1
    d.log(f"training rows: {n} detection ({y[:n].mean():.2f} positive, {sparse[:n].mean():.2f} sparse), from {n_old} present and "
          f"{n_new} generated scans; every 6th / {step}th line; peak {d.n1.peak_gb():.1f} GB")
    return {"X": X[:n], "y": y[:n], "sparse": sparse[:n], "Xc": np.concatenate(Xc), "yc": np.concatenate(yc),
            "sc": np.concatenate(sc), "names": names}


def fit_candidate(rows: dict, spec: dict) -> dict:
    """Detection and class trees with the candidate's sparse weight and number of trees."""
    weight = lambda flag: None if spec["sparse"] == 1 else np.where(flag, spec["sparse"], 1.0)
    few = lambda n: max(1, n // d.TREE_DIVISOR)
    return {"det": d.train.fit_trees(rows["X"], rows["y"], weight(rows["sparse"]), **{**d.train.DET_PARAMS, "max_iter": few(spec["trees"])}),
            "cls": d.train.fit_trees(rows["Xc"], rows["yc"], weight(rows["sc"]),
                                     **{**d.train.CLS_PARAMS, "max_iter": few(d.train.CLS_PARAMS["max_iter"])}),
            "smooth": d.read_model("C")["smooth"]}


def select(reports: dict[str, dict], candidates: list[str]) -> tuple[str, dict[str, list[str]]]:
    """The choice rule of the module text; model C if nothing qualifies."""
    def t(m: str, *keys: tuple[str, str]) -> float:
        tables = reports[m]["cost_tables"]
        values = [(tables[a] if a == b else tables[a][b])["mean"] for a, b in keys]
        return float(np.mean([v for v in values if v is not None]))  # None: no damaged scan, smoke lists only

    dense, sparse = (("tune", "tune"),), (("tune_sparse", "tune_sparse"), ("mixed", "sparse"))
    ok = [m for m in candidates if t(m, *dense) <= SLACK * t("C", *dense) and
          t(m, ("mixed", "dense")) <= SLACK * t("C", ("mixed", "dense")) and t(m, *sparse) < t("C", *sparse)]
    for m in ("v1", "C", *candidates):
        d.log(f"choice: {m} tune {t(m, *dense):.1f}, dense mixed {t(m, ('mixed', 'dense')):.1f}, sparse {t(m, *sparse):.1f}")
    return (min(ok, key=lambda m: t(m, *sparse)) if ok else "C"), {"both": ok, "cost": ok, "strict": ok}


def compare(a: tuple, b: tuple, labels: list[dict]) -> tuple[list[str], dict]:
    """Paired table of alarm b against alarm a, each (name, p curves, level): counts, sign test, change in points [95 %]."""
    onset, cls, rec = (np.array([lab[k] for lab in labels]) for k in ("onset_line", "degradation_class", "recorder"))
    sp, dam = is_sparse(labels), cls > 0
    hit = [np.where(p[:, -1] >= tau, np.argmax(p >= tau, axis=1), -1) for _, p, tau in (a, b)]
    cost = [np.where(h >= onset, h - onset, p.shape[1] - onset) for h, (_, p, _) in zip(hit, (a, b))]
    official = rec == "official"
    groups = {"all": np.ones(len(labels), bool), "sparse": sp, "dense": ~sp, "organisers": official, "organisers, dense": official & ~sp,
              "organisers, sparse": official & sp, "loop": rec == "loop", "loop, dense": (rec == "loop") & ~sp,
              "loop, sparse": (rec == "loop") & sp}
    out = [f"**{a[0]} at {a[2]:.5f} -> {b[0]} at {b[2]:.5f}**", "",
           "| Scans | false alarms | missed | missed or premature | mean delay cost |", "|---|---|---|---|---|"]
    numbers = {}
    for name, g in groups.items():
        row, numbers[name] = [], {}
        for what, pick, bad in (("false alarms", g & ~dam, [h >= 0 for h in hit]), ("missed", g & dam, [h < 0 for h in hit]),
                                ("failed", g & dam, [h < onset for h in hit])):
            x, y = (v[pick] for v in bad)
            more, less, n = int((y & ~x).sum()), int((x & ~y).sum()), int(pick.sum())
            diff, lo, hi = (100 * v for v in paired_diff(more, less, n))
            rate = [100 * v for v in wilson(int(y.sum()), n)]
            numbers[name][what] = dict(n=n, old=int(x.sum()), new=int(y.sum()), p=sign_p(more, less), diff=diff, lo=lo, hi=hi, rate_ci=rate)
            row.append(f"{x.sum()} -> {y.sum()} of {n} ({100 * x.mean():.1f} -> {100 * y.mean():.1f} %); {diff:+.1f} [{lo:+.1f}, {hi:+.1f}], p {sign_p(more, less):.3f}")
        c = [v[g & dam].mean() for v in cost]
        out.append(f"| {name} | " + " | ".join(row) + f" | {c[0]:.0f} -> {c[1]:.0f} |")
    return out, numbers


def adopt(q: dict) -> dict[str, bool]:
    """The adoption rule of the module text on the numbers of `compare(model C, candidate)`."""
    rule = {f"sparse: fewer {w}": q["sparse"][w]["new"] < q["sparse"][w]["old"] and q["sparse"][w]["p"] < 0.05 for w in ("missed", "failed")}
    rule |= {f"{g}: {w} not up by more than 3 points": q[g][w]["hi"] <= MARGIN for g in ("dense", "organisers") for w in ("missed", "failed")}
    rule |= {f"{g}: false alarms not up by more than 3 points": q[g]["false alarms"]["hi"] <= MARGIN for g in ("all", "dense", "sparse", "organisers")}
    loop = q["loop"]["false alarms"]
    return {**rule, "loop: false alarms below 10 %": loop["new"] < 0.1 * loop["n"]}


def write_verdict(choice: dict, final: dict) -> None:
    """verdict.md and verdict.json from the scores on the fresh list."""
    name, chosen = d.LISTS["final"], choice["chosen"]
    _, labels = d.load_set(name)
    alarm = lambda m, tau: ({"v1": "model_v1", "C": "model_v2"}.get(m, m), np.load(d.OUT / f"scores_final_{m}.npz")[f"{name}_p"], tau)
    level = {m: final["models"][m]["taus"]["pooled"] for m in final["models"]}
    out, res = [f"# Retraining for sparse samples, {time.strftime('%Y-%m-%d %H:%M')}", ""], {"chosen": chosen}
    if chosen == "C":
        out += ["**No candidate met the choice rule; model_v2 stays.**", ""]
    else:
        table, q = compare(alarm("C", level["C"]), alarm(chosen, level[chosen]), labels)
        rule = adopt(q)
        res.update(adopted=all(rule.values()), rule=rule, numbers=q)
        out += [f"**Candidate {chosen}: {'adoption rule met' if all(rule.values()) else 'adoption rule NOT met, model_v2 stays'}.** "
                f"{len(labels)} fresh scans; \"missed or premature\" is called failed in the rule.", "",
                *(f"- {'holds' if v else 'FAILS'}: {k}" for k, v in rule.items()), "", *table, ""]
    out += ["For comparison, the backup model against model_v2:", "", *compare(alarm("v1", 0.886), alarm("C", level["C"]), labels)[0], "",
            "Levels: " + json.dumps({m: r["taus"] for m, r in final["models"].items()}), "",
            "Official val, check only: " + json.dumps({m: r["val"] for m, r in final["models"].items()})]
    d.write_json(d.OUT / "verdict.json", {**res, "levels": {m: r["taus"] for m, r in final["models"].items()},
                                         "val": {m: r["val"] for m, r in final["models"].items()}})
    (d.OUT / "verdict.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    d.log("verdict: " + out[2])


def main() -> int:
    global EXTRA
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hours", type=float, default=5.3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--detach", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        d.use_smoke()
        EXTRA = "smoke_sparse_train"
        d.MODELS["C"] = d.MODELS["v1"].with_name("model_v2.npz")
    lists = {**d.LISTS, "final": "smoke_final3" if a.smoke else "mix_final3"}
    d.OUT = d.OUT / "sparse"
    d.OUT.mkdir(exist_ok=True)
    if a.detach:
        d.__file__ = __file__  # `detach` starts the script of its module
        return d.detach([f"--hours={a.hours}", f"--workers={a.workers}", *(["--smoke"] if a.smoke else [])])
    d.MODELS["C"] = d.MODELS["v1"].with_name("model_v2.npz")
    d.REFERENCE, d.CANDIDATES = "C", CANDIDATES
    d.training_rows, d.fit_candidate, d.breakdown, d.select = training_rows, fit_candidate, breakdown, select
    held = d.lock()
    if held is None:
        d.log("another run is alive; this one ends")
        return 0
    start = time.time()
    d.log(f"sparse retraining: process {os.getpid()}, {a.hours} h, {a.workers} workers, {d.job_text()}")
    timer = d.watchdog(a.hours)
    try:
        d.LISTS = {"train": EXTRA, "final": lists["final"]}
        if not d.stage_lists(a.workers, start + 3600 * max(0.02, a.hours - 1.0)):
            raise RuntimeError("the lists are not ready; start again")
        d.LISTS = lists
        candidates = d.stage_fits(start + 3600 * a.hours)
        if not candidates:
            raise RuntimeError("no candidate model")
        choice = d.stage_choice(candidates, a.workers)
        write_verdict(choice, d.stage_final(choice, a.workers))
    except Exception:
        d.log(f"sparse retraining FAILED\n{traceback.format_exc()}")
        return 1
    finally:
        timer.cancel()
    d.log(f"sparse retraining: end after {(time.time() - start) / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
