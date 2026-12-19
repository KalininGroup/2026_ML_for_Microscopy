"""Verify aggregate arithmetic and compare processing and inspection budgets at 20%."""
import argparse
import csv
import json
import math
from pathlib import Path

DATA = Path(__file__).resolve().parent / "evidence"
PANELS = {"study": (564,24300), "emseek": (21,3133), "shifted": (128,2206)}
RULES = ("continuous", "top40", "top150")
VIEWS = ("native", "noisy", "pooled")
ARMS = ("direct", "completed")


def index(file, keys):
    with (DATA/file).open(newline="") as f:
        rows = list(csv.DictReader(f))
    result = {tuple(r[k] for k in keys):r for r in rows}
    assert len(result) == len(rows) and rows
    return result


def same(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-10), (a,b)


def timing():
    raw = index("times.csv", ("clock","cell"))
    counts = index("counts.csv", ("cell",))
    contrasts = index("contrasts.csv", ("clock","first","second"))
    parity = index("parity-summary.csv", ("reader",))
    decision = json.loads((DATA/"timing-decision.json").read_text())
    assert decision["parity"] and decision["substantial_after_optimization"]
    full = {k:raw["wall_ms",k] for k in "ABCD"}
    for k in full:
        assert int(full[k]["n"]) == int(counts[k,]["total"]) == 384
        assert int(counts[k,]["refused"]) == 0
    for arm, ref, opt in (("direct","A","C"), ("completed","B","D")):
        record = parity[arm,]
        assert all(int(record[f]) == 384 for f in ("n","pass_all","matching_inputs","order",
                   "top150","calls","reported","copyback","exact_image","exact_scores"))
        assert int(full[opt]["under100"]) == 384
        assert counts[ref,]["continuous"] == counts[opt,]["continuous"]
        assert float(full[opt]["max"]) < 100
    assert [int(counts[k,]["fallback"]) for k in "CD"] == [8,0]
    for (clock, first, second), record in contrasts.items():
        a = float(raw[clock,first]["parent_median"])
        b = float(raw[clock,second]["parent_median"])
        same(a-b,record["difference_ms"])
        same(a/b,record["ratio"])
        assert float(record["lo"]) <= a/b <= float(record["hi"])
    for ref, opt in (("A","C"),("B","D")):
        c=contrasts["wall_ms",ref,opt]
        assert float(c["ratio"])>=1.10 and float(c["lo"])>1.
        assert float(full[opt]["p95"])<float(full[ref]["p95"])
    gap = contrasts["wall_ms","D","C"]
    assert float(gap["ratio"])>=1.25 and float(gap["lo"])>1.10
    assert float(full["D"]["p95"])-float(full["C"]["p95"])>=5.
    same(gap["difference_ms"],decision["gap"]["optimized_ms"])
    same(float(gap["difference_ms"])/float(contrasts["wall_ms","B","A"]["difference_ms"]),
         decision["gap"]["retained"])
    assert int(gap["second_faster"]) == 48
    return full,counts,gap


def inspection():
    q = index("inspection.csv", ("panel","rule","arm","view"))
    assert len(q) == 54
    for panel,(parents,truth) in PANELS.items():
        for rule in RULES:
            for arm in ARMS:
                for view in VIEWS:
                    r = q[panel,rule,arm,view]
                    appearances = 2 if view == "pooled" else 1
                    assert int(r["fields"]) == parents and int(r["views"]) == appearances*parents
                    h,c,t = (int(r[k]) for k in ("hits","calls","truth"))
                    assert t == truth*appearances and 0 <= h <= min(c,t)
                    assert c-h == int(r["false_calls"]) and t-h == int(r["miss"])
                    same(h/c,r["precision"])
                    same(h/t,r["recall"])
                    same(2*h/(t+c),r["f1"])
                    if rule != "continuous":
                        assert c == int(rule[3:])*parents*appearances
                for key in ("calls","hits","false_calls","truth","views","miss"):
                    assert int(q[panel,rule,arm,"pooled"][key]) == sum(
                        int(q[panel,rule,arm,v][key]) for v in ("native","noisy"))
    # Direct minus completion, paired views combined. Parent cohorts remain separate.
    for panel, expected in {"study":(737,-6,-34), "emseek":(593,0,-37), "shifted":(22,-4,-1)}.items():
        assert tuple(int(q[panel,r,"direct","pooled"]["hits"])-int(q[panel,r,"completed","pooled"]["hits"])
                     for r in RULES) == expected
    return q


def review_cost(ms,full,counts):
    """Serial incremental cost only. Equal milliseconds for every returned candidate."""
    if not math.isfinite(ms) or ms < 0:
        raise ValueError("Supply a nonnegative finite review time in milliseconds.")
    times = [float(full[k]["mean"])*int(full[k]["n"]) for k in "CD"]
    n = [int(counts[k,]["continuous"]) for k in "CD"]
    saved = times[1]-times[0]
    extra = n[0]-n[1]
    assert n == [16744,16452] and extra == 292
    same(saved,7842.529374)
    gap = saved-ms*extra
    if not math.isfinite(gap):
        raise ValueError("Review cost exceeds numerical precision.")
    return dict(software_saved_ms=saved, extra_inspections=extra, review_ms=ms,
                serial_saved_ms=gap, crossover_ms=saved/extra)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-ms", type=float, default=0.,
                        help="assumed equal additional serial milliseconds per issued candidate")
    parser.add_argument("--panel", choices=tuple(PANELS)+("all",), default="all")
    parser.add_argument("--view", choices=VIEWS, default="pooled")
    args=parser.parse_args()
    if not __debug__:
        parser.error("Use assertions, without -O.")
    full,counts,gap=timing()
    q=inspection()
    try:
        result=review_cost(args.review_ms,full,counts)
    except ValueError as e:
        parser.error(str(e))
    print("Timing only | 48 simulated parents, 384 repeated calls per path")
    print("Direct / completed median of field medians (ms)  {:.2f} / {:.2f}".format(
        float(full["C"]["parent_median"]),float(full["D"]["parent_median"])))
    print("Saved (ms)  {:.2f}   paired 95% range [{:.2f}, {:.2f}]".format(
        *(float(gap[k]) for k in ("difference_ms","diff_low","diff_high"))))
    print("Continuous lists | extra direct inspections  {extra_inspections:d}   "
          "serial crossover  {crossover_ms:.2f} ms/inspection".format(**result))
    print("Hypothetical net time saved by direct across all repeated calls at "
          "{review_ms:g} ms/inspection  {serial_saved_ms:+.2f} ms".format(**result))
    print("Positive favors direct. Review time is assumed. Processing totals use arithmetic means.")
    print()
    print("Separate accuracy panels | {} | direct minus completion".format(args.view))
    print("panel       rule           delta hits    delta false    delta inspections")
    for panel in PANELS:
        if args.panel not in (panel,"all"):
            continue
        for rule in RULES:
            a,b=[q[panel,rule,m,args.view] for m in ARMS]
            print(f"{panel:11} {rule:12}",*(f"{int(a[k])-int(b[k]):+14d}" for k in ("hits","false_calls","calls")))
    print("All 54 aggregate rows checked. Paired views share parents. No instrument time or dose inferred.")


if __name__=="__main__":
    main()
