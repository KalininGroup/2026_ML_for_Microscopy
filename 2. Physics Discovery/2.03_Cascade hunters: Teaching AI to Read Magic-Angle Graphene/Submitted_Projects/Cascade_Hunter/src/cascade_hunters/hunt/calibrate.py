"""Calibrate the probability temperature tau on cached fits of the dev split (answers known) and score them.

    python -m cascade_hunters.hunt.calibrate --cache .hunt_cache/dev --save models/calibration.json

Prints the split-half check (calibrate on one half, evaluate on the other) and the dev score with the fitted tau.
Only one scalar is fitted, and the decision barely depends on it (misfit gaps are orders of magnitude).
"""
import argparse, glob, json
from pathlib import Path
from ..io import dev_answers, theory_index
from ..score import score, report
from .decide import fit_temperature, probabilities, decide, near_matrix


def evaluate(recs, ans, tau, idx, A):
    sub = {r["id"]: decide(probabilities(r["misfit"], tau), idx, A) for r in recs}
    return score(sub, {r["id"]: ans[r["id"]] for r in recs})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=".hunt_cache/dev")
    ap.add_argument("--save", default=None)
    a = ap.parse_args(argv)
    ans = dev_answers(); idx = theory_index(); A = near_matrix(idx)
    recs = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(f"{a.cache}/*.json"))]
    recs = [r for r in recs if r["id"] in ans]
    for name, tr, ev in (("half A -> B", recs[0::2], recs[1::2]), ("half B -> A", recs[1::2], recs[0::2])):
        tau, nll = fit_temperature([(r["misfit"], ans[r["id"]]["cascade"]) for r in tr])
        print(f"{name}: tau {tau:.3f}, nll/map {nll:.3f}"); print(report(evaluate(ev, ans, tau, idx, A)))
    tau, nll = fit_temperature([(r["misfit"], ans[r["id"]]["cascade"]) for r in recs])
    print(f"all {len(recs)} dev maps: tau {tau:.4f}, nll/map {nll:.4f}")
    print(report(evaluate(recs, ans, tau, idx, A)))
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        Path(a.save).write_text(json.dumps(dict(tau=tau, nll_per_map=nll, n_maps=len(recs),
                                                source=f"dev split fits ({a.cache}), decide.fit_temperature"), indent=1))
        print("saved", a.save)


if __name__ == "__main__":
    main()
