"""Calibrate the posterior on fresh synthetic maps, then write the challenge CSVs and the validation metrics.

    python scripts/make_submission.py --cal runs/synth_cal.json --val runs/synth_val.json \
        --dev runs/dev.json --test runs/test.json --out submission
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from court import posterior as P
from cascade_hunters.score import score, report

FIELDS = ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]


def load(path):
    d = json.load(open(path))
    return d["names"], np.array(d["labels"]), d["rows"]


def predict(rows, labels, T):
    out = []
    for r in rows:
        p = P.posterior(r["L"], T)
        d = P.decide(p, labels)
        s = P.summarize(p, labels, center=(d["theta"], d["eps"], d["w0w1"]))
        out.append(dict(id=r["id"], level=r["level"], profile=r.get("profile", ""), cascade=r.get("cascade", ""),
                        theta=d["theta"], eps=d["eps"], w0w1=d["w0w1"], theta_sigma=s["theta_sigma"],
                        eps_sigma=s["eps_sigma"], w0w1_sigma=s["w0w1_sigma"], p_map=d["p_map"], p_near=d["p_near"],
                        map_index=d["map_index"], hedged=d["hedged"], p=p))
    return out


def write_csv(path, preds):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for q in preds:
            w.writerow([q["id"], f"{q['theta']:.4f}", f"{q['eps']:.3f}", f"{q['w0w1']:.2f}",
                        f"{q['theta_sigma']:.5f}", f"{q['eps_sigma']:.4f}", f"{q['w0w1_sigma']:.4f}"])


def answers_of(rows, names, labels):
    ans = {}
    for r in rows:
        if r.get("cascade"):
            t, e, w = labels[names.index(r["cascade"])]
            ans[r["id"]] = dict(level=r["level"], theta=t, eps=e, w0w1=w)
    return ans


def reliability(preds, names, bins=(0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0001)):
    """Stated probability of the most probable cascade vs how often it is right."""
    out = []
    pm = np.array([q["p_map"] for q in preds])
    ok = np.array([names[q["map_index"]] == q["cascade"] for q in preds])
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (pm >= lo) & (pm < hi)
        if sel.any():
            out.append(dict(lo=lo, hi=min(hi, 1.0), n=int(sel.sum()), stated=float(pm[sel].mean()), observed=float(ok[sel].mean())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="submission")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    names, labels, cal = load(a.cal)
    truth = [names.index(r["cascade"]) for r in cal]
    C = P.calibrate([np.array(r["L"]) for r in cal], truth)
    T = C["T"]
    print(f"temperature T = {T:.3f} from {len(cal)} fresh synthetic maps (top-cascade accuracy {C['accuracy']:.3f}; "
          f"maximum likelihood {C['T_ml']:.3f}, rule of three {C['T_rule3']:.3f} for mean stated probability {C['target_mean_pmax']:.3f})")

    metrics = dict(temperature=T, n_cal=len(cal), calibration=C)
    for tag, path in (("synthetic_validation", a.val), ("dev", a.dev)):
        n2, l2, rows = load(path)
        assert n2 == names
        preds = predict(rows, labels, T)
        ans = answers_of(rows, names, labels)
        sub = {q["id"]: dict(theta=q["theta"], eps=q["eps"], w0w1=q["w0w1"], theta_sigma=q["theta_sigma"],
                             eps_sigma=q["eps_sigma"]) for q in preds}
        res = score(sub, ans)
        print(f"\n== {tag} ({len(rows)} maps) ==\n" + report(res))
        metrics[tag] = dict(score=res, reliability=reliability(preds, names),
                            n_hedged=int(sum(q["hedged"] for q in preds)),
                            map_accuracy=float(np.mean([names[q["map_index"]] == q["cascade"] for q in preds])),
                            mean_log_p_true=float(np.mean([np.log(q["p"][names.index(q["cascade"])] + 1e-300) for q in preds])))
        if tag == "dev":
            write_csv(out / "dev_predictions.csv", preds)
            metrics["dev_items"] = [dict(id=q["id"], level=q["level"], profile=q["profile"], truth=q["cascade"],
                                         pred=names[q["map_index"]], p_map=q["p_map"], theta=q["theta"], eps=q["eps"],
                                         w0w1=q["w0w1"]) for q in preds]

    n3, l3, test_rows = load(a.test)
    assert n3 == names
    tp = predict(test_rows, labels, T)
    write_csv(out / "test_predictions.csv", tp)
    metrics["test"] = dict(n=len(tp), n_hedged=int(sum(q["hedged"] for q in tp)),
                           p_map_median=float(np.median([q["p_map"] for q in tp])),
                           expected_near_hit=float(np.mean([q["p_near"] for q in tp])),
                           expected_near_by_level={lev: float(np.mean([q["p_near"] for q in tp if q["level"] == lev]))
                                                   for lev in ("easy", "medium", "hard")})
    print(f"\ntest: {len(tp)} maps written; posterior-expected near-hit rate {metrics['test']['expected_near_hit']:.3f}")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
