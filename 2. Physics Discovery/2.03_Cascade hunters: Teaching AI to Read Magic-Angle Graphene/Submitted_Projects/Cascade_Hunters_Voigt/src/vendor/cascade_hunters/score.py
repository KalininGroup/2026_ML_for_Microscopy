"""Scoring of a submission against answers.

Submission CSV columns: id, theta, eps, w0w1, and optionally theta_sigma, eps_sigma, w0w1_sigma.
Per level: exact hit (all three parameters equal to the generating grid point), near hit (|dtheta| <= 0.02 deg,
|deps| <= 1, same w0w1), mean |dtheta| and |deps|, and, if sigmas are given, the share of answers inside 2 sigma.
Overall score: weighted mean of the near-hit rate, weights easy 1, medium 2, hard 3.

    python -m cascade_hunters.score my_submission.csv                # against the dev answers
    python -m cascade_hunters.score my_submission.csv answers.csv    # organisers, test split
"""
import sys, csv
import numpy as np

WEIGHTS = {"easy": 1, "medium": 2, "hard": 3}


def _read(path):
    with open(path) as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def score(submission, answers):
    """submission, answers: dict id -> row (strings or numbers). Returns dict level -> metrics, plus 'overall'."""
    per = {}
    for pid, a in answers.items():
        s = submission.get(pid)
        lev = a["level"]
        m = per.setdefault(lev, dict(n=0, missing=0, exact=0, near=0, dtheta=[], deps=[], cover=[]))
        m["n"] += 1
        if s is None:
            m["missing"] += 1
            continue
        t, e, w = float(s["theta"]), float(s["eps"]), float(s["w0w1"])
        ta, ea, wa = float(a["theta"]), float(a["eps"]), float(a["w0w1"])
        dt, de = abs(t - ta), abs(e - ea)
        same_w = abs(w - wa) < 1e-6
        m["exact"] += int(dt < 1e-6 and de < 1e-6 and same_w)
        m["near"] += int(dt <= 0.021 and de <= 1.0001 and same_w)
        m["dtheta"].append(dt); m["deps"].append(de)
        if s.get("theta_sigma") not in (None, "") and s.get("eps_sigma") not in (None, ""):
            m["cover"].append(int(dt <= 2 * float(s["theta_sigma"]) + 1e-9 and de <= 2 * float(s["eps_sigma"]) + 1e-9))
    out = {}
    for lev, m in per.items():
        out[lev] = dict(n=m["n"], missing=m["missing"], exact=m["exact"] / m["n"], near=m["near"] / m["n"],
                        mean_dtheta=float(np.mean(m["dtheta"])) if m["dtheta"] else None,
                        mean_deps=float(np.mean(m["deps"])) if m["deps"] else None,
                        coverage_2sigma=float(np.mean(m["cover"])) if m["cover"] else None)
    w = sum(WEIGHTS.get(l, 1) for l in out)
    out["overall"] = sum(WEIGHTS.get(l, 1) * out[l]["near"] for l in out) / w if w else 0.0
    return out


def report(res):
    lines = ["level   n  exact  near  |dtheta|  |deps|  cover2s"]
    for lev in ("easy", "medium", "hard"):
        if lev in res:
            r = res[lev]
            cov = "-" if r["coverage_2sigma"] is None else f"{r['coverage_2sigma']:.2f}"
            dt = "-" if r["mean_dtheta"] is None else f"{r['mean_dtheta']:.3f}"
            de = "-" if r["mean_deps"] is None else f"{r['mean_deps']:.2f}"
            lines.append(f"{lev:7s}{r['n']:3d}  {r['exact']:.2f}   {r['near']:.2f}  {dt:>8s}  {de:>6s}  {cov:>7s}")
    lines.append(f"overall (weighted near-hit rate): {res['overall']:.3f}")
    return "\n".join(lines)


def main(argv):
    sub = _read(argv[0])
    if len(argv) > 1:
        ans = _read(argv[1])
    else:
        from .io import dev_answers
        ans = dev_answers()
    print(report(score(sub, ans)))


if __name__ == "__main__":
    main(sys.argv[1:])
