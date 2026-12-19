"""Format checks of a Task-2 CSV against the current split (no labels needed).

    python scripts/validate_submission.py results/predictions.csv --split test
Checks: exact header, one row per current id (no missing / extra / duplicate / dev ids on test), finite numbers,
no blanks, sigma columns all present or all absent and non-negative, values inside a plausible physical range.
"""
import argparse, csv, math, sys
import cascade_hunters as ch

REQ = ["id", "theta", "eps", "w0w1"]
SIG = ["theta_sigma", "eps_sigma", "w0w1_sigma"]


def validate(path, split):
    errs = []
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        header = rd.fieldnames or []
        rows = list(rd)
    if header not in (REQ, REQ + SIG):
        errs.append(f"header {header} is not {REQ} or {REQ + SIG}")
    ids = [r.get("id") for r in rows]
    want = set(ch.pseudo_ids(split))
    other = set(ch.pseudo_ids("dev" if split == "test" else "test"))
    if len(ids) != len(set(ids)):
        errs.append("duplicate ids")
    if set(ids) != want:
        errs.append(f"id set differs: missing {len(want - set(ids))}, extra {len(set(ids) - want)}")
    if set(ids) & other:
        errs.append(f"{len(set(ids) & other)} ids of the other split present")
    for r in rows:
        for k in header:
            if r.get(k) in (None, ""):
                errs.append(f"{r.get('id')}: blank {k}")
                continue
            if k == "id":
                continue
            v = float(r[k])
            if not math.isfinite(v):
                errs.append(f"{r['id']}: non-finite {k}")
            if k in SIG and v < 0:
                errs.append(f"{r['id']}: negative {k}")
        if not (0.9 <= float(r["theta"]) <= 1.2 and 1 <= float(r["eps"]) <= 20 and 0.5 <= float(r["w0w1"]) <= 1.0):
            errs.append(f"{r['id']}: value outside plausible range (theta deg, eps, w0w1)")
    return errs, len(rows), header


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    a = ap.parse_args()
    errs, n, header = validate(a.csv, a.split)
    if errs:
        print("INVALID:\n  " + "\n  ".join(errs[:20]))
        sys.exit(1)
    print(f"VALID: {n} rows, header {','.join(header)}, split {a.split}")
