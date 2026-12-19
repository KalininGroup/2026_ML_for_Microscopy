"""Prediction path (never reads labels): physics fits -> posterior -> CSV with theta, eps, w0w1 and sigmas.

    python scripts/fit_split.py --split test --out work/fits/final_test.json
    python scripts/predict.py --fits work/fits/final_test.json --split test --out results/predictions.csv
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cascade_hunters as ch
from chid.posterior import library, log_post, near_matrix, decide, sigmas, KAPPA

COLS = ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", required=True)
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default=None, help="optional JSON with posterior summaries per id")
    a = ap.parse_args()
    fits = json.load(open(a.fits))
    ids = ch.pseudo_ids(a.split)
    assert set(ids) == set(fits), "fits do not cover the split exactly"
    names, P = library()
    cands, near, exact = near_matrix(P)
    rows, summ = [], {}
    for pid in ids:
        f = fits[pid]
        lp = log_post(f["chi2"], names, f["npix"], KAPPA)
        pred, pnear, p = decide(lp, P, cands, near, exact, "near")
        st, se, sw = sigmas(pred, p, P)
        rows.append([pid, f"{pred[0]:.2f}", f"{pred[1]:g}", f"{pred[2]:.1f}", f"{st:.4f}", f"{se:.4f}", f"{sw:.4f}"])
        top = np.argsort(-p)[:3]
        best = names[top[0]]
        prof = min(f["chi2"][best], key=f["chi2"][best].get)
        summ[pid] = dict(level=f["level"], p_near=pnear, map_cascade=best, map_profile=prof,
                         top3=[(names[k], float(p[k])) for k in top], fitted_nuisance=f["cfg"][best][prof],
                         chi2_per_pixel=min(f["chi2"][best].values()) / f["npix"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n"); w.writerow(COLS); w.writerows(rows)
    if a.summary:
        Path(a.summary).write_text(json.dumps(summ, indent=1))
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
