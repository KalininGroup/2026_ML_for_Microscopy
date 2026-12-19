"""Task 2: predict (theta, eps, w0/w1) with uncertainties for every pseudo-experiment of a split.

    python -m cascade_hunt.predict test submission_test.csv           # the scored file
    python -m cascade_hunt.predict dev  submission_dev.csv            # then: python -m cascade_hunters.score submission_dev.csv
Options: --range-rule (also use the generator's rule that drops gate columns outside the theory filling range;
off by default, see README), --beta (posterior sharpness, per unit of correlation).
A second file <out>_details.csv lists the best cascade, its correlation, the margin to the runner-up and the fitted
instrument distortions (gate map V_cnp, dV_per_nu, c_nl; bias offset dE0; tip gating gamma).
"""
import argparse, csv, time
import numpy as np
import cascade_hunters as ch
from .matcher import Matcher, Theory

FLOOR = dict(theta=0.005, eps=0.25, w0w1=0.025)     # sigma floors: a quarter of the grid step


def posterior(scores, beta):
    names = list(scores)
    s = np.array([scores[n]["score"] for n in names])
    z = beta * (s - s.max())
    p = np.exp(z); p /= p.sum()
    return names, p


def summarize(names, p, label):
    th = np.array([label[n]["theta"] for n in names]); ep = np.array([label[n]["eps"] for n in names])
    ww = np.array([label[n]["w0w1"] for n in names])
    best = names[int(np.argmax(p))]
    b = label[best]
    sd = lambda x, x0: float(np.sqrt(np.sum(p * (x - x0) ** 2)))
    return dict(theta=b["theta"], eps=b["eps"], w0w1=b["w0w1"],
                theta_sigma=max(sd(th, b["theta"]), FLOOR["theta"]), eps_sigma=max(sd(ep, b["eps"]), FLOOR["eps"]),
                w0w1_sigma=max(sd(ww, b["w0w1"]), FLOOR["w0w1"]), cascade=best, p_best=float(p.max()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["dev", "test"])
    ap.add_argument("out")
    ap.add_argument("--range-rule", action="store_true")
    ap.add_argument("--beta", type=float, default=1000.0)
    a = ap.parse_args(argv)
    th = Theory()
    M = Matcher(th, strict_range=a.range_rule)
    rows, details = [], []
    t0 = time.time()
    for pid in ch.pseudo_ids(a.split):
        pe = ch.load_pseudo(pid, a.split)
        sc = M.match(pe["didv"], pe["bias"], pe["gate"], pe["meta"]["level"])
        names, p = posterior(sc, a.beta)
        r = summarize(names, p, th.label)
        best = r["cascade"]
        s = sorted((v["score"] for v in sc.values()), reverse=True)
        rows.append(dict(id=pid, theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], theta_sigma=round(r["theta_sigma"], 4),
                         eps_sigma=round(r["eps_sigma"], 3), w0w1_sigma=round(r["w0w1_sigma"], 3)))
        g, sh = sc[best]["gate"], sc[best]["shift"]
        details.append(dict(id=pid, level=pe["meta"]["level"], cascade=best, corr=round(s[0], 5),
                            margin=round(s[0] - s[1], 5), p_best=round(r["p_best"], 4),
                            V_cnp=round(g[0], 3), dV_per_nu=round(g[1], 4), c_nl=round(g[2], 4),
                            dE0=round(sh[0], 3), gamma_tip=round(sh[1], 3)))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    dpath = a.out.replace(".csv", "_details.csv")
    with open(dpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(details[0])); w.writeheader(); w.writerows(details)
    print(f"{len(rows)} predictions -> {a.out} (details: {dpath}) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
