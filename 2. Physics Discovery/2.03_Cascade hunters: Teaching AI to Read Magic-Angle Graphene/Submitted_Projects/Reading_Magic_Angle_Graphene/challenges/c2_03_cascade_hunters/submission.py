"""Answers with uncertainties in the kit's CSV format. python submission.py test -> submission/submission_test.csv (the answers of task 2); dev|made -> results/
Every fitted cascade gets the weight exp(1 - cost / best cost): a cascade that fits twice as badly still counts 37 %, on purpose, since on known cases
the second best was never less than 2.8 times worse. The sigmas are the spread of the weighted cascades, with a floor of a quarter of the grid step.
There are no wrong answers to calibrate on (108 known cases, all right): the sigmas are cautious, not calibrated."""
import csv, json, sys
import numpy as np
from fit import OUT
FLOOR = dict(theta=.005, eps=.5, w0w1=.025)
kind = sys.argv[1]; R = json.load(open(OUT / f"{kind}.json")); rows, close = [], []
for a, s in R:
    c = np.array([q["cost"] for q in s]); w = np.exp(1 - c / c[0]); w /= w.sum(); row = dict(id=a["id"], **{k: s[0][k] for k in FLOOR})
    for k, f in FLOOR.items(): row[k + "_sigma"] = round(float(max(f, (w @ (np.array([q[k] for q in s]) - s[0][k]) ** 2) ** .5)), 4)
    rows.append(row); close.append((c[1] / c[0], c[0], a["id"], a["level"]))
out = (OUT.parent / "submission" if kind == "test" else OUT) / f"submission_{kind}.csv"
with open(out, "w") as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
print(out, len(rows), "rows; second best / best cost, smallest five:", [(round(r, 2), round(c, 4), i, l) for r, c, i, l in sorted(close)[:5]], "| largest residuals:", sorted((round(c, 4) for _, c, *_ in close), reverse=True)[:5])
if kind == "dev":
    from cascade_hunters.score import score, report; from cascade_hunters.io import dev_answers
    print(report(score({r["id"]: r for r in rows}, dev_answers())))
