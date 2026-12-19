"""Run TEM-view's reference CTF fitter on a set of cases; write predictions json."""
import sys, json, csv, numpy as np
from env import *
tem = tk.connect()
which = sys.argv[1]
if which == "real":
    DD = TV + "/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth/data"
    cases = [dict(case=c["case"], file=f"{DD}/{c['file']}") for c in csv.DictReader(open(f"{DD}/cases.csv")) if c["part"] == "ctf"]
else:
    cases = json.load(open(which))
out = []
for c in cases:
    img = np.load(c["file"])["image"]
    r = tem.fit_ctf_image(img, 0.892857, 200, 1.2)
    out.append(dict(case=c["case"], defocus_nm=r["defocus_nm"], astigmatism_nm=r["astigmatism_nm"], astigmatism_deg=r["astigmatism_deg"]))
json.dump(out, open(sys.argv[2], "w"), indent=0)
print("done", len(out))
