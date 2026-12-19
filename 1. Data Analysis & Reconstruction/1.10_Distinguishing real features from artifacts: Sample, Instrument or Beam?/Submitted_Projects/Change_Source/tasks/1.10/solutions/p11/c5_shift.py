import csv, numpy as np
from skimage.registration import phase_cross_correlation as pcc
cases = {r["case"]: r for r in csv.DictReader(open("data/cases.csv"))}
lab = {r["case"]: r["origin"] for r in csv.DictReader(open("data/dev_labels.csv"))}
for k in ["case-070", "case-077", "case-031", "case-009", "case-014", "case-003", "case-025","case-017"]:
    c = cases[k]; d = np.load("data/" + c["file"]); f = d["frames"].astype(float); px = d["stage_nm"] * 10 / float(c["pixel_A"])
    out = []
    for i in range(1, 5):
        s, e, _ = pcc(f[0], f[i], upsample_factor=20)
        out.append((np.round(s, 2).tolist(), np.round(px[i] - px[0], 2).tolist(), round(e, 2)))
    print(k, lab[k], c["specimen"], out)
