import csv, sys, numpy as np, pickle
from multiprocessing import Pool
from origin import *
D = "../../ext/TEM-view-hackathon-2026/challenges/05-sample-instrument-beam/data"
lab = {r["case"]: r["origin"] for r in csv.DictReader(open(D + "/dev_labels.csv"))}
def one(c):
    z = np.load(f"{D}/{c['file']}"); p = Pair(z["frames"], z["stage_nm"], float(c["pixel_A"]))
    return c, detector(z["frames"]), {(i, j): p.fit(i, j) for i in range(5) for j in range(i + 1, 5)}
if __name__ == "__main__":
    cs = sorted([c for c in csv.DictReader(open(D + "/cases.csv")) if c["case"] in lab], key=lambda c: (lab[c["case"]], c["specimen"]))
    for c, det, r in Pool(8).imap(one, cs):
        print(lab[c["case"]][:6], c["case"], c["specimen"], "hot", det[0], "col", np.round(det[1], 0).astype(int).tolist(), "sig", round(.2 / float(c["pixel_A"]), 2))
        print("    near", " ".join(f"{i}{j}:{v['near']:.2f}" for (i, j), v in r.items()), "n", r[0, 1]["n"])
        print("    far ", " ".join(f"{i}{j}:{v['far']:.2f}@{v['far_shift'][0]:.1f},{v['far_shift'][1]:.1f}" for (i, j), v in r.items() if i == 0 or j == i + 1), flush=True)
