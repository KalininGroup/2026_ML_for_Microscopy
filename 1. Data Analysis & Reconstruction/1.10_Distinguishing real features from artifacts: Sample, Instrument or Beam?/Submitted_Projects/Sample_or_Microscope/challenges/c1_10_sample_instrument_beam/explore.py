"""Contact sheet and simple numbers for the labelled series."""
import csv, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "../../ext/TEM-view-hackathon-2026/challenges/05-sample-instrument-beam/data"
lab = {r["case"]: r["origin"] for r in csv.DictReader(open(D + "/dev_labels.csv"))}
cs = sorted([c for c in csv.DictReader(open(D + "/cases.csv")) if c["case"] in lab], key=lambda c: (lab[c["case"]], c["specimen"]))
print(list(cs[0]))
for p, o in enumerate(("sample", "instrument", "beam")):
    q = [c for c in cs if lab[c["case"]] == o]
    f, a = plt.subplots(len(q), 10, figsize=(20, 2 * len(q)), squeeze=False)
    for i, c in enumerate(q):
        z = np.load(f"{D}/{c['file']}"); fr = z["frames"].astype(float); s = z["stage_nm"] * 10 / float(c["pixel_A"])
        print(o, c["case"], c["specimen"], c["kV"], "counts", round(fr[0].mean(), 1), "stage px", np.round(s, 1).tolist(), "mean rel", np.round(fr.mean((1, 2)) / fr[0].mean(), 3).tolist(), "std rel", np.round(fr.std((1, 2)) / fr.mean((1, 2)), 3).tolist())
        for k in range(5):
            lo, hi = np.percentile(fr[k], (1, 99)); a[i, k].imshow(fr[k], cmap="gray", vmin=lo, vmax=hi); a[i, k].axis("off")
            P = np.fft.fftshift(np.abs(np.fft.fft2(fr[k] - fr[k].mean())) ** .5); a[i, 5 + k].imshow(P, cmap="gray"); a[i, 5 + k].axis("off")
        a[i, 0].set_title(c["case"] + " " + c["specimen"], fontsize=9)
    plt.tight_layout(); plt.savefig(f"../../outputs/1.10/{o}.png", dpi=55)
