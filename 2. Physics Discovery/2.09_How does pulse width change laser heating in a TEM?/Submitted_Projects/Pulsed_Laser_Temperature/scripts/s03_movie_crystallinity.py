import os
import json
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
D = "data/"
R = "results/"
FIG = "fig/"
MOVIES = [("S1", "graphene", "nn1c00571_si_002.mp4"), ("S2", "mose2", "nn1c00571_si_003.mp4")]
NM_PER_PX = {"S1": 5.0 / 168.0, "S2": 10.0 / 168.0}   # burned-in scale bars: 168 px = 5 nm (S1), 10 nm (S2)
CROP = (60, 60, 600, 560)        # x0, y0, x1, y1: avoids the power label and scale bar
BANDS = {"inplane_0.28nm": (0.25, 0.32), "layer_0.68nm": (0.60, 0.78)}

# --- frame-to-power map ---
fmap = pd.read_csv(D + "movie-frame-pulse-map.csv")

# --- radial frequency grid for the crop ---
h = CROP[3] - CROP[1]
w = CROP[2] - CROP[0]
fy = np.fft.fftfreq(h)[:, None]
fx = np.fft.fftfreq(w)[None, :]
fr_px = np.hypot(fx, fy)                      # cycles per pixel
win = np.outer(np.hanning(h), np.hanning(w))

out = {}
for mid, sub, fname in MOVIES:
    if not os.path.exists(D + fname):
        print("missing", fname, "- skipped")
        continue
    fr = fr_px / NM_PER_PX[mid]                # cycles per nm for this movie
    cap = cv2.VideoCapture(D + fname)
    rows = []
    k = 0
    keep = {}
    while True:
        ok, fr_img = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr_img, cv2.COLOR_BGR2GRAY).astype(np.float64)
        c = g[CROP[1]:CROP[3], CROP[0]:CROP[2]]
        c = (c - c.mean()) / (c.std() + 1e-9)
        pw = np.abs(np.fft.fft2(c * win)) ** 2
        rec = {"frame": k}
        for bname, (dlo, dhi) in BANDS.items():
            ring = (fr >= 1 / dhi) & (fr <= 1 / dlo)
            # peak-to-median ratio: sharp lattice spots -> large; amorphous halo -> ~ small
            vals = pw[ring]
            rec[bname] = float(np.percentile(vals, 99.8) / np.median(vals))
        rows.append(rec)
        if k in (5, 76, 77, 78, 79, 80):
            keep[k] = g
        k += 1
    cap.release()
    df = pd.DataFrame(rows)
    m = fmap[fmap["movie_id"] == mid][["frame_index_0_based", "power_label_mW"]]
    df = df.merge(m, left_on="frame", right_on="frame_index_0_based", how="left")
    df.to_csv(R + "crystallinity_%s.csv" % mid, index=False)
    # power-step medians and onset (first power where index exceeds baseline by 3 MAD)
    st = df.groupby("power_label_mW")[list(BANDS)].median().reset_index()
    base = df[df["power_label_mW"] <= 1.0][list(BANDS)]
    onset = {}
    for b in BANDS:
        thr = base[b].median() + 3 * 1.4826 * np.median(np.abs(base[b] - base[b].median()))
        above = st[st[b] > thr]["power_label_mW"]
        onset[b] = float(above.min()) if len(above) else None
    out[mid] = {"substrate": sub, "n_frames": int(len(df)), "onset_mW": onset,
                "at_9p2": {b: float(df[df["power_label_mW"] == 9.2][b].median()) for b in BANDS}}
    np.save(R + "frame78_%s.npy" % mid, keep.get(78))
    np.save(R + "frame5_%s.npy" % mid, keep.get(5))
    print(mid, sub, "frames", len(df), "onset (mW):", onset)

json.dump(out, open(R + "crystallinity_summary.json", "w"), indent=1)

# --- figure: index vs power ---
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
for j, b in enumerate(BANDS):
    for mid, sub, fname in MOVIES:
        p = R + "crystallinity_%s.csv" % mid
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        axs[j].plot(df["power_label_mW"], df[b], ".", alpha=0.35,
                    color="tab:gray" if sub == "graphene" else "tab:blue")
        st = df.groupby("power_label_mW")[b].median()
        axs[j].plot(st.index, st.values, "-", lw=2,
                    color="tab:gray" if sub == "graphene" else "tab:blue",
                    label="%s (%s)" % (mid, sub))
    axs[j].axvline(9.2, color="tab:red", ls="--", lw=1)
    axs[j].set_xlabel("laser power label (mW)")
    axs[j].set_ylabel("FFT peak/median in band")
    axs[j].set_title("crystallinity index, %s band" % b)
    axs[j].legend()
fig.tight_layout()
fig.savefig(FIG + "f03_crystallinity_vs_power.png", dpi=90)
print("saved f03")
