"""Why does the lattice of series 029 get 2.5 times stronger after frame 3? Test of one explanation, with no number fitted.
python settling.py      (some seconds; reads the challenge's series)
TEM-view smears each image along the drift of a cold holder that is still settling (motionBlur in its js/sim.js), and it rounds the smear to whole pixels. So while the
drift dies away smoothly, the smear goes in steps: for a drift of 1.21 to 1.5 pixels in one exposure it is exactly the average [1 2 1]/4 of neighbouring pixels along x,
nothing along y; below 1.21 pixels it is nothing at all. When it ends, the power of a lattice peak at kx (cycles per pixel) must grow by cos(pi kx)^-4."""
import csv
import numpy as np
from origin import measure
from run import D

n = 112; w = np.outer(np.hanning(n), np.hanning(n)); f = np.fft.fftfreq(n); ky, kx = np.meshgrid(f, f, indexing="ij"); K = np.hypot(kx, ky)
power = lambda a, noise: np.abs(np.fft.fft2((a / a.mean() - 1) * w)) ** 2 - noise * (w ** 2).sum() / a.mean()
smear = lambda a: (np.roll(a, 1, 1) + 2 * a + np.roll(a, -1, 1)) / 4
KEPT = 6 / 16                                                                                       # share of the counting noise left after the average
contrast = lambda a, kept=1.: np.sqrt(max((a / a.mean() - 1).var() - kept / a.mean(), 0))


def peaks(fr, top=14):
    """Places (cycles per pixel) and power in each frame of the strongest peaks that are above 8 times the noise in every frame."""
    G = [power(a, 1) for a in fr]; floor = 8 * max((w ** 2).sum() / a.mean() for a in fr) * np.sqrt((K < .02).sum())
    S = np.where(((kx > 0) | ((kx == 0) & (ky > 0))) & (K > .04) & (K < .48), np.mean(G, 0), -1.); k, P = [], []
    for _ in range(top):
        u = np.unravel_index(S.argmax(), S.shape); near = np.hypot(kx - kx[u], ky - ky[u]); p = [g[near < .02].sum() for g in G]; S[near < .03] = -1
        if min(p) > floor: k.append((kx[u], ky[u])); P.append(p)
    return np.array(k).reshape(-1, 2), np.array(P).reshape(-1, 5)


if __name__ == "__main__":
    ans = {r["case"]: r["origin"] for r in csv.DictReader(open("submission/predictions.csv"))}; rms = lambda v: np.sqrt(np.mean(v ** 2))
    print("change of the lattice peaks from frame 3 to 4, log power ratio: rms of the change, rms of what the end of the smear leaves unexplained, correlation")
    for c in csv.DictReader(open(D / "cases.csv")):
        if c["specimen"] in ("bio", "gr"): continue
        z = np.load(D / c["file"]); fr = z["frames"].astype(float); k, P = peaks(fr)
        if len(k) < 5: continue
        y = np.log(P[:, 3] / P[:, 2]); p = -4 * np.log(np.cos(np.pi * k[:, 0])); r = np.corrcoef(y, p)[0, 1]
        if rms(y) > .25 and r > .8:
            print(f"  {c['case'][5:]} {c['specimen']:4s} we answer {ans[c['case']]:10s} {len(k):2d} peaks  {rms(y):.2f} -> {rms(y - p):.2f}  correlation {r:.2f}   contrast", np.round([contrast(a) for a in fr], 2), " frames 4 and 5 smeared again:", np.round([contrast(smear(a), KEPT) for a in fr[3:]], 2))
    c = next(c for c in csv.DictReader(open(D / "cases.csv")) if c["case"] == "case-029"); z = np.load(D / c["file"]); A = measure(z["frames"], z["stage_nm"], float(c["pixel_A"]))["agree"]
    I = [(i, j) for i in range(5) for j in range(i + 1, 5)]; over = [A[q] for q in I if q[0] <= 2 < q[1]]; side = [A[q] for q in I if not q[0] <= 2 < q[1]]
    print("029, agreement of the frames after the stage log (1 = same object):", "  ".join(f"{i + 1}-{j + 1}: {A[i, j]:.2f}" for i, j in I), f"  mean across the jump {np.mean(over):.2f}, on the same side {np.mean(side):.2f}")
    for s in ("031", "085"):                                                                         # protein, both labelled "sample": power of the fine detail along x and along y
        fr = np.load(D / f"series/case-{s}.npz")["frames"].astype(float); G = [power(a, 1) for a in fr]; along = (np.abs(kx) > .12) & (np.abs(kx) < .3) & (np.abs(ky) < .08)
        print(s, "labelled sample; fine detail of each frame relative to the last, along x", np.round([g[along].sum() / G[4][along].sum() for g in G], 2), " along y", np.round([g[along.T].sum() / G[4][along.T].sum() for g in G], 2))
