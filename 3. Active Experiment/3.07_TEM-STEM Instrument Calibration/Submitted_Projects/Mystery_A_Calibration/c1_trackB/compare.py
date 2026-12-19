"""Track B step 5: real Si [011] pattern vs TEM-view Si [011] at the fitted profile. What the twin cannot reproduce.

Needs cache/trackB/si.npz (load_emd.py), c1_trackB/si_direct.json (si_fit.py), cache/trackB/twin_si.npz (twin_check.py).
Run from the repo root: python c1_trackB/compare.py -> c1_trackB/compare.json, c1_trackB/fig_compare.png
All intensities are integrated in a disk of radius 0.03 1/A minus the local annulus median, then normalised to the
sum over the indexed reflections, so the two detectors' gains and pixel sizes drop out.
"""
import json
import numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as nd
from common import load, si_allowed
from si_fit import run_frame

RK, RB = 0.03, (0.05, 0.07)   # 1/A: integration disk, background annulus


def measure(img, k, spots, c):
    yy, xx = np.indices(img.shape)
    out = []
    for s in spots:
        r = np.hypot(xx - s["x"], yy - s["y"]) * k
        bg = np.median(img[(r > RB[0]) & (r < RB[1])])
        m = r < RK
        w = np.clip(img[m] - bg, 0, None)
        I = float(w.sum())
        # rms width of the spot (1/A), from the second moment in the disk
        rr = r[m]
        sig = float(np.sqrt((w * rr ** 2).sum() / max(w.sum(), 1e-9) / 2))
        fam = tuple(sorted(map(abs, s["hkl"]), reverse=True))
        g = float(np.linalg.norm(s["hkl"]) / 5.431)
        out.append(dict(hkl=s["hkl"], fam=fam, g=g, I=I, sigma_k=sig, allowed=s["si_allowed"], x=s["x"], y=s["y"]))
    tot = sum(o["I"] for o in out)
    for o in out:
        o["In"] = o["I"] / tot
    return out


def radial_bg(img, k, c, spots, rmax=1.6):
    yy, xx = np.indices(img.shape)
    r = np.hypot(xx - c[0], yy - c[1]) * k
    mask = np.ones(img.shape, bool)
    for s in spots:
        mask &= np.hypot(xx - s["x"], yy - s["y"]) * k > 0.06
    bins = np.arange(0.1, rmax, 0.05)
    prof = np.array([np.median(img[mask & (r >= a) & (r < a + 0.05)]) for a in bins])
    return bins + 0.025, prof


def friedel_asym(meas, c):
    """median |log I(g)/I(-g)| over Friedel pairs (tilt off the zone axis / Laue-circle asymmetry)."""
    d = {tuple(o["hkl"]): o["I"] for o in meas}
    v = [abs(np.log(d[h] / d[tuple(-np.array(h))])) for h in d if tuple(-np.array(h)) in d and d[h] > 0 and d[tuple(-np.array(h))] > 0]
    return float(np.median(v)), len(v) // 2


if __name__ == "__main__":
    R = load("si"); kR = float(R["k_per_px_invA"]); real = R["frames"][0]
    T = np.load("cache/trackB/twin_si.npz"); twin = T["pattern"]; kT = float(T["k_nom"])
    fr, _, _ = run_frame(real, kR, gmax=1.4, zone=(0, 1, 1), verbose=False)
    ft, _, _ = run_frame(twin, kT, gmax=1.4, zone=(0, 1, 1), verbose=False)
    cR, cT = fr["par"][:2], ft["par"][:2]
    mR, mT = measure(real, kR, fr["matched"], cR), measure(twin, kT * ft["par"][2] / fr["par"][2], ft["matched"], cT)
    out = {}
    # 1) forbidden (diamond) reflections
    for name, m in (("real", mR), ("twin", mT)):
        nf = [o for o in m if not o["allowed"]]
        out[f"{name}_forbidden"] = dict(n=len(nf), of=len(m), share_of_intensity=float(sum(o["In"] for o in nf)),
                                         families=sorted({o["fam"] for o in nf}))
    # 2) intensity by family (average over the family members seen in both)
    famR = {}; famT = {}
    for o in mR: famR.setdefault(o["fam"], []).append(o["In"])
    for o in mT: famT.setdefault(o["fam"], []).append(o["In"])
    common = sorted(set(famR) & set(famT), key=lambda f: np.linalg.norm(f))
    IR = np.array([np.mean(famR[f]) for f in common]); IT = np.array([np.mean(famT[f]) for f in common])
    rho = spearmanr(IR, IT)
    out["families"] = [dict(fam=f, g=float(np.linalg.norm(f) / 5.431), real=float(a), twin=float(b), ratio_real_over_twin=float(a / b) if b > 0 else None)
                       for f, a, b in zip(common, IR, IT)]
    out["intensity_spearman"] = dict(rho=float(rho.statistic), p=float(rho.pvalue), n=len(common))
    out["fraction_in_first_order"] = dict(real=float(sum(famR.get((1, 1, 1), []))), twin=float(sum(famT.get((1, 1, 1), []))))
    # 3) spot width
    out["spot_sigma_k_median"] = dict(real=float(np.median([o["sigma_k"] for o in mR])), twin=float(np.median([o["sigma_k"] for o in mT])),
                                      real_px=float(np.median([o["sigma_k"] for o in mR]) / kR), twin_px=float(np.median([o["sigma_k"] for o in mT]) / kT))
    # 4) background between spots, relative to the 111 spot peak level
    bR = radial_bg(real, kR, cR, fr["matched"]); bT = radial_bg(twin, kT, cT, ft["matched"])
    pR = np.median([real[int(round(o["y"])), int(round(o["x"]))] for o in mR if o["fam"] == (1, 1, 1)])
    pT = np.median([twin[int(round(o["y"])), int(round(o["x"]))] for o in mT if o["fam"] == (1, 1, 1)])
    out["background_over_111_peak_at_g"] = {f"{g:.2f}": dict(real=float(a / pR), twin=float(b / pT)) for g, a, b in zip(bR[0][::4], bR[1][::4], bT[1][::4])}
    # 5) Friedel asymmetry (off-zone tilt)
    out["friedel_median_abs_log_ratio"] = dict(real=friedel_asym(mR, cR), twin=friedel_asym(mT, cT))
    # 6) real spots the indexed Si [011] lattice does not explain
    um = fr["unmatched"]
    rU = [float(np.hypot(u["x"] - cR[0], u["y"] - cR[1]) * kR) for u in um]
    out["real_unmatched"] = dict(n=len(um), of=fr["n_spots"], share_of_detected_intensity=float(sum(u["I"] for u in um) / (sum(u["I"] for u in um) + sum(o["I"] for o in fr["matched"]))),
                                 g_quartiles=np.percentile(rU, [25, 50, 75]).round(3).tolist() if rU else [])
    out["twin_unmatched"] = dict(n=len(ft["unmatched"]), of=ft["n_spots"])
    json.dump(out, open("c1_trackB/compare.json", "w"), indent=1, default=lambda o: list(o) if isinstance(o, tuple) else float(o))
    for k, v in out.items():
        if k != "families":
            print(k, v)
    print("family  g(1/A)  real  twin  real/twin")
    for f in out["families"]:
        print(f"  {f['fam']}  {f['g']:.3f}  {f['real']:.4f}  {f['twin']:.4f}  {f['ratio_real_over_twin'] if f['ratio_real_over_twin'] is None else round(f['ratio_real_over_twin'], 2)}")

    # figure
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.4))
    w = 1.3
    # rotate the twin into the real pattern's in-plane orientation (theta is a nuisance parameter of the fit)
    dth = fr["par"][5] - ft["par"][5]
    pad = np.pad(twin, 64); twin_r = nd.rotate(pad, -dth, reshape=False, order=1)
    cTr = (cT[0] + 64, cT[1] + 64)
    for a, im, k, c, t in ((ax[0], real, kR, cR, "real Si [011], Titan 300 kV"), (ax[1], twin_r, kT, cTr, f"TEM-view Si [011], fitted profile (rotated {dth:.1f} deg)")):
        a.imshow(np.log1p(np.clip(im, 0, None)), cmap="magma", extent=[(-c[0]) * k, (im.shape[1] - c[0]) * k, (im.shape[0] - c[1]) * k, (-c[1]) * k])
        a.set_xlim(-w, w); a.set_ylim(w, -w); a.set_title(t, fontsize=9); a.set_xlabel("k (1/A)")
    for o in mR:
        if not o["allowed"]:
            ax[0].plot((o["x"] - cR[0]) * kR, (o["y"] - cR[1]) * kR, "o", mfc="none", mec="c", ms=9)
    for u in um:
        ax[0].plot((u["x"] - cR[0]) * kR, (u["y"] - cR[1]) * kR, "x", c="w", ms=5)
    ax[0].text(-w * 0.95, w * 0.9, "cyan: diamond-forbidden\nwhite x: not indexed", color="w", fontsize=7)
    g = [f["g"] for f in out["families"]]
    ax[2].semilogy(g, [f["real"] for f in out["families"]], "o-", label="real"); ax[2].semilogy(g, [f["twin"] for f in out["families"]], "s-", label="twin")
    for f in out["families"]:
        ax[2].annotate("".join(map(str, f["fam"])), (f["g"], f["real"]), fontsize=6)
    ax[2].set_xlabel("|g| (1/A)"); ax[2].set_ylabel("share of indexed intensity"); ax[2].legend(fontsize=8)
    ax[2].set_title(f"intensity by family, Spearman {out['intensity_spearman']['rho']:.2f}", fontsize=9)
    ax[3].semilogy(bR[0], bR[1] / pR, label="real"); ax[3].semilogy(bT[0], np.clip(bT[1], 1e-9, None) / pT, label="twin")
    ax[3].set_xlabel("|g| (1/A)"); ax[3].set_ylabel("background between spots / 111 peak"); ax[3].legend(fontsize=8); ax[3].set_title("diffuse background", fontsize=9)
    plt.tight_layout(); plt.savefig("c1_trackB/fig_compare.png", dpi=130)
