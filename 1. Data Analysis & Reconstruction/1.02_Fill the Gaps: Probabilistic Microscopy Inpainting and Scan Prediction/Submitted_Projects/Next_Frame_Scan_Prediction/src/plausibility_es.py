"""18 Dec: SICM samples of the stochastic network (train_es.py), on the cases and official metrics of section 7 (plausibility.py:
SICM test, 6 frames per scene, 4 masks), plus the held-out dataset. Run once after training; nothing here is tuned.
usage: plausibility_es.py model   -> results/plausibility_es.csv, results/plausibility_es_spread.csv, figures/10_sicm_samples.png"""
from model import *; from style import *; from train_es import draw, load_es; from plausibility import noise_kernel, unit_noise; from evaluate import _radial_psd; import json
MASKS = [("random_rows", .5), ("random_rows", .75), ("pixel_runs", .75), ("lakes", None)]; K = 16
if __name__ == "__main__":
    name = sys.argv[1]; M = json.load(open(ROOT/"models/final.json")); ens = [load(n) for n in M["SICM"]]; es = load_es(name); cal = json.load(open(ROOT/"results/calibration.json"))
    rng = np.random.default_rng(0); gen = torch.Generator().manual_seed(0); nk = noise_kernel(ens, "val", 0); R, U, PS = [], [], []; show = None
    for split, n in (("test", 6), ("heldout", None)):
        for seq, gg in eval_subset(split, n).groupby("seq"):
            for k in gg.key:
                g = images()[k].astype(float)
                for p, f in MASKS:
                    m = bench_mask(k, g.shape, p, f); x = np.where(m, 0, g); r, a, e = predict(ens, x, m, 0); s = apply_cal(np.sqrt(a**2+e**2), g[~m], m, cal["SICM"], "nll_scale")
                    lo, hi = x[~m].min(), x[~m].max(); S = draw(es, x, m, None, K, gen)
                    rec = {"biharmonic": run_fill(BASELINES["biharmonic"], g, m), "U-Net mean": r, "noise sample (17 Dec)": np.where(m, np.clip(r+s*unit_noise(g.shape, nk[1], rng), lo, hi), g), "stochastic mean of 16": S.mean(0)}
                    for i in range(4): rec[f"stochastic sample|{i}"] = S[i]
                    for nm, q in rec.items(): R.append(dict(split=split, seq=seq, key=k, pattern=p, nominal=f, method=nm.split("|")[0], draw=int(nm.split("|")[1]) if "|" in nm else 0, **compute_metrics(g, q, m)))
                    q5, q95 = np.quantile(S, [.05, .95], 0); sd = S.std(0); err = np.abs(g-S.mean(0))
                    U.append(dict(split=split, seq=seq, key=k, pattern=p, nominal=f, coverage_90=float(((g >= q5) & (g <= q95))[m].mean()), spread_vs_error=float(np.corrcoef(sd[m], err[m])[0, 1]), spread=float(sd[m].mean()/np.ptp(g[~m]))))
                    if split == "test" and p == "random_rows" and f == .75: PS.append([_radial_psd(g), _radial_psd(r), _radial_psd(S[0]), _radial_psd(rec["noise sample (17 Dec)"])])
                    if show is None and split == "test" and seq.startswith("S5") and p == "random_rows" and f == .5: show = (g, m, r, S)
    d = pd.DataFrame(R); d.to_csv(ROOT/"results/plausibility_es.csv", index=False); u = pd.DataFrame(U); u.to_csv(ROOT/"results/plausibility_es_spread.csv", index=False)
    C = ["PSNR", "SSIM", "gradient_Pearson", "distribution_distance", "spectrum_error"]
    print("mean over cases (stochastic sample: 4 draws per case)"); print(d.groupby(["split", "method"])[C].mean().round(4).to_string())
    print("16 samples per case: coverage of their 5-95 % range, correlation of their spread with the error, mean spread / range"); print(u.groupby("split")[["coverage_90", "spread_vs_error", "spread"]].mean().round(3).to_string())
    d["nominal"] = d.nominal.fillna(-1)
    for sp, q in d[d.draw == 0].groupby("split"):
        for c in ("spectrum_error", "distribution_distance", "PSNR"):
            P = q.pivot_table(index=["key", "pattern", "nominal"], columns="method", values=c).dropna(); z = P["stochastic sample"]-P["U-Net mean"]
            print(f"{sp} {c}: sample - mean = {z.mean():+.4f}, sample lower in {100*(z < 0).mean():.0f} % of {len(z)} cases")
    np.savez_compressed(ROOT/"results/plausibility_es_figdata.npz", g=show[0], m=show[1], r=show[2], S=show[3][:4], sd=show[3].std(0), PS=np.array(PS))
    g, m, r, S = show; lim = np.percentile(g, [.5, 99.5]); fig = plt.figure(figsize=(13, 5.6)); gs = fig.add_gridspec(2, 6, height_ratios=[1, .8])
    for i, (a, t) in enumerate([(g, "truth"), (np.where(m, np.nan, g), "measured: 50 % of lines (blue = missing)"), (r, "U-Net mean"), (S[0], "sample 1"), (S[1], "sample 2")]): im(fig.add_subplot(gs[0, i]), a, t, lim=lim)
    im(fig.add_subplot(gs[0, 5]), np.where(m, S.std(0), 0), "spread of 16 samples", cmap="magma")
    ax = fig.add_subplot(gs[1, :]); P = np.log10(np.array(PS)+1e-30); fq = np.arange(1, P.shape[2]+1)/(2*P.shape[2])
    for j, (lab, col) in enumerate([("U-Net mean", C_ := "#257de0"), ("stochastic sample", "#f47230"), ("noise sample (17 Dec)", "#666666")], start=1): ax.plot(fq, (P[:, j]-P[:, 0]).mean(0), color=col, label=lab)
    ax.axhline(0, color="#191919", lw=1); ax.set(title="Radial power spectrum relative to the truth (SICM test, 75 % of lines missing; 0 = same texture)", xlabel="spatial frequency (1/px)", ylabel="Δ log10 power"); ax.legend(); plt.tight_layout(); plt.savefig(ROOT/"figures/10_sicm_samples.png"); plt.close()
