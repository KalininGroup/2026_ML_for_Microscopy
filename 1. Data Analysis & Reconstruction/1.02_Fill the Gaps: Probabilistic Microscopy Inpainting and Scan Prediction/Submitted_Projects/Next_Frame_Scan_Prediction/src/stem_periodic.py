"""STEM periodic constraint without retraining (18 Dec): in the holes, add beta x the lattice part of the U-Net fill.
Lattice part = the fill (measured pixels + network in the holes) kept only at its lattice peaks: 6 in each of the first two
graphene rings (period 11-16 px and /sqrt 3), +-2 bins with their mirror, found on the image itself (as lattice_part).
usage: stem_periodic.py stem_val|stem_test betas(comma) outname. On stem_val, applies the rule of 17 Dec (PROGRESS.md)."""
from model import *; from bench import bench_frames; from plausibility import fft_mag, lattice_peaks
AMP = [("random_rows", .5), ("random_rows", .75), ("pixel_runs", .75), ("lakes", None)]
if __name__ == "__main__":
    split, betas, out = sys.argv[1], [float(b) for b in sys.argv[2].split(",")], sys.argv[3]; net = load("stem_v3"); R = []
    fr = bench_frames(); fr = fr[fr.split == split]; PK = {s: lattice_peaks(np.mean([fft_mag(images()[k].astype(float)) for k in frames()[frames().seq == s].key], 0))[0] for s in fr.seq.unique()}
    for r in fr.itertuples():
        g0 = images()[r.key].astype(float)
        for p, f in BENCH:
            for ver in (["as is", "simulated clusters"] if split == "stem_val" else ["as is"]):
                g = g0 if ver == "as is" else contaminate(g0, np.random.default_rng(zlib.crc32((r.key+p+str(f)).encode())))
                m = bench_mask(r.key, g.shape, p, f); x = np.where(m, 0, g); q = predict([net], x, m, 1)[0]; L = lattice_of(q)
                for be in betas:
                    z = np.where(m, q+be*L, g); row = dict(split=split, seq=r.seq, key=r.key, version=ver, pattern=p, nominal=f, beta=be, **compute_metrics(g, z, m))
                    if ver == "as is" and (p, f) in AMP:
                        mu = g[~m].mean(); Gm, Q = fft_mag(np.where(m, g-mu, 0)), fft_mag(np.where(m, z-mu, 0)); pk = lambda A, i: A[i[0]-1:i[0]+2, i[1]-1:i[1]+2].max()
                        row["peak_amp_ratio"] = float(np.mean([pk(Q, i)/pk(Gm, i) for i in PK[r.seq]]))
                    R.append(row)
    d = pd.DataFrame(R); d.to_csv(ROOT/f"results/{out}.csv", index=False); C = ["PSNR", "SSIM", "Pearson", "spectrum_error", "peak_amp_ratio"]
    T = d.groupby(["version", "beta"])[C].mean(); print(T.round(4).to_string())
    if split == "stem_val":
        A = lambda b: abs(T.loc[("as is", b), "peak_amp_ratio"]-1); ok = []
        for b in betas:
            if b == 0: continue
            dP = [T.loc[(v, b), "PSNR"]-T.loc[(v, 0.), "PSNR"] for v in ("as is", "simulated clusters")]; dS = [T.loc[(v, b), "SSIM"]-T.loc[(v, 0.), "SSIM"] for v in ("as is", "simulated clusters")]
            e = min(dP) >= -.05 and min(dS) >= -.001; gain = A(0.)-A(b) >= .05; ok += [b] if e and gain else []
            print(f"beta {b}: dPSNR {np.round(dP, 3)} dSSIM {np.round(dS, 4)} amplitude gap {A(0.):.3f} -> {A(b):.3f} | eligible {e} | improves {gain}")
        print("CHOICE beta:", min(ok, key=A) if ok else 0., "| lattice-preserving option:", min([b for b in betas if b > 0], key=A))
