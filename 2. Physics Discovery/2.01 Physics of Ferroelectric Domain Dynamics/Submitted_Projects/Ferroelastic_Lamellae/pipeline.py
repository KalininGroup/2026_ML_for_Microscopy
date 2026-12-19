"""Ferroelastic lamellae and anisotropic domain-wall motion in PZT (ML for Microscopy Hackathon 3, challenge 2.1)

    pip install numpy pandas scipy scikit-image scikit-learn matplotlib pillow igor2
    python pipeline.py                          # downloads the public GIFs, runs everything, writes results/
    python pipeline.py --hh "HH Series.zip" --cc "CC Series.zip" --dd "DD Series.zip"    # raw .ibw data, Zenodo 10.5281/zenodo.23320089

Steps: 1 CC artifact check | 2 wall direction and kinetics | 3 waiting times and pinning | 4 forecasts (raw data averaged to 40 nm) | 5 direction test on CC and DD | 6 follow-up checks (starting shape, significance, intervals)
"""
print("Loading libraries (the first run can take a minute, please wait)...", flush=True)
import argparse, json, os, re, tempfile, urllib.request, warnings, zipfile
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, shift, binary_dilation, label, distance_transform_edt as edt
from skimage.registration import phase_cross_correlation as pcc
from skimage.draw import polygon2mask
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning
from scipy.stats import chi2, binom

BASE = ("https://raw.githubusercontent.com/KalininGroup/2026_ML_for_Microscopy/main/2.%20Physics%20Discovery/"
        "2.1%20Physics%20of%20Ferroelectric%20Domain%20Dynamics/output/")
CSV = "data/pfm_series_metadata.csv"

def fetch(name):
    """Use data/<name>, or a copy next to this script, or download it."""
    p = "data/"+name
    if os.path.exists(p): return p
    if os.path.exists(name): return name
    os.makedirs("data", exist_ok=True); print("downloading", name, flush=True); urllib.request.urlretrieve(BASE+name, p+".part"); os.replace(p+".part", p); return p

# ---------------------------------------------------------------- shared tools
# figures follow the organisers' notebook: matplotlib defaults, tab colours, light grid, twilight phase maps
COL = {"A": "tab:blue", "B": "tab:orange"}; LINE = dict(ms=3.5, lw=1.2)

def style():
    plt.rcdefaults(); plt.rcParams["font.family"] = "DejaVu Sans"

def phase_map(ax, d, i):
    size = d["px_um"]*d["p"].shape[2]
    im = ax.imshow(d["p"][i], origin="lower", cmap="twilight_shifted", vmin=-90, vmax=270, extent=[0, size, 0, size], interpolation="nearest")
    ax.set_title(f"#{i}  {d['V'][i]:+.1f} V\nt = {d['t'][i]/60:.0f} min", fontsize=10); ax.set_xticks([]); ax.set_yticks([]); return im

def phase_bar(f, im, ax):
    b = f.colorbar(im, ax=ax, fraction=.046, pad=.03); b.set_label("phase (deg)", fontsize=9); b.set_ticks([-90, 0, 90, 180, 270])

def letters(axes):
    for q, c in zip(np.ravel(axes), "abcdefgh"): q.text(-.02, 1.03, f"({c})", transform=q.transAxes, fontsize=13, weight="bold", ha="right", va="bottom")

def bias_axis(ax, d):
    b = ax.twinx(); b.plot(d["t"]/60, d["V"], color="tab:red", lw=1.0, alpha=.6); b.set_ylabel("tip bias (V)", color="tab:red")

def _meta(tag, csv):
    m = pd.read_csv(csv); m = m[m.series == tag].sort_values("frame")
    return m.TipVoltage.to_numpy(float), m.t_meas_s.to_numpy(float), float(m.ScanSize.iloc[0])*1e6

def load_gif(tag, gif, csv, hlim=None, alim=None):
    """8-bit, colour-quantised and resampled to 248 px: preview quality only. h/a are 0..1 unless limits are given."""
    from PIL import Image
    from matplotlib import colormaps
    from scipy.spatial import cKDTree
    g = Image.open(gif); V, t, size = _meta(tag, csv)
    trees = {c: cKDTree(colormaps[c](np.linspace(0, 1, 512))[:, :3]*255) for c in ("afmhot", "viridis", "twilight_shifted")}
    out = {c: [] for c in trees}
    for f in range(g.n_frames):
        g.seek(f); im = np.asarray(g.convert("RGB")).astype(float)
        for c, x0 in (("afmhot", 61), ("viridis", 415), ("twilight_shifted", 770)):
            q = im[77:325, x0:x0+248].reshape(-1, 3)
            out[c].append((trees[c].query(q)[1]/511).reshape(248, 248)[::-1])   # row 0 = y 0
    h, a, p = (np.array(out[c], np.float32) for c in ("afmhot", "viridis", "twilight_shifted"))
    return dict(h=h, a=a, p=p*360-90, V=V, t=t, px_um=size/248, source="gif")

def load_ibw(tag, zippath, csv, scan="Retrace"):
    """Raw Asylum .ibw frames inside the Zenodo zip. scan = "Retrace" (as the organisers use) or "Trace" (HH only)."""
    from igor2 import binarywave
    V, t, size = _meta(tag, csv); ch = {"h": [], "a": [], "p": []}
    with zipfile.ZipFile(zippath) as z, tempfile.TemporaryDirectory() as d:
        names = sorted((n for n in z.namelist() if n.endswith(".ibw") and "__MACOSX" not in n), key=lambda n: int(re.search(r"(\d+)\.ibw$", n)[1]))
        for n in names:
            f = os.path.join(d, "x.ibw"); open(f, "wb").write(z.read(n))
            w = binarywave.load(f)["wave"]; data = w["wData"]
            lab = [x.decode(errors="ignore") for x in np.ravel(w["labels"][2]) if x]      # igor2 pads labels, e.g. "PhaseRetracerace"
            for k, want in (("h", "HeightRetrace"), ("a", "Amplitude"+scan), ("p", "Phase"+scan)):
                ch[k].append(data[:, :, next(i for i, l in enumerate(lab) if l.startswith(want))].T.astype(np.float32))
    h, a, p = (np.array(ch[k]) for k in "hap"); assert len(h) == len(V), "frame count differs from metadata"
    y, x = np.mgrid[:h.shape[1], :h.shape[2]]; X = np.c_[np.ones(x.size), x.ravel(), y.ravel()]       # remove the mean plane
    h = np.array([q-(X @ np.linalg.lstsq(X, q.ravel(), rcond=None)[0]).reshape(q.shape) for q in h], np.float32)
    return dict(h=h*1e9, a=a*1e12, p=p, V=V, t=t, px_um=size/h.shape[2], source="ibw "+scan.lower())

def bin2(d):
    """2 x 2 average of the complex response, for the forecasts (40 nm pixels)."""
    m = lambda x: x.reshape(len(x), x.shape[1]//2, 2, -1, 2).mean((2, 4)); z = m(d["a"]*np.exp(1j*np.deg2rad(d["p"])))
    return dict(d, h=m(d["h"]), a=np.abs(z), p=(np.rad2deg(np.angle(z))+90) % 360-90, px_um=2*d["px_um"])

def orient_like(d, ref):
    """Raw files may be flipped/transposed relative to the GIF used for tracing grains: pick the best of 8 orientations."""
    from skimage.transform import resize
    from scipy.ndimage import gaussian_filter
    hp = lambda x: (lambda q: gaussian_filter(q, 1)-gaussian_filter(q, 8))(resize(np.asarray(x, float), (248, 248), anti_aliasing=True))
    r = hp(ref).ravel(); ops = [(k, t) for k in range(4) for t in (False, True)]
    app = lambda x, k, t: np.rot90(x.T if t else x, k)
    sc = [np.corrcoef(hp(app(d["h"][0], *o)).ravel(), r)[0, 1] for o in ops]; o = ops[int(np.argmax(sc))]
    print("orientation", o, "correlation with reference %.2f" % max(sc))
    if max(sc) < .5: raise ValueError("raw topography does not match the reference; check channels/orientation")
    for c in "hap": d[c] = np.array([app(x, *o) for x in d[c]])
    return d



# grain outlines traced on topography, (x, y) in 1/248 of the 10 um field, y from the bottom
POLY = {"A": [(0,172),(63,131),(76,127),(100,141),(120,157),(138,171),(132,210),(125,248),(0,248)],
        "B": [(77,124),(100,140),(120,157),(138,171),(160,167),(190,157),(210,138),(243,103),(219,12),(170,10),(90,15),(70,38),(76,73),(76,100)]}

def grains(n):
    return {k: polygon2mask((n, n), np.array([(y, x) for x, y in v])*n/248) for k, v in POLY.items()}

def signed(d, um_smooth=0.04):
    u = .0403/d["px_um"]; hp = lambda x: gaussian_filter(x, u)-gaussian_filter(x, 8*u)
    z = d["a"]*np.exp(1j*np.deg2rad(d["p"]))
    ang = .5*np.angle((z**2).sum()); S = (z*np.exp(-1j*ang)).real
    if np.median(S) < 0: S = -S
    ref = hp(d["h"][0]); dr = [pcc(ref, hp(x), upsample_factor=20, normalization=None)[0] for x in d["h"]]
    s = um_smooth/d["px_um"]
    S = np.array([gaussian_filter(shift(x, r, order=1, mode="nearest"), s) for x, r in zip(S, dr)])
    H = np.mean([shift(x, r, order=1, mode="nearest") for x, r in zip(d["h"], dr)], 0)
    return S, H, np.array(dr)

def switch_frame(S):
    """T = first frame in the majority (+) state; 0 = always +, n = never switched. One irreversible step, maximum contrast."""
    c = np.concatenate([np.zeros((1,)+S.shape[1:]), np.cumsum(-S, 0)]); return c.argmax(0)

def lamella_axis(H, mask, px):
    u = .0403/px; g = gaussian_filter(H, .8*u)-gaussian_filter(H, 5*u); gy, gx = np.gradient(g)
    m = edt(mask) > 8*u; return .5*np.arctan2(2*(gx*gy)[m].sum(), (gx**2-gy**2)[m].sum())+np.pi/2, np.hypot((gx**2-gy**2)[m].sum(), 2*(gx*gy)[m].sum())/(gx**2+gy**2)[m].sum()


def wall_pixels(T, g, px):
    """One row per (pass, unswitched pixel touching the wall): frame, y, x, wall-normal angle, distance, GB distance, switched next pass?"""
    R = []; gb = edt(g)*px; n = T.shape[0]; e = max(3, round(.12/px)); N = int(T.max())
    for k in range(N-1):
        mi = T > k; dd = edt(mi); gy, gx = np.gradient(gaussian_filter(dd-edt(~mi), .08/px))
        m = g & mi & (dd <= 1.5) & (gb > .12); m[:e] = m[-e:] = False; m[:, :e] = m[:, -e:] = False
        y, x = np.where(m); R.append(np.c_[np.full(len(y), k+1), y, x, np.arctan2(gy[m], gx[m]), dd[m], gb[m], T[m] == k+1])
    return np.concatenate(R)

def wall_table(T, G, px, axes, V, f0, f1, reach=0.16):
    """Pixels still unswitched at frame n and within `reach` um of a wall; event = switches in frame n+1."""
    rows = []; n = T.shape[0]
    for gname, g in G.items():
        dgb = edt(g)*px; ax = axes[gname]
        for k in range(f0, f1):
            minor = (T > k)
            d = edt(minor)*px                          # distance to the switched phase
            phi = gaussian_filter(edt(minor)-edt(~minor), 2.0); gy, gx = np.gradient(phi)
            curv = np.gradient(gx/np.hypot(gx,gy).clip(1e-6), axis=1)+np.gradient(gy/np.hypot(gx,gy).clip(1e-6), axis=0)
            m = g & minor & (d <= reach) & (dgb > 1.5*px)
            m[:3]=m[-3:]=False; m[:, :3]=m[:, -3:]=False
            y, x = np.where(m); nrm = np.hypot(gx, gy)[m].clip(1e-6)
            along = np.abs((gx[m]*np.cos(ax)+gy[m]*np.sin(ax))/nrm)
            rows.append(pd.DataFrame(dict(grain=gname, frame=k+1, y=y, x=x, d=d[m], along=along, dgb=dgb[m], curv=(curv[m]/px).clip(-10, 10),
                                          V=V[k+1], Vmax=V[:k+1].max(), npass=k+1, ev=(T[m] == k+1).astype(int))))
    return pd.concat(rows, ignore_index=True)

# ---------------------------------------------------------------- step 1
def cc_check(d):
    """Is the 'switched fraction' of series CC real switching?"""
    V = d["V"]
    z = d["a"]*np.exp(1j*np.deg2rad(d["p"])); S = (z*np.exp(-.5j*np.angle((z**2).sum()))).real
    fr = (S < 0).mean((1, 2)); mag = np.abs(gaussian_filter(S, (0, 1, 1))).mean((1, 2)); t = d["t"]/60
    style(); f, x = plt.subplots(2, 3, figsize=(15, 8.6)); zero = np.where(V == 0)[0]
    for q, i in zip(x[0], zero): im = phase_map(q, d, i); phase_bar(f, im, q)
    x[0, 0].set_ylabel("CC\n(4 µm)", fontsize=10)
    q = x[1, 0]; q.plot(t, fr, "o-", color="tab:blue", **LINE); q.set(title="CC: phase-based fraction vs time", xlabel="elapsed time (min)", ylabel="fraction with negative response"); bias_axis(q, d)
    q = x[1, 1]; q.plot(V, fr, "o-", ms=3.5, lw=1.0, color="tab:purple"); q.plot(V[0], fr[0], "o", ms=9, color="tab:green", label="start (0 V)"); q.plot(V[-1], fr[-1], "s", ms=8, color="tab:red", label="end (0 V)")
    q.set(title="CC: hysteresis", xlabel="tip DC bias (V)", ylabel="fraction with negative response"); q.legend(fontsize=8)
    q = x[1, 2]; q.plot(t, mag, "o-", color="tab:green", **LINE); q.plot(t[zero], mag[zero], "o", ms=9, mfc="none", color="k", label="0 V frames"); q.set(title="CC: response magnitude vs time", xlabel="elapsed time (min)", ylabel="mean |A cos(phase)| "+("(pm)" if str(d["source"]).startswith("ibw") else "(normalised)"), ylim=(0, None)); q.legend(fontsize=8, loc="upper right"); bias_axis(q, d)
    for q in x[1]: q.grid(alpha=.3)
    f.suptitle("CC: three frames at the same 0 V bias (top) and the phase-based switched fraction (bottom)"); f.tight_layout(); letters(x); f.savefig("results/cc_check.png", dpi=130); plt.close(f)
    print("fraction at most negative bias %.2f, back at 0 V %.2f; response magnitude first/last frame %.2f / %.2f" % (fr[V.argmin()], fr[-1], mag[0], mag[-1]))

# ---------------------------------------------------------------- step 2
def kinetics(d, boot=300):
    """Switching-time map, wall direction, displacement, role of earlier maximum bias."""
    V, px, N = d["V"], d["px_um"], len(d["V"]); rng = np.random.default_rng(1); pass
    S, H, drift = signed(d); T = switch_frame(S); G = grains(T.shape[0]); res = dict(source=d["source"], px_nm=px*1e3, drift_nm=float(np.abs(drift).max()*px*1e3))

    # control: response of never-switched pixels must not scale with DC bias (electrostatic offset)
    neg = (T == N) & (G["A"] | G["B"]) & (S[:3].mean(0) < -.02*abs(S).max()); r = S[:, neg].mean(1)
    res["control_offset_slope_per_V_relative"] = float(np.polyfit(V, r/abs(r.mean()), 1)[0])

    def fastest(R):
        X = np.c_[np.ones(len(R)), np.cos(2*R[:, 3]), np.sin(2*R[:, 3]), R[:, 4], np.exp(-R[:, 5]/.5), np.log(R[:, 0])]
        b = LogisticRegression(C=1e3, max_iter=400, fit_intercept=False).fit(X, R[:, 6]).coef_[0]
        return np.rad2deg(.5*np.arctan2(b[2], b[1])) % 180, np.exp(2*np.hypot(b[1], b[2]))
    rev = np.array([k > 0 and V[k] <= V[:k].max() for k in range(N)]); hz = {}
    for n, g in G.items():
        q = {}; R = wall_pixels(T, g, px); ax, coh = lamella_axis(H, g, px); q["lamella_axis_deg"], q["lamella_coherence"] = float(np.rad2deg(ax) % 180), float(coh)
        q["fastest_axis_deg"], q["odds_ratio_along_vs_across"] = map(float, fastest(R))
        b = (R[:, 1]*px//.8)*100+R[:, 2]*px//.8; ub = np.unique(b); ix = {u: np.where(b == u)[0] for u in ub}
        B = np.array([fastest(R[np.concatenate([ix[u] for u in rng.choice(ub, len(ub))])]) for _ in range(boot)])
        dv = (B[:, 0]-q["fastest_axis_deg"]+90) % 180-90; q["axis_ci95"] = (q["fastest_axis_deg"]+np.percentile(dv, [2.5, 97.5])).tolist(); q["or_ci95"] = np.percentile(B[:, 1], [2.5, 97.5]).tolist()
        da = np.array([((T == k) & g).sum() for k in range(N)])*px**2; q["switched_um2"] = float(da[1:].sum()); q["share_at_V_not_above_previous_max"] = float(da[rev].sum()/da[1:].sum())
        q["area_um2"] = (((T[None] > np.arange(N)[:, None, None]) & g).sum((1, 2))*px**2).tolist()
        disp = []; nuc = tot = 0
        for k in range(1, N):
            new, old = g & (T == k), T < k; L = (g & (T >= k) & binary_dilation(old)).sum()*px; disp.append(float(new.sum()*px**2/L*1e3) if L else 0.)
            lab, m = label(new); touch = np.unique(lab[binary_dilation(old, iterations=max(1, round(.08/px))) & new]); s = np.bincount(lab.ravel(), minlength=m+1); tot += s[1:].sum(); nuc += s[[i for i in range(1, m+1) if i not in touch]].sum()
        q["displacement_nm_per_pass"], q["isolated_nucleation_share"] = disp, float(nuc/tot); res[n] = q
        dl = np.abs((np.rad2deg(R[:, 3])-q["lamella_axis_deg"]+90) % 180-90); hz[n] = [R[(dl >= l) & (dl < l+15), 6].mean() for l in range(0, 90, 15)]
    json.dump(res, open("results/results.json", "w"), indent=1)

    style(); f, x = plt.subplots(2, 4, figsize=(19, 9)); size = px*T.shape[1]; e = [0, size, 0, size]; t = d["t"]/60
    for q, i in zip(x[0], (0, 12, 24, N-1)): im = phase_map(q, d, i); phase_bar(f, im, q)
    x[0, 0].set_ylabel("HH\n(10 µm)", fontsize=10)
    q = x[1, 0]; q.imshow(H, origin="lower", cmap="gray", extent=e); im = q.imshow(np.where((T > 0) & (T < N), t[np.clip(T, 0, N-1)], np.nan), origin="lower", cmap="viridis", extent=e, interpolation="nearest")
    b = f.colorbar(im, ax=q, fraction=.046, pad=.03); b.set_label("switching time (min)", fontsize=9)
    for n, g in G.items():
        q.contour(g, [.5], colors=COL[n], extent=e, linewidths=1.5); cy, cx = np.array(np.nonzero(g)).mean(1)*px
        q.text(cx, cy, n, color="w", fontsize=12, weight="bold", ha="center", va="center", bbox=dict(boxstyle="round,pad=.25", fc=COL[n], ec="none"))
    q.set(title="Switching time and grains", xlabel="x (µm)", ylabel="y (µm)")
    q = x[1, 1]
    for n in G: q.plot(np.arange(7.5, 90, 15), hz[n], "o-", color=COL[n], label=f"grain {n}", ms=5, lw=1.2)
    q.set(title="Walls advance along lamellae", xlabel="wall normal vs lamella axis (deg)", ylabel="switching probability per scan", ylim=(0, None)); q.legend(fontsize=8)
    q = x[1, 2]
    for n in G:
        y = np.array(res[n]["area_um2"]); q.plot(t, y, "o-", color=COL[n], label=f"grain {n}", **LINE); q.plot(t[rev], y[rev], "o", color=COL[n], mfc="white", ms=5)
    q.plot([], [], "o", color=".4", mfc="white", ms=5, label="bias not above earlier max"); q.set(title="Unswitched area vs time", xlabel="elapsed time (min)", ylabel="area (µm$^2$)", ylim=(0, 25)); q.legend(fontsize=8, loc="upper left"); bias_axis(q, d)
    q = x[1, 3]
    for n in G: q.plot(t[1:], res[n]["displacement_nm_per_pass"], "o-", color=COL[n], label=f"grain {n}", **LINE)
    q.axhline(px*1e3, color="k", ls="--", lw=.8, alpha=.5, label="pixel size"); q.set(title="Mean wall displacement", xlabel="elapsed time (min)", ylabel="nm per scan", ylim=(0, None)); q.legend(fontsize=8)
    for q in x[1, 1:]: q.grid(alpha=.3)
    f.tight_layout(); letters(x); f.savefig("results/main_figure.png", dpi=250); plt.close(f)
    for n in G: print(n, {k: v for k, v in res[n].items() if not (isinstance(v, list) and len(v) > 2)})
    print({k: v for k, v in res.items() if k not in G})

def robustness(d, rep=None):
    """Does the preferred direction survive other smoothing lengths and either half of the run?"""
    px, out = d["px_um"], {}
    def fit(R):
        X = np.c_[np.ones(len(R)), np.cos(2*R[:, 3]), np.sin(2*R[:, 3]), R[:, 4], np.exp(-R[:, 5]/.5), np.log(R[:, 0])]
        b = LogisticRegression(C=1e3, max_iter=400, fit_intercept=False).fit(X, R[:, 6]).coef_[0]
        return dict(axis_deg=float(np.rad2deg(.5*np.arctan2(b[2], b[1])) % 180), odds_ratio=float(np.exp(2*np.hypot(b[1], b[2]))))
    for sm in (.02, .03, .04, .06, .08):
        S, _, _ = signed(d, sm); T = switch_frame(S)
        for n, g in grains(T.shape[0]).items():
            R = wall_pixels(T, g, px); q = out.setdefault(n, {}); q[f"smoothing_{round(sm*1e3)}nm"] = fit(R)
            if sm == .04: q["passes_1_19"], q["passes_20_38"] = fit(R[R[:, 0] <= 19]), fit(R[R[:, 0] > 19])
    if rep is not None:                                     # opposite scan direction = second reading of the same passes
        S2, _, _ = signed(rep); T2 = switch_frame(S2); S, _, _ = signed(d); T = switch_frame(S); N = len(d["V"]); Gs = grains(T.shape[0])
        for n, g in Gs.items(): out[n]["trace_scan"] = fit(wall_pixels(T2, g, px))
        m = (Gs["A"] | Gs["B"]) & (T > 0) & (T < N) & (T2 > 0) & (T2 < N); print("trace vs retrace: switching pass agrees within 1 for %.0f%% of pixels, r = %.2f" % (100*(np.abs(T[m]-T2[m]) <= 1).mean(), np.corrcoef(T[m], T2[m])[0, 1]))
    json.dump(out, open("results/robustness.json", "w"), indent=1)
    for n, q in out.items(): print("robustness", n, " | ".join(f"{k}: {v['axis_deg']:.0f} deg, OR {v['odds_ratio']:.1f}" for k, v in q.items()))

# ---------------------------------------------------------------- step 3
def pinning(d, boot=200):
    """Where walls stop, for how long, and how far the grain-boundary slowdown reaches."""
    px, N = d["px_um"], len(d["V"]); S, H, _ = signed(d); T = switch_frame(S); G = grains(T.shape[0]); rng = np.random.default_rng(2); out = {}; u = .0403/px
    minute = np.median(np.diff(d["t"]))/60
    # dwell: passes between first wall contact and switching; censored if never switched
    first = np.full(T.shape, -1)
    for k in range(N):
        m = (T > k) & binary_dilation(T <= k, iterations=max(1, round(u))) & (first < 0); first[m] = k
    C = first >= 0; dwell = np.where(C, np.minimum(T, N-1)-first, 0); event = C & (T < N)
    def km(t, e):
        s, o = 1., [(0, 1.)]
        for q in np.unique(t[e]): s *= 1-(e & (t == q)).sum()/(t >= q).sum(); o.append((int(q), s))
        return np.array(o)
    med = lambda c: float(c[c[:, 1] <= .5][0, 0]) if (c[:, 1] <= .5).any() else None
    edge = {}
    style(); plt.rcParams.update({"font.size": 14, "axes.titlesize": 15}); f, x = plt.subplots(1, 4, figsize=(25, 5.8)); x = x.ravel(); col = COL; size = px*T.shape[1]; e = [0, size, 0, size]
    P = 10
    x[0].imshow(H, origin="lower", cmap="gray", extent=e); im = x[0].imshow(np.where(C & (G["A"] | G["B"]) & (dwell >= 3), dwell, np.nan), origin="lower", cmap="magma_r", extent=e, interpolation="nearest"); f.colorbar(im, ax=x[0], label="waiting time (scans, ≥ 3)", fraction=.046, pad=.03)
    for n, g in G.items():
        gb = edt(g)*px; b = max(3, round(.12/px)); fr = np.zeros_like(g); fr[b:-b, b:-b] = True; ok = g & fr & (gb > .12) & C
        # lamella-edge strength from topography only: height gradient across the lamella axis, locally normalised
        ax, _c = lamella_axis(H, g, px); hp = gaussian_filter(H, u)-gaussian_filter(H, 5*u); gy, gx = np.gradient(hp)
        E = np.abs(-gx*np.sin(ax)+gy*np.cos(ax)); E = E/np.sqrt(gaussian_filter(E**2, 10*u)); edge[n] = E
        longp = ok & (dwell >= P) ; short = ok & event & (dwell < 3); q = {}
        obs = E[longp].mean()/E[short].mean(); null = []
        sh = int(1.5/px)
        while len(null) < 1000:      # slide the edge map across the pattern; keeps spatial correlation
            dy, dx = rng.integers(-sh, sh+1, 2)
            if np.hypot(dy, dx)*px < .3: continue
            R = np.roll(E, (dy, dx), (0, 1)); M = np.roll(g & (gb > .12), (dy, dx), (0, 1)); l, s = longp & M, short & M
            if l.sum() < 50 or s.sum() < 50: continue
            null.append(R[l].mean()/R[s].mean())
        q.update(contact_pixels=int(ok.sum()), long_dwell_um2=float(longp.sum()*px**2), edge_ratio=float(obs), edge_p=float((np.sum(np.array(null) >= obs)+1)/(len(null)+1)), edge_null95=np.percentile(null, [2.5, 97.5]).tolist())
        c = km(dwell[ok], event[ok]); q["median_dwell_pass"] = med(c); q["still_held_after_10_pass"] = float(c[c[:, 0] <= 10][-1, 1]); q["median_dwell_min"] = None if med(c) is None else med(c)*minute
        for lo, hi, ls in ((0, 45, "-"), (45, 91, "--")):
            ang = np.full(T.shape, np.nan)
            R = wall_pixels(T, g, px); _, iu = np.unique(R[:, 1]*1e4+R[:, 2], return_index=True); R1 = R[iu]; ang[R1[:, 1].astype(int), R1[:, 2].astype(int)] = np.abs((np.rad2deg(R1[:, 3]-ax)+90) % 180-90)
            m = ok & (ang >= lo) & (ang < hi); c = km(dwell[m], event[m]); x[1].step(c[:, 0], c[:, 1], where="post", color=col[n], ls=ls, label=f"{n}: wall moving {'along' if lo == 0 else 'across'} lamellae"); q["median_dwell_"+("along" if lo == 0 else "across")] = med(c); q["held10_"+("along" if lo == 0 else "across")] = float(c[c[:, 0] <= 10][-1, 1])
            yy, xx = np.nonzero(m); bb = (yy*px//.8)*100+xx*px//.8; uu = np.unique(bb); ii = {i: np.where(bb == i)[0] for i in uu}; w = []
            for _ in range(boot):
                j = np.concatenate([ii[i] for i in rng.choice(uu, len(uu))]); w.append(med(km(dwell[m][j], event[m][j])) or N)
            q["median_dwell_"+("along" if lo == 0 else "across")+"_ci95"] = np.percentile(w, [2.5, 97.5]).tolist()
        # grain-boundary interaction length: profile likelihood over l, controlling direction, distance and pass number
        R = wall_pixels(T, g, px); L = np.array([.1, .15, .2, .3, .4, .5, .7, 1, 1.4, 2, 3, 5])
        def prof(R):
            o = []
            for l in L:
                X = np.c_[np.cos(2*(R[:, 3]-ax)), R[:, 4]/1.0, np.log(R[:, 0]), np.exp(-R[:, 5]/l)]; mu, sd = X.mean(0), X.std(0)+1e-9
                m = LogisticRegression(C=1e3, max_iter=300).fit((X-mu)/sd, R[:, 6]); p = m.predict_proba((X-mu)/sd)[:, 1].clip(1e-9, 1-1e-9); o.append((np.sum(R[:, 6]*np.log(p)+(1-R[:, 6])*np.log(1-p)), m.coef_[0][3]))
            o = np.array(o); i = o[:, 0].argmax(); return L[i], o[i, 1]
        bl = (R[:, 1]*px//.8)*100+R[:, 2]*px//.8; ub = np.unique(bl); ix = {i: np.where(bl == i)[0] for i in ub}
        l0, s0 = prof(R); B = np.array([prof(R[np.concatenate([ix[i] for i in rng.choice(ub, len(ub))])]) for _ in range(boot)])
        q.update(gb_length_um=float(l0), gb_length_ci=np.percentile(B[:, 0], [2.5, 97.5]).tolist(), gb_slows=bool(s0 < 0), share_boot_slowing=float((B[:, 1] < 0).mean()))
        bins = [.12, .25, .5, .75, 1, 1.5, 2, 3]; h = [(R[(R[:, 5] >= i) & (R[:, 5] < j), 6].mean() if ((R[:, 5] >= i) & (R[:, 5] < j)).sum() > 60 else np.nan) for i, j in zip(bins[:-1], bins[1:])]; q["hazard_vs_gb"] = h
        for lab_, sel, st in (("scans 1-15", R[:, 0] <= 15, "-"), ("scans 16-38", R[:, 0] > 15, "--")):
            Q = R[sel]; h = [(Q[(Q[:, 5] >= i) & (Q[:, 5] < j), 6].mean() if ((Q[:, 5] >= i) & (Q[:, 5] < j)).sum() > 60 else np.nan) for i, j in zip(bins[:-1], bins[1:])]; q["hazard "+lab_] = h
            x[2].plot([(i+j)/2 for i, j in zip(bins[:-1], bins[1:])], h, "o"+st, ms=5, lw=1.2, color=col[n], label=f"{n}, {lab_}")
        x[3].hist(null, bins=40, histtype="step", color=col[n], label=f"{n}: shifted maps"); x[3].axvline(obs, color=col[n], lw=2.5); out[n] = q; x[0].contour(g, [.5], colors=col[n], extent=e, linewidths=1.5)
    x[0].set(title="Where walls wait", xlabel="x (µm)", ylabel="y (µm)"); x[1].set(title="How long walls wait", xlabel="scans since wall arrived", ylabel="fraction still held", ylim=(0, 1.02))
    x[2].set(title="Near grain boundaries", xlabel="distance to grain boundary (µm)", ylabel="switching probability per scan", ylim=(0, None))
    x[3].set(title="Long waits vs lamella edges", xlabel="edge strength, long / quick (line = observed)", ylabel="count")
    for q in x[1:]: q.grid(alpha=.3); q.legend(fontsize=11)
    f.tight_layout()
    letters(x); f.savefig("results/pinning.png", dpi=250); json.dump(out, open("results/pinning.json", "w"), indent=1); print(json.dumps(out, indent=1))

# ---------------------------------------------------------------- step 5
# grains of the 4 um CC / DD field, traced on topography only, (x, y) in units of field/256
POLY2 = {"C": [(125,50),(118,100),(122,180),(140,212),(165,245),(178,222),(230,200),(253,150),(253,2),(165,2)],
         "D": [(2,168),(62,152),(100,182),(105,200),(105,253),(2,253)], "E": [(2,82),(70,84),(95,55),(80,2),(2,2)]}

def other_series(cc, dd, boot=300):
    """Same direction analysis on CC (rising bias, frames 0-21) and DD (negative bias, frames 46-61, and the return to 0 V, frames 61-79)."""
    rng = np.random.default_rng(3); out = {}; keep = {}; col = {"C": "tab:green", "D": "tab:purple", "E": "tab:gray"}
    def fit(R):
        X = np.c_[np.ones(len(R)), np.cos(2*R[:, 3]), np.sin(2*R[:, 3]), R[:, 4], np.exp(-R[:, 5]/.5), np.log(R[:, 0])]
        b = LogisticRegression(C=1e3, max_iter=400, fit_intercept=False).fit(X, R[:, 6]).coef_[0]
        return np.rad2deg(.5*np.arctan2(b[2], b[1])) % 180, np.exp(2*np.hypot(b[1], b[2]))
    for tag, d, (a, b), sg in (("CC", cc, (0, 21), -1), ("DD", dd, (46, 61), 1), ("DD_return", dd, (61, 79), -1)):
        px, N, n = d["px_um"], b-a+1, d["p"].shape[1]; G = {k: polygon2mask((n, n), np.array([(y, x) for x, y in v])*n/256) for k, v in POLY2.items()}
        ref = (d["a"]*np.cos(np.deg2rad(d["p"]+41)))                      # phase near -41 deg = initial majority state of CC
        for sm in (.04, .02, .08):
            S, H, _ = signed(d, sm); S = S*np.sign((S*ref).sum())*sg; T = switch_frame(S[a:b+1])
            if sm == .04: keep[tag] = (d, H, T, G, a, N)
            for k, g in G.items():
                q = out.setdefault(tag, {}).setdefault(k, {}); new = g & (T > 0) & (T < N); R = wall_pixels(T, g, px)
                if min(R[:, 6].sum(), (R[:, 6] == 0).sum()) < 100: q[f"smoothing_{round(sm*1e3)}nm"] = "too few wall events"; continue
                f = fit(R); q[f"smoothing_{round(sm*1e3)}nm"] = dict(axis_deg=float(f[0]), odds_ratio=float(f[1]))
                if sm != .04: continue
                bl = (R[:, 1]*px//.4)*100+R[:, 2]*px//.4; ub = np.unique(bl); ix = {u: np.where(bl == u)[0] for u in ub}
                B = np.array([fit(R[np.concatenate([ix[u] for u in rng.choice(ub, len(ub))])]) for _ in range(boot)]); dv = (B[:, 0]-f[0]+90) % 180-90
                iso = 0
                for t in range(1, N):
                    L, m = label(g & (T == t)); near = np.unique(L[binary_dilation(T < t, iterations=max(1, round(.08/px))) & (L > 0)]); c = np.bincount(L.ravel(), minlength=m+1); iso += sum(c[i] for i in range(1, m+1) if i not in near)
                ax0, _c = lamella_axis(H, g, px); lam = np.rad2deg(ax0) % 180; dl = np.abs((np.rad2deg(R[:, 3])-lam+90) % 180-90)
                q.update(lamella_axis_deg=float(lam), fastest_axis_deg=float(f[0]), axis_ci95=(f[0]+np.percentile(dv, [2.5, 97.5])).tolist(), odds_ratio=float(f[1]), or_ci95=np.percentile(B[:, 1], [2.5, 97.5]).tolist(),
                         switched_um2=float(new.sum()*px**2), isolated_share=float(iso/new.sum()), largest_single_scan_share=float(max((g & (T == t)).sum() for t in range(1, N))/new.sum()),
                         probability_by_15deg=[float(R[(dl >= l) & (dl < l+15), 6].mean()) if ((dl >= l) & (dl < l+15)).sum() > 60 else None for l in range(0, 90, 15)])
        if tag == "CC": e0 = signed(d)[0]; e0 = np.abs(e0[:22][:, G["E"]]).mean(1); out["CC_unswitched_grain_E_magnitude_first_last"] = [float(e0[0]), float(e0[-1])]
    json.dump(out, open("results/other_series.json", "w"), indent=1)
    for tag in ("CC", "DD", "DD_return"):
        for k, q in out[tag].items(): print(tag, k, {a: (np.round(b, 2).tolist() if not isinstance(b, (dict, str)) and "prob" not in a else b) for a, b in q.items()})
    print("CC grain E (never switches) magnitude, first/last scan:", np.round(out["CC_unswitched_grain_E_magnitude_first_last"], 2))
    style(); f, x = plt.subplots(2, 3, figsize=(15, 9))
    for q, i in zip(x[0], (0, 9, 18)): phase_bar(f, phase_map(q, cc, i), q)
    for q, tag in ((x[1, 0], "CC"), (x[1, 2], "DD_return")):
        d, H, T, G, a, N = keep[tag]; e = [0, 4, 0, 4]; q.imshow(H, origin="lower", cmap="gray", extent=e); im = q.imshow(np.where((T > 0) & (T < N), T+a, np.nan), origin="lower", cmap="viridis", extent=e, interpolation="nearest")
        bar = f.colorbar(im, ax=q, fraction=.046, pad=.03); bar.set_label("scan at which pixel changed", fontsize=9); q.set(title=f"{tag.replace('_', ' ')}: frames {a}-{a+N-1}", xlabel="x (µm)", ylabel="y (µm)")
        for k, g in G.items():
            q.contour(g, [.5], colors=col[k], extent=e, linewidths=1.5); cy, cx = np.array(np.nonzero(g)).mean(1)*d["px_um"]; q.text(cx, cy, k, color="w", fontsize=12, weight="bold", ha="center", va="center", bbox=dict(boxstyle="round,pad=.25", fc=col[k], ec="none"))
    for k in "CD": q = np.array([np.nan if v is None else v for v in out["CC"][k]["probability_by_15deg"]], float); x[1, 1].plot(np.arange(7.5, 90, 15), q, "o-", ms=5, lw=1.2, color=col[k], label=f"CC grain {k}")
    q = np.array([np.nan if v is None else v for v in out["DD_return"]["D"]["probability_by_15deg"]], float); x[1, 1].plot(np.arange(7.5, 90, 15), q, "s--", ms=5, lw=1.2, color="tab:red", label="DD return, grain D")
    x[1, 1].set(title="Switching vs wall direction", xlabel="wall normal vs lamella axis (deg)", ylabel="switching probability per scan", ylim=(0, None)); x[1, 1].grid(alpha=.3); x[1, 1].legend(fontsize=8)
    f.tight_layout(); letters(x); f.savefig("results/other_series.png", dpi=250); plt.close(f)

# ---------------------------------------------------------------- step 4
def forecast(d):
    """Part 1: first model, frames 0-24 -> 38 (fails). Part 2: second, exploratory model, 8 passes ahead."""
    V,px,N=d["V"],d["px_um"],len(d["V"]); S,H,_=signed(d); T=switch_frame(S); G=grains(T.shape[0]); axes={k:lamella_axis(H,g,px)[0] for k,g in G.items()}; rng=np.random.default_rng(0)
    for g in "AB":
        q=np.arange(21,32); ar=((S<0)&G[g]).sum((1,2))*px**2; print(g,"area change, frames 21-31 (bias <= 9 V): %.3f um2/pass"%np.polyfit(q,ar[q],1)[0])
    def feats(W):
        W=W.copy(); W['lnn']=np.log(W.npass); W['dV']=W.V-W.Vmax; W['gA']=(W.grain=='A')*1.; W['al2']=W.along**2; W['gbx']=np.exp(-W.dgb/0.5); return W
    MOD={'M0 rate only':['d'],'M1 voltage':['d','V'],'M2 voltage+history':['d','V','Vmax','lnn'],
         'M3 lamella angle':['d','al2'],'M4 voltage+lamella':['d','V','al2'],'M5 voltage+history+lamella':['d','V','Vmax','lnn','al2'],
         'M6 lamella+GB distance':['d','al2','gbx'],'M7 voltage+lamella+GB':['d','V','al2','gbx']}
    GR=['gA']
    def fit(W,c): return make_pipeline(StandardScaler(),LogisticRegression(C=1e3,max_iter=500)).fit(W[c],W.ev)
    def ll(y,p): p=np.clip(p,1e-6,1-1e-6); return -(y*np.log(p)+(1-y)*np.log(1-p))
    W=feats(wall_table(T,G,px,axes,V,0,N-1)); K=24
    Ttr=switch_frame(S[:K+1])                          # training labels never see frames > K
    Wtr=feats(wall_table(Ttr,G,px,axes,V,0,K-2))
    Wte=W[W.frame>K]
    blocks=(Wte.y//20)*100+Wte.x//20
    out=[]
    def boot(dl,bl):
        s=pd.DataFrame(dict(b=np.asarray(bl),s=dl)).groupby('b').s.agg(['sum','size']).to_numpy(); n=len(s)
        r=[(lambda q:q[:,0].sum()/q[:,1].sum())(s[rng.integers(0,n,n)]) for _ in range(1000)]; return np.percentile(r,[2.5,97.5])
    base=None
    for name,c in MOD.items():
        m=fit(Wtr,c+GR); p=m.predict_proba(Wte[c+GR])[:,1]; l=ll(Wte.ev.values,p)
        if base is None: base=l
        ci=boot((base-l),blocks)/base.mean(); r=dict(model=name,skill=1-l.mean()/base.mean(),lo=ci[0],hi=ci[1],pred_obs=p.sum()/Wte.ev.sum())
        for g in 'AB':
            q=(Wte.grain==g).values; r['skill_'+g]=1-l[q].mean()/base[q].mean(); r['po_'+g]=p[q].sum()/Wte.ev[q].sum()
        out.append(r)
    R=pd.DataFrame(out); print('FORWARD (train frames<=24, test 25-38)\n',R.round(3).to_string(index=False))
    # cross grain: train one grain, test the other (angle effect transfer; intercept recalibrated on target so only the shape is tested)
    print('CROSS GRAIN')
    for a,b in (('A','B'),('B','A')):
        tr,te=W[W.grain==a],W[W.grain==b]
        for name in ('M0 rate only','M1 voltage','M2 voltage+history','M3 lamella angle','M6 lamella+GB distance'):
            c=MOD[name]; m=fit(tr,c); e=m.decision_function(te[c]); 
            lo,hi=-12,12
            for _ in range(50):
                mid=(lo+hi)/2; (lo,hi)=(mid,hi) if (1/(1+np.exp(-e-mid))).mean()<te.ev.mean() else (lo,mid)
            l=ll(te.ev.values,1/(1+np.exp(-e-mid))).mean(); 
            if name.startswith('M0'): b0=l
            print(a,'->',b,name,'skill %.3f'%(1-l/b0))
    # angle effect, controlled
    def coef(Wx,c): 
        m=fit(Wx,c); return dict(zip(c,m[1].coef_[0]/m[0].scale_))
    print('ODDS RATIOS parallel-to-lamella vs across (al2 0->1), controlling d,V,lnn,gbx,curv')
    for g in 'AB':
        Wg=W[W.grain==g].reset_index(drop=True); bl=((Wg.y//20)*100+Wg.x//20).values; ub=np.unique(bl); ix={b:np.where(bl==b)[0] for b in ub}; c=['d','V','lnn','al2','gbx','curv']
        f=coef(Wg,c); bs=[coef(Wg.iloc[np.concatenate([ix[b] for b in rng.choice(ub,len(ub))])],c) for _ in range(150)]
        for k in ('al2','V','lnn','gbx','curv'): print(g,k,'beta %.2f  CI %s'%(f[k],np.percentile([q[k] for q in bs],[2.5,97.5]).round(2)))
    # direct direction statistic by 15 deg bins, first layer only, hazard ratio
    # frame-level voltage test
    F=W[W.d<=1.5*px].groupby(['grain','frame']).agg(h=('ev','mean'),V=('V','first'),Vmax=('Vmax','first')).reset_index(); F['down']=F.frame.map(lambda k:V[k]<V[k-1])
    for g in 'AB':
        q=F[(F.grain==g)&(F.frame>3)]; res=np.log(q.h)-np.polyval(np.polyfit(np.log(q.frame),np.log(q.h),2),np.log(q.frame)); dn=q.down.values
        obs=res[dn].mean()-res[~dn].mean(); pm=[(lambda s:res[s].mean()-res[~s].mean())(rng.permutation(dn)) for _ in range(5000)]
        print(g,'down/up hazard ratio %.2f  perm p=%.3f'%(np.exp(obs),(np.abs(pm)>=abs(obs)).mean()),'n down',dn.sum())
    # rollout
    def roll(c,nmc=20):
        m=fit(Wtr,c+GR); prob=np.zeros((N-1-K,)+T.shape)
        for _ in range(nmc):
            Tc=np.where(Ttr>K,N,Ttr).copy()
            for k in range(K,N-1):
                X=feats(wall_table(Tc,G,px,axes,V,k,k+1)); p=m.predict_proba(X[c+GR])[:,1]; e=rng.random(len(p))<p; Tc[X.y[e],X.x[e]]=k+1; prob[k-K]+=(Tc<=k+1)
        return prob/nmc
    reg=(G['A']|G['B'])&(Ttr>K); obs=np.array([(T<=k+1) for k in range(K,N-1)]); print('ROLLOUT from frame 24; at-risk area um2',reg.sum()*px**2,'observed switched by 38',(obs[-1]&reg).sum()*px**2)
    pers=((obs[-1]&reg)).mean(where=reg); 
    print('no-change Brier',((0-obs[-1][reg])**2).mean())
    ro={}
    for n in ('M0 rate only','M1 voltage','M2 voltage+history','M3 lamella angle','M6 lamella+GB distance','M7 voltage+lamella+GB'):
        P=roll(MOD[n]); ro[n]=P; b=((P[-1][reg]-obs[-1][reg])**2).mean(); pr=P[-1]>.5; i=(pr&obs[-1]&reg).sum()/max(((pr|obs[-1])&reg).sum(),1)
        print(n,'Brier %.4f IoU %.3f'%(b,i),'area pred %.2f'%(P[-1][reg].sum()*px**2), 'A %.2f/%.2f B %.2f/%.2f'%tuple(v for g in 'AB' for v in ((P[-1]*(reg&G[g])).sum()*px**2,(obs[-1]&reg&G[g]).sum()*px**2)))


    # ---- Part 2: recent window + structure, chosen after Part 1 failed
    HZN=8
    def X(W,full): return np.c_[W.d,W.along**2,np.minimum(W.dgb,3)] if full else np.c_[W.d]
    for K in (18,21,24,27,30):
        Tt=switch_frame(S[:K+1]); reg=(G['A']|G['B'])&(Tt>K); obs=(T<=K+HZN)&reg; line=[f"no change {obs[reg].mean():.3f}"]
        for lab,win,full in (('rate, all history',K,0),('rate, last 6',6,0),('structure, last 6',6,1)):
            ms={g:(lambda W:make_pipeline(StandardScaler(),LogisticRegression(C=10,max_iter=500)).fit(X(W,full),W.ev))(wall_table(Tt,{g:G[g]},px,axes,V,max(0,K-2-win),K-2)) for g in 'AB'}
            P=np.zeros(T.shape)
            for _ in range(12):
                Tc=np.where(Tt>K,N,Tt).copy()
                for k in range(K,K+HZN):
                    for g in 'AB':
                        W=wall_table(Tc,{g:G[g]},px,axes,V,k,k+1); e=rng.random(len(W))<ms[g].predict_proba(X(W,full))[:,1]; Tc[W.y[e],W.x[e]]=k+1
                P+=Tc<=K+HZN
            P/=12; line.append(f"{lab} {((P-obs)[reg]**2).mean():.3f} (area {P[reg].sum()*px**2:.2f})")
        print('origin',K,'Brier:',' | '.join(line),'| observed area %.2f'%(obs.sum()*px**2))


# ---------------------------------------------------------------- step 6: checks prompted by an external review
# ------------------------------------------------------------------ tools
def axial(a):
    """Signed difference between axial angles (deg), in [-90, 90)."""
    return (np.asarray(a, float) + 90) % 180 - 90

def inside(a, ci):
    lo, hi = ci
    return bool((a - lo) % 180 <= hi - lo)

def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.ndarray): return clean(o.tolist())
    if isinstance(o, (bool, np.bool_)): return bool(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, (float, np.floating)): return float(o) if np.isfinite(o) else None
    return o

def save(name, obj):
    with open(os.path.join("results", name), "w") as f: json.dump(clean(obj), f, indent=1)

def design(R, V=None):
    """Columns of pipeline.fastest(); optionally bias and distance below the earlier maximum bias."""
    cols = [np.ones(len(R)), np.cos(2*R[:, 3]), np.sin(2*R[:, 3]), R[:, 4], np.exp(-R[:, 5]/.5), np.log(R[:, 0])]
    if V is not None:
        V = np.asarray(V, float); k = R[:, 0].astype(int); vprev = np.r_[-np.inf, np.maximum.accumulate(V)[:-1]]
        cols += [V[k], np.minimum(V[k] - vprev[k], 0.)]
    return np.column_stack(cols)

def fit_logit(X, y):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        m = LogisticRegression(C=1e4, max_iter=3000, fit_intercept=False).fit(X, y)
    return m.coef_[0], not any(issubclass(q.category, ConvergenceWarning) for q in w)

def axis_or(b):
    return float(np.rad2deg(.5*np.arctan2(b[2], b[1])) % 180), float(np.exp(2*np.hypot(b[1], b[2])))

def quick_fit(R):
    return axis_or(fit_logit(design(R), R[:, 6].astype(int))[0])

def enough(R, k=100):
    return len(R) > 0 and min(R[:, 6].sum(), (R[:, 6] == 0).sum()) >= k

def block_groups(y, x, px, size):
    ids = (np.asarray(y)*px//size).astype(np.int64)*100000 + (np.asarray(x)*px//size).astype(np.int64)
    order = np.argsort(ids, kind="stable"); _, start = np.unique(ids[order], return_index=True)
    return np.split(order, start[1:])

def resample(groups, rng):
    return np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])

def lamella(H, g, px):
    a, coh = lamella_axis(H, g, px); return float(np.rad2deg(a) % 180), float(coh)


# ------------------------------------------------------------------ direction: Wald test, debiased OR, scan axes, bias terms
def direction_test(R, px, block_um, rng, nboot, V=None, lam=None):
    X, y = design(R, V), R[:, 6].astype(int); b, ok = fit_logit(X, y)
    groups = block_groups(R[:, 1], R[:, 2], px, block_um); B, bad = [], 0
    for _ in range(nboot):
        j = resample(groups, rng)
        if y[j].min() == y[j].max(): continue
        bb, okb = fit_logit(X[j], y[j]); B.append(bb); bad += (not okb)
    B = np.array(B); b12 = b[1:3]; Sig = np.cov(B[:, 1:3].T)
    wald = float(b12 @ np.linalg.solve(Sig, b12)); r2 = float(b12 @ b12 - np.trace(Sig))   # E|b_hat|^2 = |b|^2 + tr(Sigma)
    ax, OR = axis_or(b); axb = np.rad2deg(.5*np.arctan2(B[:, 2], B[:, 1])) % 180
    ci = (ax + np.percentile(axial(axb - ax), [2.5, 97.5])).tolist()
    q = dict(n_rows=len(R), n_events=int(y.sum()), n_blocks=len(groups), block_um=block_um, n_boot=len(B),
             fit_converged=bool(ok), boot_not_converged=int(bad), fastest_axis_deg=ax, axis_ci95=ci,
             odds_ratio=OR, odds_ratio_debiased=float(np.exp(2*np.sqrt(max(r2, 0.)))),
             or_ci95=np.percentile(np.exp(2*np.hypot(B[:, 1], B[:, 2])), [2.5, 97.5]).tolist(),
             wald_chi2=wald, wald_p=float(chi2.sf(wald, 2)),
             offset_from_0_deg=float(axial(ax)), offset_from_90_deg=float(axial(ax - 90)),
             axis_0_inside_ci=inside(0., ci), axis_90_inside_ci=inside(90., ci))   # 0/90 = scan and pixel-grid axes
    if lam is not None:
        q.update(lamella_axis_deg=float(lam), offset_from_lamella_deg=float(axial(ax - lam)), lamella_inside_ci=inside(lam, ci))
    return q

def show(tag, q):
    print(f"{tag}: axis {q['fastest_axis_deg']:.0f} (CI {q['axis_ci95'][0]:.0f}..{q['axis_ci95'][1]:.0f}), "
          f"lamella {q.get('lamella_axis_deg', np.nan):.0f}, OR {q['odds_ratio']:.1f} (debiased {q['odds_ratio_debiased']:.1f}, "
          f"CI {q['or_ci95'][0]:.1f}-{q['or_ci95'][1]:.1f}), Wald p {q['wald_p']:.2g}, blocks {q['n_blocks']}, "
          f"0 deg in CI {q['axis_0_inside_ci']}, 90 deg in CI {q['axis_90_inside_ci']}, converged {q['fit_converged']}", flush=True)

def hh_direction(hh, rng, nboot):
    px, V = hh["px_um"], np.asarray(hh["V"], float)
    S, H, dr = signed(hh); T = switch_frame(S); G = grains(T.shape[0])
    Hu = np.mean([shift(x, r, order=1, mode="nearest") for x, r in zip(hh["h_unflat"], dr)], 0) if "h_unflat" in hh else None
    vprev = np.r_[-np.inf, np.maximum.accumulate(V)[:-1]]
    out = dict(source=hh["source"], fast_axis_deg=hh.get("fast_axis_deg"), line_ratio=hh.get("line_ratio"))
    for n, g in G.items():
        R = wall_pixels(T, g, px); lam, coh = lamella(H, g, px); q = dict(lamella_axis_deg=lam, lamella_coherence=coh)
        if Hu is not None:
            q["lamella_axis_unflattened_deg"], q["lamella_coherence_unflattened"] = lamella(Hu, g, px)
            print(f"HH {n}: lamella axis {lam:.0f} deg (flattened) vs {q['lamella_axis_unflattened_deg']:.0f} deg (unflattened)")
        q["base"] = direction_test(R, px, .8, rng, nboot, lam=lam); show(f"HH {n} base", q["base"])
        q["with_bias_terms"] = direction_test(R, px, .8, rng, nboot, V=V, lam=lam); show(f"HH {n} +bias", q["with_bias_terms"])
        k = R[:, 0].astype(int); newmax = V[k] > vprev[k]
        for name, sel in (("passes_at_new_max_bias", newmax), ("passes_not_above_earlier_max", ~newmax)):
            if enough(R[sel]):
                q[name] = direction_test(R[sel], px, .8, rng, nboot, lam=lam); show(f"HH {n} {name}", q[name])
            else:
                q[name] = "too few events"
        for blk in (.4, 1.6):
            r = direction_test(R, px, blk, rng, max(50, nboot//2), lam=lam)
            q[f"block_{blk}um"] = {key: r[key] for key in ("n_blocks", "axis_ci95", "or_ci95", "wald_p")}
        out[n] = q
    return out

SEGS = (("CC", "cc", (0, 21), -1), ("DD", "dd", (46, 61), 1), ("DD_return", "dd", (61, 79), -1))

def other_direction(cc, dd, rng, nboot):
    data, out = dict(cc=cc, dd=dd), {}
    for tag, key, (a, b), sg in SEGS:
        d = data[key]; px, n = d["px_um"], d["p"].shape[1]
        G = {k: polygon2mask((n, n), np.array([(y, x) for x, y in v])*n/256) for k, v in POLY2.items()}
        ref = d["a"]*np.cos(np.deg2rad(d["p"] + 41))
        S, H, _ = signed(d); S = S*np.sign((S*ref).sum())*sg; T = switch_frame(S[a:b+1])
        for k, g in G.items():
            R = wall_pixels(T, g, px)
            if not enough(R): out.setdefault(tag, {})[k] = "too few wall events"; continue
            lam, coh = lamella(H, g, px)
            q = direction_test(R, px, .4, rng, nboot, lam=lam); q["lamella_coherence"] = coh; show(f"{tag} {k}", q)
            r = direction_test(R, px, .8, rng, max(50, nboot//2), lam=lam)
            q["block_0.8um"] = {key2: r[key2] for key2 in ("n_blocks", "axis_ci95", "or_ci95", "wald_p")}
            out.setdefault(tag, {})[k] = q
    return out


# ------------------------------------------------------------------ angle agreement over ALL analysable segments
def angle_rows(dir_out, oth_out):
    rows = []
    for g in ("A", "B"):
        q = dir_out.get(g, {}).get("base") if isinstance(dir_out.get(g), dict) else None
        if isinstance(q, dict): rows.append(("HH_"+g, q["fastest_axis_deg"], q["lamella_axis_deg"], q["wald_p"]))
    for tag, gr in oth_out.items():
        for g, q in gr.items():
            if isinstance(q, dict) and "fastest_axis_deg" in q:
                rows.append((f"{tag}_{g}", q["fastest_axis_deg"], q["lamella_axis_deg"], q["wald_p"]))
    return rows

def angle_agreement(rows, rng, tol=15., nmc=100000):
    def test(sel):
        if not sel: return None
        off = np.array([abs(axial(r[1] - r[2])) for r in sel]); k = len(off); sims = rng.uniform(0, 90, (nmc, k)).mean(1)
        return dict(segments=[r[0] for r in sel], offsets_deg=off.tolist(), mean_offset_deg=float(off.mean()),
                    p_mean_offset=float((1 + (sims <= off.mean()).sum())/(nmc + 1)),
                    n_within_tol=int((off <= tol).sum()), p_within_tol=float(binom.sf((off <= tol).sum() - 1, k, tol/90)))
    near_scan = lambda r: min(abs(axial(r[2])), abs(axial(r[2] - 90))) <= tol
    return dict(tolerance_deg=tol, note="tolerance fixed after seeing the data; segments assumed independent; H0 = offsets uniform on 0-90 deg",
                all_segments=test(rows), significant_anisotropy_only=test([r for r in rows if r[3] < .05]),
                lamella_not_within_tol_of_scan_axes=test([r for r in rows if not near_scan(r)]))


# ------------------------------------------------------------------ shape null v2: smooth isotropic fronts, same measurement chain, scan-axis variant
def regrow(t0, gg, rng, rough_px, corr_px, aniso=None):
    """Grow from the real first frame with the real area per frame. Next pixels = smallest (Euclidean distance to switched + frozen
    correlated noise). aniso = edt sampling (sy, sx): (1, 1/r) makes growth r times faster along x."""
    last = int(t0.max()); t = t0.copy(); t[gg & (t0 > 0)] = last; on = gg & (t0 == 0)
    if not on.any(): return None
    noise = gaussian_filter(rng.standard_normal(t0.shape), corr_px); noise *= rough_px/noise.std()
    samp = (1., 1.) if aniso is None else aniso
    for k in range(1, last):
        need = int((gg & (t0 == k)).sum())
        if need == 0: continue
        cand = np.flatnonzero(gg & ~on)
        if not len(cand): break
        if need >= len(cand): pick = cand
        else:
            score = edt(~on, sampling=samp).ravel()[cand] + noise.ravel()[cand]
            pick = cand[np.argpartition(score, need - 1)[:need]]
        on.ravel()[pick] = True; t.ravel()[pick] = k
    return t

def measure_like_pipeline(t, nfr, sig_px):
    """Simulated switching map -> +/-1 frames -> same Gaussian smoothing as signed() -> switch_frame()."""
    S = np.where(t[None] > np.arange(nfr)[:, None, None], -1., 1.)
    return switch_frame(np.array([gaussian_filter(s, sig_px) for s in S]))

def shape_null_v2(hh, cc, rng, n_iso=99, n_scan=20):
    jobs = []
    S, H, _ = signed(hh); T = switch_frame(S)
    for k, g in grains(T.shape[0]).items(): jobs.append(("HH_"+k, hh["px_um"], H, T, g))
    S, H, _ = signed(cc); S = -S*np.sign((S*(cc["a"]*np.cos(np.deg2rad(cc["p"] + 41)))).sum()); T = switch_frame(S[:22]); m = T.shape[0]
    jobs.append(("CC_C", cc["px_um"], H, T, polygon2mask((m, m), np.array([(y, x) for x, y in POLY2["C"]])*m/256)))
    variants = (("isotropic_rough20nm", None, .02, .04, n_iso, None), ("isotropic_rough60nm", None, .06, .08, n_iso, None),
                )   # scan-axis variants dropped: they fail the self-test
    out = {}
    for name, px, H, T, g in jobs:
        yy, xx = np.nonzero(g); pad = 12
        c = (slice(max(yy.min() - pad, 0), yy.max() + pad), slice(max(xx.min() - pad, 0), xx.max() + pad)); t0, gg = T[c], g[c]
        nfr, sig, lam = int(T.max()), .04/px, lamella(H, g, px)[0]
        oax, oor = quick_fit(wall_pixels(t0, gg, px)); q = dict(observed_axis_deg=oax, observed_odds_ratio=oor, lamella_axis_deg=lam)
        for vname, samp, rough, corr, nsim, want in variants:
            sims = []
            for _ in range(nsim):
                t = regrow(t0, gg, rng, rough/px, corr/px, samp)
                if t is None: break
                sims.append(quick_fit(wall_pixels(measure_like_pipeline(t, nfr, sig), gg, px)))
            if not sims: q[vname] = "no starting domain in grain"; continue
            Bs = np.array(sims); cax = float(np.rad2deg(.5*np.angle(np.exp(2j*np.deg2rad(Bs[:, 0])).mean())) % 180)
            r = dict(n=len(Bs), null_median_or=float(np.median(Bs[:, 1])), null_95th_or=float(np.percentile(Bs[:, 1], 95)),
                     null_max_or=float(Bs[:, 1].max()), mean_axis_deg=cax)
            if want is None:
                r.update(p=float((1 + (Bs[:, 1] >= oor).sum())/(len(Bs) + 1)), median_offset_from_lamella_deg=float(np.median(np.abs(axial(Bs[:, 0] - lam)))))
            else:
                r.update(share_axis_within_15deg_of_scan_axis=float((np.abs(axial(Bs[:, 0] - want)) < 15).mean()))
            q[vname] = r; print(name, vname, {k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in r.items()}, flush=True)
        out[name] = q
    return out


# ------------------------------------------------------------------ waiting times and grain-boundary hazard with joint block bootstrap
def km(t, e):
    s, o = 1., [(0, 1.)]
    for q in np.unique(t[e]):
        s *= 1 - (e & (t == q)).sum()/(t >= q).sum(); o.append((int(q), s))
    return np.array(o)

def km_median(t, e, cap):
    c = km(t, e); hit = c[:, 1] <= .5
    return float(c[hit][0, 0]) if hit.any() else float(cap)

def pinning_ci(hh, rng, nboot):
    px, N = hh["px_um"], len(hh["V"]); minute = float(np.median(np.diff(hh["t"]))/60)
    S, H, _ = signed(hh); T = switch_frame(S); G = grains(T.shape[0]); u = .0403/px
    first = np.full(T.shape, -1)
    for k in range(N):
        m = (T > k) & binary_dilation(T <= k, iterations=max(1, round(u))) & (first < 0); first[m] = k
    C = first >= 0; dwell = np.where(C, np.minimum(T, N - 1) - first, 0); event = C & (T < N)
    bins = [.12, .25, .5, .75, 1, 1.5, 2, 3]
    out = dict(minutes_per_pass=minute, note=f"medians in passes; value {N} = median not reached; data are interval-censored at 1 pass")
    for n, g in G.items():
        gb = edt(g)*px; b = max(3, round(.12/px)); fr = np.zeros_like(g); fr[b:-b, b:-b] = True; ok = g & fr & (gb > .12) & C
        ax = lamella_axis(H, g, px)[0]; R = wall_pixels(T, g, px)
        _, iu = np.unique(R[:, 1]*1e5 + R[:, 2], return_index=True); R1 = R[iu]
        ang = np.full(T.shape, np.nan); ang[R1[:, 1].astype(int), R1[:, 2].astype(int)] = np.abs(axial(np.rad2deg(R1[:, 3] - ax)))
        yy, xx = np.nonzero(ok & np.isfinite(ang)); al = ang[yy, xx] < 45; dw, ev = dwell[yy, xx], event[yy, xx]
        def meds(j):
            ja, jc = j[al[j]], j[~al[j]]; return km_median(dw[ja], ev[ja], N), km_median(dw[jc], ev[jc], N)
        a0, c0 = meds(np.arange(len(yy))); groups = block_groups(yy, xx, px, .8)
        B = np.array([meds(resample(groups, rng)) for _ in range(nboot)])
        q = dict(n_along=int(al.sum()), n_across=int((~al).sum()), median_along_pass=a0, median_across_pass=c0,
                 median_along_min=a0*minute, median_across_min=c0*minute,
                 median_along_ci95=np.percentile(B[:, 0], [2.5, 97.5]).tolist(), median_across_ci95=np.percentile(B[:, 1], [2.5, 97.5]).tolist(),
                 across_minus_along_ci95=np.percentile(B[:, 1] - B[:, 0], [2.5, 97.5]).tolist(), share_boot_across_longer=float((B[:, 1] > B[:, 0]).mean()))
        gbg = block_groups(R[:, 1], R[:, 2], px, .8)
        def hz(Q):
            h = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                s = (Q[:, 5] >= lo) & (Q[:, 5] < hi); h.append(Q[s, 6].mean() if s.sum() > 60 else np.nan)
            near, far = Q[Q[:, 5] < .5, 6], Q[(Q[:, 5] >= 2) & (Q[:, 5] < 3), 6]
            h.append(near.mean()/far.mean() if len(near) > 60 and len(far) > 60 and far.mean() > 0 else np.nan); return h
        h0 = hz(R); HB = np.array([hz(R[resample(gbg, rng)]) for _ in range(nboot)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning); ci = np.nanpercentile(HB, [2.5, 97.5], axis=0).T.tolist()
        q.update(gb_bins_um=bins, hazard_vs_gb=h0[:-1], hazard_vs_gb_ci95=ci[:-1], hazard_ratio_within_0p5_vs_2to3um=h0[-1], hazard_ratio_ci95=ci[-1])
        out[n] = q; print("pinning", n, {k2: v for k2, v in q.items() if "gb" not in k2}, flush=True)
    return out


# ------------------------------------------------------------------ forecast Part 2 with block-bootstrap CI and MC check
def forecast_ci(hh, rng, nmc=24, origins=(18, 21, 24, 27, 30), hzn=8):
    d = bin2(hh) if str(hh["source"]).startswith("ibw") else hh
    V, px, N = d["V"], d["px_um"], len(d["V"]); S, H, _ = signed(d); T = switch_frame(S); G = grains(T.shape[0])
    axes = {k: lamella_axis(H, g, px)[0] for k, g in G.items()}
    feat = lambda W, full: np.c_[W.d, W.along**2, np.minimum(W.dgb, 3)] if full else np.c_[W.d]
    def rel(a, b, j):
        s = a[j].sum(); return np.nan if s == 0 else 1 - b[j].sum()/s
    out = dict(note="Part 2 model was chosen after Part 1 failed on the same series: exploratory, not confirmatory")
    for K in origins:
        if K + hzn > N - 1: continue
        Tt = switch_frame(S[:K+1]); reg = (G["A"] | G["B"]) & (Tt > K); obs = ((T <= K + hzn) & reg).astype(float); pred = {}
        for name, full in (("rate_last6", False), ("structure_last6", True)):
            ms = {}
            for g in "AB":
                W = wall_table(Tt, {g: G[g]}, px, axes, V, max(0, K - 8), K - 2)
                ms[g] = make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=500)).fit(feat(W, full), W.ev)
            halves = [np.zeros(T.shape), np.zeros(T.shape)]
            for i in range(nmc):
                Tc = np.where(Tt > K, N, Tt).copy()
                for k in range(K, K + hzn):
                    for g in "AB":
                        W = wall_table(Tc, {g: G[g]}, px, axes, V, k, k + 1)
                        if len(W) == 0: continue
                        e = rng.random(len(W)) < ms[g].predict_proba(feat(W, full))[:, 1]
                        Tc[W.y.to_numpy()[e], W.x.to_numpy()[e]] = k + 1
                halves[i % 2] += (Tc <= K + hzn)
            pred[name] = (halves[0] + halves[1])/nmc
            pred[name + "_halves"] = [halves[0]/((nmc + 1)//2), halves[1]/(nmc//2)]
        yy, xx = np.nonzero(reg); o = obs[yy, xx]; groups = block_groups(yy, xx, px, .8); allj = np.arange(len(o))
        er = (pred["rate_last6"][yy, xx] - o)**2; es = (pred["structure_last6"][yy, xx] - o)**2; en = o.copy()
        bs = np.array([(rel(er, es, j), rel(en, es, j)) for j in (resample(groups, rng) for _ in range(1000))])
        mc = [rel((pred["rate_last6_halves"][h][yy, xx] - o)**2, (pred["structure_last6_halves"][h][yy, xx] - o)**2, allj) for h in (0, 1)]
        out[f"origin_{K}"] = dict(n_blocks=len(groups), brier_no_change=float(en.mean()), brier_rate=float(er.mean()), brier_structure=float(es.mean()),
                                  structure_vs_rate=rel(er, es, allj), structure_vs_rate_ci95=np.nanpercentile(bs[:, 0], [2.5, 97.5]).tolist(),
                                  structure_vs_no_change=rel(en, es, allj), structure_vs_no_change_ci95=np.nanpercentile(bs[:, 1], [2.5, 97.5]).tolist(),
                                  structure_vs_rate_in_two_mc_halves=mc)
        print("forecast origin", K, {k2: (np.round(v, 3).tolist() if not isinstance(v, int) else v) for k2, v in out[f"origin_{K}"].items()}, flush=True)
    return out

def forecast_ablation(hh, rng, nmc=24, origins=(27, 30), hzn=8):
    """Which structural feature carries the forecast gain? Same second model with lamella direction only, boundary distance only, or both."""
    d = bin2(hh) if str(hh["source"]).startswith("ibw") else hh
    V, px, N = d["V"], d["px_um"], len(d["V"]); S, H, _ = signed(d); T = switch_frame(S); G = grains(T.shape[0]); axes = {k: lamella_axis(H, g, px)[0] for k, g in G.items()}
    feats = dict(rate=lambda W: np.c_[W.d], lamella=lambda W: np.c_[W.d, W.along**2], boundary=lambda W: np.c_[W.d, np.minimum(W.dgb, 3)], both=lambda W: np.c_[W.d, W.along**2, np.minimum(W.dgb, 3)]); out = {}
    for K in origins:
        Tt = switch_frame(S[:K+1]); reg = (G["A"] | G["B"]) & (Tt > K); yy, xx = np.nonzero(reg); o = (T[yy, xx] <= K+hzn).astype(float); e = {}
        for name, ft in feats.items():
            ms = {g: (lambda W: make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=500)).fit(ft(W), W.ev))(wall_table(Tt, {g: G[g]}, px, axes, V, K-8, K-2)) for g in "AB"}; P = np.zeros(T.shape)
            for _ in range(nmc):
                Tc = np.where(Tt > K, N, Tt).copy()
                for k in range(K, K+hzn):
                    for g in "AB":
                        W = wall_table(Tc, {g: G[g]}, px, axes, V, k, k+1); h = rng.random(len(W)) < ms[g].predict_proba(ft(W))[:, 1]; Tc[W.y.to_numpy()[h], W.x.to_numpy()[h]] = k+1
                P += Tc <= K+hzn
            e[name] = (P[yy, xx]/nmc-o)**2
        gr = block_groups(yy, xx, px, .8); q = {}
        for name in ("lamella", "boundary", "both"):
            b = [1-e[name][j].sum()/e["rate"][j].sum() for j in (resample(gr, rng) for _ in range(1000))]; q[name] = [float(1-e[name].sum()/e["rate"].sum())]+np.percentile(b, [2.5, 97.5]).tolist()
        out[f"origin_{K}"] = q; print("ablation origin", K, {a: np.round(v, 2).tolist() for a, v in q.items()}, flush=True)
    return out

def lamella_from_signals(hh):
    """Lamella axis of each HH grain from topography and, independently, from PFM amplitude of the first three frames, at four filter scales."""
    px = hh["px_um"]; u = .0403/px; _, H, dr = signed(hh); A0 = np.mean([shift(hh["a"][i], dr[i], order=1, mode="nearest") for i in range(3)], 0); out = {}
    for n, g in grains(H.shape[0]).items():
        w = edt(g) > 8*u; q = {}
        for name, M in (("topography", H), ("amplitude", A0)):
            for lo, hi in ((.8, 5), (1.5, 5), (1.5, 3), (2, 8)):
                f = gaussian_filter(M, lo*u)-gaussian_filter(M, hi*u); gy, gx = np.gradient(f)
                q[f"{name}_{lo}_{hi}"] = float(np.rad2deg(.5*np.arctan2(2*(gx*gy)[w].sum(), (gx**2-gy**2)[w].sum())+np.pi/2) % 180)
        out[n] = q; print("lamella axis", n, {k: round(a) for k, a in q.items()})
    return out

def checks(hh, cc, dd):
    """Follow-up checks from an external review: significance, bias terms, block size, smoother shape null, intervals for waits and forecasts."""
    rng = np.random.default_rng(11); save("check_lamella_axis.json", lamella_from_signals(hh))
    a, b = hh_direction(hh, rng, 200), other_direction(cc, dd, rng, 200); save("check_direction.json", dict(HH=a, other=b, agreement=angle_agreement(angle_rows(a, b), rng)))
    save("check_shape.json", shape_null_v2(hh, cc, rng)); save("check_waiting.json", pinning_ci(hh, rng, 200)); save("check_forecast.json", forecast_ci(hh, rng)); save("check_ablation.json", forecast_ablation(hh, np.random.default_rng(12)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--hh", help="raw HH Series.zip from Zenodo"); ap.add_argument("--cc", help="raw CC Series.zip from Zenodo"); ap.add_argument("--dd", help="raw DD Series.zip from Zenodo"); arg = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    def raw(path, tag):                                     # given path, or a zip lying next to this file
        c = [path] if path else [os.path.join(here, tag+x) for x in (" Series.zip", "_Series.zip")]; return next((os.path.abspath(q) for q in c if os.path.exists(q)), None)
    zh, zc, zd = raw(arg.hh, "HH"), raw(arg.cc, "CC"), raw(arg.dd, "DD")
    if (arg.hh and not zh) or (arg.cc and not zc) or (arg.dd and not zd): raise SystemExit("zip file not found")
    os.chdir(here); os.makedirs("results", exist_ok=True); CSV = fetch("pfm_series_metadata.csv")   # results/ and data/ sit next to this file
    print("HH source:", "raw" if zh else "GIF", "| CC source:", "raw" if zc else "GIF", "| DD source:", "raw" if zd else "GIF", flush=True)
    cc, hh, rep = load_gif("CC", fetch("PZT_CC_series.gif"), CSV), load_gif("HH", fetch("PZT_HH_series.gif"), CSV), None
    if zc: cc = orient_like(load_ibw("CC", zc, CSV), cc["h"][0])
    dd = load_gif("DD", fetch("PZT_DD_series.gif"), CSV)
    if zd: dd = orient_like(load_ibw("DD", zd, CSV), dd["h"][0])
    if zh: ref = hh["h"][0]; hh, rep = (orient_like(load_ibw("HH", zh, CSV, q), ref) for q in ("Retrace", "Trace"))
    print("[1/6] CC artifact check", flush=True); cc_check(cc)
    print("[2/6] kinetics", flush=True); kinetics(hh); robustness(hh, rep)
    print("[3/6] pinning", flush=True); pinning(hh)
    print("[4/6] forecasts", flush=True); forecast(bin2(hh) if zh else hh)
    print("[5/6] CC and DD wall motion", flush=True); other_series(cc, dd)
    print("[6/6] follow-up checks", flush=True); checks(hh, cc, dd)
    print("Done. See results/")
