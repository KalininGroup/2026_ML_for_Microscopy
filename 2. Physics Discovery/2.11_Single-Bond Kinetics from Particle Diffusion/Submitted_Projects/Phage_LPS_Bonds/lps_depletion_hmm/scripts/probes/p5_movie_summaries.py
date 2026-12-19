"""Planning probe P5 (15 Dec 2026): model-free per-movie summaries of data/ (noise from the lag-1
covariance, gap probability, landings, mobility range, censoring).

Run: scripts/py scripts/probes/p5_movie_summaries.py
"""
import numpy as np, pandas as pd, bondkin as b
rows = []
mv = b.load_movies("data")
for _, m in mv.iterrows():
    t = b.load_tracks("data", m.movie_id); dt = m.dt_s; nf = int(m.n_frames)
    tid = t.track_id.to_numpy(); fr = t.frame.to_numpy(); x = t.x_um.to_numpy(); y = t.y_um.to_numpy()
    same = tid[1:] == tid[:-1]; df = fr[1:] - fr[:-1]; cons = same & (df == 1)
    dx = x[1:] - x[:-1]; dy = y[1:] - y[:-1]
    pair = cons[:-1] & cons[1:]
    c1 = 0.5 * ((dx[:-1][pair] * dx[1:][pair]).mean() + (dy[:-1][pair] * dy[1:][pair]).mean())
    v = 0.5 * ((dx[cons]**2).mean() + (dy[cons]**2).mean())
    se = v / np.sqrt(2 * pair.sum())
    g = t.groupby("track_id", sort=False); first = g.frame.min().to_numpy(); last = g.frame.max().to_numpy(); n = g.size().to_numpy()
    starts = np.r_[0, np.cumsum(n)[:-1]]
    r2 = dx**2 + dy**2
    ok1 = (fr[starts + 1] - fr[starts] == 1)
    D_first = np.mean(r2[starts[ok1]] / (4 * dt))
    # windowed D (20 consecutive steps) relative to first-step D: low percentile = slowest state reached
    w = 20
    cs = np.cumsum(np.r_[0, np.where(cons, r2, 0.0)]); cc = np.cumsum(np.r_[0, cons.astype(int)]); full = (cc[w:] - cc[:-w]) == w; win = ((cs[w:] - cs[:-w]) / (4 * dt * w))[full]
    tl = first * dt
    rows.append(dict(cond=m.condition_id, movie=m.movie_id, dt=dt, lf=m.label_fraction, n_tr=m.n_tracks, land_all=m.n_tracks / m.label_fraction,
                     pos=len(t), cens=np.mean(last >= nf - 1), p_miss=1 - cons.sum() / same.sum() if same.sum() else np.nan,
                     sig2=-c1, sig2_se=se, D_first=D_first, Dmin_ratio=np.quantile(win, 0.02) / D_first, Dmed_ratio=np.median(win) / D_first,
                     land_ratio=(np.sum(tl >= 2400) + .5) / (np.sum(tl < 1200) + .5), med_len_s=np.median(n) * dt))
d = pd.DataFrame(rows)
cond = b.load_conditions()
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200); pd.set_option("display.float_format", lambda v: f"{v:.4g}")
print(d.sort_values(["cond", "movie"]).to_string(index=False))
a = d.groupby("cond").agg(land_all=("land_all", "mean"), cens=("cens", "mean"), p_miss_min=("p_miss", "min"), p_miss_max=("p_miss", "max"), sig2=("sig2", "mean"),
                          D_first_min=("D_first", "min"), D_first_max=("D_first", "max"), Dmin_ratio=("Dmin_ratio", "mean"), Dmed_ratio=("Dmed_ratio", "mean"),
                          land_ratio=("land_ratio", "mean"), med_len_s=("med_len_s", "mean"))
print(a.join(cond[["particle", "max_multivalency", "rel_particle_conc", "rel_lps_conc", "dt_s", "noise"]]).to_string())
