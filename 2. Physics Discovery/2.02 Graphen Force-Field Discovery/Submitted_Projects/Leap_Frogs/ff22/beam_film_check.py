"""Beam-driven MD started from the movie's first frame (film_start.py, 4 repeats on Curta, beam_film/) against the same
region of the movie. Simulation: per Si and frame the XY move to the nearest Si of the next frame (sheet drift removed,
as in beam_md_check.py), split into embedded 3-fold Si (3 neighbours within 2.0 A, >= 10 atoms within 3.2 A) and the
rest (hole edges). Movie: the same quantities from the registered finder coordinates (track.npz) for Si inside the
region the start cell was taken from (film_start_map.npz). Also the number of Si and of atoms per frame.
Intervals: Wilson (Si-frames taken as independent) and a cluster bootstrap that resamples whole Si tracks (a track =
one Si followed from frame to frame by nearest-Si linking within 2.9 A), which allows for the correlation along a track.
RUN=edge: the runs with impacts on hole-edge C (beam_md_v2_film_edge_s*); NF=<n>: only the first n frames of
simulation and movie (the edge runs have 25).
-> beam_film_check.json (beam_film_edge_check.json, beam_film_check_nf<n>.json)"""
import os, glob, json, numpy as np
RUN, NF = os.environ.get("RUN", ""), int(os.environ.get("NF", 0))
PAT = "beam_film/beam_md_v2_film_edge_s*.extxyz" if RUN == "edge" else "beam_film/beam_md_v2_film_s*.extxyz"
OUT = "beam_film_edge_check.json" if RUN == "edge" else f"beam_film_check_nf{NF}.json" if NF else "beam_film_check.json"
from ase.io import read
from scipy.spatial import cKDTree

rng = np.random.default_rng(0)
def rates(rec):  # rec: rows (track id, move)
    rec = np.asarray(rec, float).reshape(-1, 2); d = rec[:, 1]; n = len(d)
    if n == 0: return dict(n=0)
    k = int(((d > 1.1) & (d <= 2.9)).sum()); z = 1.96; p = k / n  # Wilson 95 % interval for the clear-jump rate
    c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    ids = np.unique(rec[:, 0]); per = np.array([[(rec[:, 0] == i).sum(), ((rec[:, 0] == i) & (d > 1.1) & (d <= 2.9)).sum(), ((rec[:, 0] == i) & (d > 2.9)).sum()] for i in ids])
    bs = per[rng.integers(0, len(ids), (4000, len(ids)))].sum(1); bj, bl = bs[:, 1] / bs[:, 0], bs[:, 2] / bs[:, 0]
    return dict(n=n, tracks=len(ids), jump_1p1_2p9=p, jump_ci95_wilson=[float(c - h), float(c + h)], jump_ci95_tracks=np.percentile(bj, [2.5, 97.5]).tolist(),
                lost_gt_2p9=float((d > 2.9).mean()), lost_ci95_tracks=np.percentile(bl, [2.5, 97.5]).tolist(), move_0p5_1p1=float(((d > .5) & (d <= 1.1)).mean()))

def mic(dv, cell): return dv - cell * np.round(dv / cell)
import itertools; tid = itertools.count()
sim = dict(all=[], emb=[], rest=[]); per = {}; nsi = []; nat = []
for fx in sorted(glob.glob(PAT)):
    fr = read(fx, ":"); fr = fr[:NF + 1] if NF else fr; seed = json.load(open(fx.replace(".extxyz", ".json")))["seed"]; mine = []
    nsi.append([int((np.array(a.get_chemical_symbols()) == "Si").sum()) for a in fr]); nat.append([len(a) for a in fr])
    ids = None
    for a, b in zip(fr[:-1], fr[1:]):
        cell = a.cell.diagonal()[:2]; sa, sb = (np.array(x.get_chemical_symbols()) for x in (a, b)); pa, pb = a.positions[:, :2], b.positions[:, :2]
        drift = np.median([(lambda d: d[np.argmin(np.hypot(*d.T))])(mic(pb - p, cell)) for p in pa[::7]], 0)
        if ids is None: ids = [next(tid) for _ in range((sa == "Si").sum())]
        nid = [None] * int((sb == "Si").sum())
        for n, s in enumerate(np.where(sa == "Si")[0]):
            d = np.hypot(*mic(pb[sb == "Si"] - pa[s] - drift, cell).T); r = d.min() if len(d) else 9.9
            da = np.hypot(*mic(pa - pa[s], cell).T); emb = ((da < 2.0).sum() - 1 == 3) and ((da < 3.2).sum() >= 10)
            sim["all"].append((ids[n], r)); sim["emb" if emb else "rest"].append((ids[n], r)); mine.append((ids[n], r))
            if r <= 2.9 and nid[int(np.argmin(d))] is None: nid[int(np.argmin(d))] = ids[n]
        ids = [i if i is not None else next(tid) for i in nid]
    per[f"repeat {seed}"] = rates(mine)

T = np.load("track.npz", allow_pickle=True); R, cls = T["R"], T["cls"]; mp = np.load("film_start_map.npz")
gt = cKDTree(np.stack([mp["row_A"], mp["col_A"]], -1).reshape(-1, 2)); inreg = lambda p: gt.query(p)[0] < 0.3
film = dict(all=[], emb=[], rest=[]); fsi = []; fat = []; ids = None
NT = min(len(R), NF + 1) if NF else len(R)
for t in range(NT):
    X = R[t].astype(float); si = X[cls[t] == 1]; reg = inreg(si) if len(si) else np.zeros(0, bool); fsi.append(int(reg.sum())); fat.append(int(inreg(X).sum()))
    if ids is None: ids = [next(tid) for _ in si]
    if t + 1 == NT: break
    nx = R[t + 1].astype(float)[cls[t + 1] == 1]; nid = [None] * len(nx)
    for n, p in enumerate(si):
        d = np.hypot(*(nx - p).T); r = d.min() if len(nx) else 9.9
        if r <= 2.9 and nid[int(np.argmin(d))] is None: nid[int(np.argmin(d))] = ids[n]
        if not reg[n]: continue
        da = np.hypot(*(X - p).T); emb = ((da < 2.0).sum() - 1 == 3) and ((da < 3.2).sum() >= 10)
        film["all"].append((ids[n], r)); film["emb" if emb else "rest"].append((ids[n], r))
    ids = [i if i is not None else next(tid) for i in nid]
nfr = min(len(x) for x in nat); frames_per_run = [len(x) - 1 for x in nat]
lost_pf = [float((x[0] - x[-1]) / (len(x) - 1)) for x in nat]  # atoms lost per frame, per run
nsi, nat = np.array([x[:nfr] for x in nsi]), np.array([x[:nfr] for x in nat])
fl = np.polyfit(np.arange(NT), fat, 1)[0]  # movie: slope of the found atoms in the region, per frame
out = dict(simulation=dict(all_si=rates(sim["all"]), embedded_3fold=rates(sim["emb"]), hole_edge_and_other=rates(sim["rest"]), per_repeat=per,
                           n_si_start_end=[float(nsi[:, 0].mean()), float(nsi[:, -1].mean())], n_atoms_start_end=[float(nat[:, 0].mean()), float(nat[:, -1].mean())],
                           frames_per_repeat=frames_per_run, atoms_lost_per_frame_per_repeat=lost_pf, atoms_lost_per_frame=float(np.mean(lost_pf)),
                           n_atoms_per_frame_mean=nat.mean(0).round(1).tolist()),
           movie_same_region=dict(all_si=rates(film["all"]), embedded_3fold=rates(film["emb"]), hole_edge_and_other=rates(film["rest"]),
                                  n_si_per_frame=fsi, n_found_atoms_first5_last5=[float(np.mean(fat[:5])), float(np.mean(fat[-5:]))], n_found_atoms_per_frame=fat,
                                  atoms_lost_per_frame_fit=float(-fl)),
           movie_whole_field_3fold=dict(jump_1p1_2p9=0.151, lost_gt_2p9=0.042))
json.dump(out, open(OUT, "w"), indent=1)
rd = lambda x: {k: (round(v, 3) if isinstance(v, float) else [round(u, 3) for u in v] if isinstance(v, list) and len(v) < 4 else v) for k, v in x.items()}
for k in ("all_si", "embedded_3fold", "hole_edge_and_other"): print("sim  ", k, rd(out["simulation"][k]))
for k, v in per.items(): print("sim  ", k, rd(v))
print("sim   Si start/end", out["simulation"]["n_si_start_end"], "atoms", out["simulation"]["n_atoms_start_end"], "frames", frames_per_run,
      "atoms lost per frame", np.round(lost_pf, 2).tolist(), "mean", round(float(np.mean(lost_pf)), 2))
print("movie atoms lost per frame (fit)", round(float(-fl), 2), "found atoms", fat)
for k in ("all_si", "embedded_3fold", "hole_edge_and_other"): print("movie", k, rd(out["movie_same_region"][k]))
print("movie Si per frame", fsi, "found atoms first/last 5 frames", out["movie_same_region"]["n_found_atoms_first5_last5"])
