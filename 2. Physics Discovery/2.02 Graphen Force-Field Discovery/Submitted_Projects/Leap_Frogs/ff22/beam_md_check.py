"""Cross-check of the beam-driven MD runs (beam_md.py, fine-tune v2, 100 kV, 4 seeds; results of the teammate in
beam_md_results/) against the analytic no-fit prediction (kv_nofit.py), which counts every impact above the 0 K kick
threshold as one observed "jump or loss".
For every Si and frame: the logged impacts on its C neighbours (T, theta) -> probability that at least one is above the
v2 threshold map (beam side and azimuth averaged), and what the Si actually did in the simulation: XY move to the
nearest Si of the next frame (sheet drift removed), XY coordination (2.0 A) before and after.
Usage: beam_md_check.py [zip with beam_md_v2_rep2_s<seed>.extxyz/.json]  -> beam_md_check.json"""
import sys, glob, json, zipfile, tempfile, shutil, pickle, numpy as np
from ase.io import read
from ed_angle import load_tab, make_fn
Z = sys.argv[1] if len(sys.argv) > 1 else "beam_md_results/beam_md_small_seeds_1-4.zip"
D = tempfile.mkdtemp(prefix="beamcheck_"); zipfile.ZipFile(Z).extractall(D)
tab = load_tab([f for f in glob.glob("curta_out/md_thr_ft2_si_nb_*.json") if "_T" not in f]); fns = [make_fn(tab, s) for s in (1, -1)]
ph = (np.arange(36) + .5) * 10
def mic(dv, cell):
    dv = dv.copy()
    for i in (0, 1): dv[:, i] -= cell[i] * np.round(dv[:, i] / cell[i])
    return dv
rows = []  # seed, frame, n impacts, P(>= 1 impact above the map threshold), n sputtered neighbours, Si XY move, CN before, CN after, embedded
for fx in sorted(glob.glob(D + "/**/beam_md_*_s*.extxyz", recursive=True)):
    fr = read(fx, ":"); log = json.load(open(fx.replace(".extxyz", ".json"))); seed = log["seed"]
    for f in range(1, len(fr)):
        a, b = fr[f - 1], fr[f]; cell = a.cell.diagonal()[:2]; sa, sb = (np.array(x.get_chemical_symbols()) for x in (a, b))
        pa, pb = a.positions[:, :2], b.positions[:, :2]; sib = np.where(sb == "Si")[0]
        def nearest(p, q): d = mic(q - p, cell); r = np.hypot(*d.T); j = int(np.argmin(r)); return r[j], d[j], j
        drift = np.median([nearest(p, pb)[1] for p in pa[::7]], 0)
        cn = lambda P, p: int((np.hypot(*mic(P - p, cell).T) < 2.0).sum()) - 1
        ev = {}
        for e in log["frames"][f - 1]["events"]: ev.setdefault(e["si"], []).append(e)
        for s in np.where(sa == "Si")[0]:
            r, _, j = nearest(pa[s] + drift, pb[sib]) if len(sib) else (9.9, None, None)
            E = ev.get(int(s), []); pp = [np.mean([[e["T"] > fn(e["theta"], p) for p in ph] for fn in fns]) for e in E]
            rows.append((seed, f, len(E), 1 - np.prod([1 - x for x in pp]) if pp else 0.0, sum(e["sputtered"] for e in E), r,
                         cn(pa, pa[s]), cn(pb, pb[sib[j]]) if j is not None else -1, int((np.hypot(*mic(pa - pa[s], cell).T) < 3.2).sum()) >= 10))
shutil.rmtree(D); A = np.array(rows, float); e3 = A[(A[:, 6] == 3) & (A[:, 8] == 1)]
def stats(x):
    d = x[:, 5]; return dict(n=len(x), jump_gt_1p1=float((d > 1.1).mean()), move_0p5_1p1=float(((d > .5) & (d <= 1.1)).mean()),
                             to_4fold=float((x[:, 7] >= 4).mean()), to_2fold_or_less=float(((x[:, 7] <= 2) & (x[:, 7] >= 0)).mean()),
                             unchanged=float(((d <= .5) & (x[:, 7] == 3)).mean()), p_threshold_event=float(x[:, 3].mean()))
out = dict(all_si=stats(A), embedded_3fold=stats(e3),
           by_impacts={"no impact": stats(e3[e3[:, 2] == 0]), "impacts, all below the map threshold": stats(e3[(e3[:, 2] > 0) & (e3[:, 3] < 0.05)]),
                       "an impact above the map threshold": stats(e3[e3[:, 3] > 0.5]), "a neighbour sputtered": stats(e3[e3[:, 4] > 0])},
           first_half=stats(e3[e3[:, 1] <= 25]), second_half=stats(e3[e3[:, 1] > 25]))
v = np.array(pickle.load(open("si_disp.pkl", "rb"))["3f"])[:, 1]
out["movie_3fold"] = dict(n=len(v), jump_1p1_2p9=float(((v > 1.1) & (v <= 2.9)).mean()), lost=float((v > 2.9).mean()), move_0p5_1p1=float(((v > .5) & (v <= 1.1)).mean()))
for k, s in out.items():
    if k == "by_impacts":
        for kk, ss in s.items(): print("  ", kk, {a: round(b, 3) for a, b in ss.items()})
    else: print(k, {a: round(b, 3) for a, b in s.items()})
json.dump(out, open("beam_md_check.json", "w"), indent=1)
