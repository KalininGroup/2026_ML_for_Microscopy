"""Threshold spread from 300 K lattice configurations (md_threshold.py SNAP=0..7, RES=0.1; curta/tasks_spread.txt):
per kick direction, the mean and sd of the bracket midpoints over 8 snapshots, against the 0 K threshold of the same
direction. The sd is the s_E that kv60_spread.py needs (a Gaussian spread of every threshold). -> md_spread.json"""
import glob, json, re, numpy as np
rows = {}
PRE = __import__("os").environ.get("PRE", "")  # "ft2_" for fine-tune v2
for f in sorted(glob.glob(f"curta_out/md_thr_{PRE}si_nb_*_s*_T300K.json")):
    r = json.load(open(f)); lo, hi = r["threshold"]
    key = re.sub(r"_s\d+_T300K\.json$", "", f.split("/")[-1].replace("md_thr_", ""))
    rows.setdefault(key, []).append(dict(snap=int(re.search(r"_s(\d+)_", f).group(1)), lo=lo, hi=hi, mid=None if hi is None else 0.5 * (lo + hi)))
out = {}
for key, rs in rows.items():
    zero = json.load(open(f"curta_out/md_thr_{key}.json"))["threshold"]; z0 = zero[0] if zero[1] is None else 0.5 * (zero[0] + zero[1])  # inactive: lower bound
    m = np.array([x["mid"] for x in rs if x["mid"] is not None])
    out[key] = dict(n=len(m), mean=float(m.mean()), sd=float(m.std(ddof=1)) if len(m) > 1 else None, min=float(m.min()), max=float(m.max()),
                    zero_K=z0, shift=float(m.mean() - z0), runs=sorted(rs, key=lambda x: x["snap"]))
    print(f"{key:18s} n={len(m)}  0 K {z0:6.2f}  300 K snapshots: mean {m.mean():6.2f}  sd {out[key]['sd'] or 0:5.2f}  "
          f"range {m.min():.2f}-{m.max():.2f} eV")
sds = [v["sd"] for v in out.values() if v["sd"] is not None]
if sds: print(f"pooled sd over directions: {np.sqrt(np.mean(np.square(sds))):.2f} eV")
json.dump(dict(directions=out, pooled_sd=float(np.sqrt(np.mean(np.square(sds)))) if sds else None), open(f"md_spread{"_" + PRE.strip("_") if PRE else ""}.json", "w"), indent=1)
