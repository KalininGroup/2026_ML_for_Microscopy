"""Twin-vs-release checks: input statistics used by the generator (label-free), the apoferritin F2->F3 jump in
contrast and in spectral tilt, and (if twin movies exist) the organizer baseline's confusion on the twin.

    python forensics/fidelity.py outputs [--stats-only]
"""
import csv, json, sys, importlib.util
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from paths import DATA, KIT_REPO, TWIN, STATS, jsonl
from scoring import score, LAB

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
cases = list(csv.DictReader(open(DATA / "cases.csv")))
lab = {r["case"]: r["origin"] for r in csv.DictReader(open(DATA / "dev_labels.csv"))}

def contrast(f):
    m = f.mean((1, 2)); return np.sqrt(np.maximum(f.var((1, 2)) - m, 0)) / m

# 1. label-free input statistics (what generate.py reads from real_input_stats.json)
stats = {}
for c in cases:
    d = np.load(DATA / c["file"]); f = d["frames"].astype(float)
    o = stats.setdefault(c["specimen"], {"contrast": [], "step": [], "dose": [], "kV": []})
    o["contrast"].append(round(float(contrast(f[:1])[0]), 5)); o["step"].extend(np.abs(np.diff(d["stage_nm"], axis=0)).ravel().round(4).tolist())
    o["dose"].append(float(c["dose_e_per_A2_per_s"])); o["kV"].append(int(c["kV"]))
shipped = json.load(open(STATS))
same = all(np.allclose(stats[k]["contrast"], shipped[k]["contrast"], atol=1e-4) for k in stats)
res = {"input_contrast_stats_match_shipped": bool(same)}

# 2. apoferritin jump: contrast ratio and signed spectral tilt change F2->F3 (engine bands 0.10-0.20 vs 0.40-0.50 c/px)
def bands(f):
    n = f.shape[-1]; fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij"); r = np.hypot(fx, fy)
    m = f.mean((1, 2), keepdims=True); g = f / m - 1; var = 1 / m[:, 0, 0]
    S = np.abs(np.fft.fft2(g)) ** 2 / n ** 2
    L = np.maximum(S[:, (r >= .1) & (r < .2)].mean(1) - var, .01 * var); H = np.maximum(S[:, (r >= .4) & (r < .5)].mean(1) - var, .01 * var)
    return np.log(H), np.log(H / L)
rel = []
for c in cases:
    if c["specimen"] != "bio": continue
    f = np.load(DATA / c["file"])["frames"].astype(float); con = contrast(f); lh, tl = bands(f)
    rel.append(dict(case=c["case"], label=lab.get(c["case"], ""), contrast_F3_over_F2=round(float(con[2] / con[1]), 3),
                    dlogH_F2F3=round(float(lh[2] - lh[1]), 3), dtilt_F2F3=round(float(tl[2] - tl[1]), 3)))
res["released_bio"] = dict(n=len(rel), jump_1p3_to_1p55=sum(1.3 <= r["contrast_F3_over_F2"] <= 1.55 for r in rel),
                           median_dlogH=float(np.median([r["dlogH_F2F3"] for r in rel])), median_dtilt=float(np.median([r["dtilt_F2F3"] for r in rel])),
                           positive_dtilt=sum(r["dtilt_F2F3"] > 0 for r in rel), cases=rel)
tw = [json.loads(l) for l in jsonl(TWIN / "meta_bio.jsonl")]
if (TWIN / tw[0]["file"]).exists():
    dt, dh = [], []
    for m in tw:
        lh, tl = bands(np.load(TWIN / m["file"])["frames"].astype(float)); dh.append(lh[2] - lh[1]); dt.append(tl[2] - tl[1])
    res["twin_bio"] = dict(n=len(tw), median_dlogH=float(np.median(dh)), median_dtilt=float(np.median(dt)), positive_dtilt=int((np.array(dt) > 0).sum()))
print({k: v for k, v in res.items() if k != "released_bio"}, {k: v for k, v in res["released_bio"].items() if k != "cases"})

# 3. organizer baseline on twin movies: full confusion matrix
spec = importlib.util.spec_from_file_location("baseline", KIT_REPO / "challenges/05-sample-instrument-beam/baseline.py")
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
metas = [json.loads(l) for fn in ("meta_nonbio.jsonl", "meta_bio.jsonl") for l in jsonl(TWIN / fn)]
if "--stats-only" not in sys.argv and (TWIN / metas[0]["file"]).exists():
    t, p, s = [], [], []
    for m in metas:
        d = np.load(TWIN / m["file"]); t.append(m["origin"]); s.append(m["specimen"])
        p.append(B.classify(B.features(d["frames"], d["stage_nm"], float(m["pixel_A"]))))
    t, p = np.array(t), np.array(p); kinds = np.array([m["kind"] for m in metas])
    res["baseline_on_twin"] = dict(n=len(t), correct=int((t == p).sum()), score=score(t, p, s),
        confusion={a: {b: int(((t == a) & (p == b)).sum()) for b in LAB} for a in LAB},
        by_kind={k: [int(((t == p) & (kinds == k)).sum()), int((kinds == k).sum())] for k in sorted(set(kinds))})
    print("baseline on twin", res["baseline_on_twin"]["score"], res["baseline_on_twin"]["confusion"])
# baseline on the released development series
bt, bp, bs = [], [], []
for c in cases:
    if c["case"] in lab:
        d = np.load(DATA / c["file"]); bt.append(lab[c["case"]]); bs.append(c["specimen"])
        bp.append(B.classify(B.features(d["frames"], d["stage_nm"], float(c["pixel_A"]))))
res["baseline_on_dev"] = dict(score=score(bt, bp, bs), correct=int(sum(a == b for a, b in zip(bt, bp))),
                              confusion={a: {b: int(sum(x == a and y_ == b for x, y_ in zip(bt, bp))) for b in LAB} for a in LAB})
print("baseline on dev", res["baseline_on_dev"])
old = OUT / "fidelity.json"
if "baseline_on_twin" not in res and old.exists():
    prev = json.load(open(old))
    for k in ("baseline_on_twin", "twin_bio"):
        if k in prev and k not in res:
            res[k] = prev[k]
            res.setdefault("reused_from_previous_run", []).append(k)
json.dump(res, open(OUT / "fidelity.json", "w"), indent=1)
