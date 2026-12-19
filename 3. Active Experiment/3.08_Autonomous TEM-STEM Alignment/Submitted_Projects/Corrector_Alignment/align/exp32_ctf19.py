"""exp32: our Thon-ring fit (thon.py) on challenge 1.9 part A, against TEM-view's reference fitter.

1.9 has no public truth, so we first make our own cases on the twin with the same settings (200 kV, Cs 1.2 mm,
20 nm field, 224 px, gold on carbon, defocus -150 to -20 nm, A1 0-40 nm) and Poisson noise at the same doses,
and score both fitters with the organizers' case_score. Then both fitters run on the 60 real cases.
usage: python align/exp32_ctf19.py N_VAL
"""
import csv, importlib.util, math, sys, time
sys.path.insert(0, "vendor/TEM-view-hackathon-2026/kit"); sys.path.insert(0, "align")
import numpy as np, temview_kit as tk
from thon import Series

C = "vendor/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth"
spec = importlib.util.spec_from_file_location("sa", f"{C}/score_analysis.py")
sa = importlib.util.module_from_spec(spec); spec.loader.exec_module(sa)
LAM, CS = 0.025079, 1.2e7  # Å


def ours(im, px):
    s = Series(LAM, CS)
    s.add(im, px, 0.0)
    df, ax, ay, w, c = s.fit(-2200.0, 100.0, astig_max=450.0)
    return {"defocus_nm": df / 10, "astigmatism_nm": math.hypot(ax, ay) / 10,
            "astigmatism_deg": math.degrees(math.atan2(ay, ax)) / 2 % 180}


def ref(m, im, px):
    r = m.fit_ctf_image(im.astype(np.float32), px, 200, 1.2)
    return {k: r[k] for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")}


def score(p, t):
    return sa.case_score({k: str(v) for k, v in p.items()}, {k: str(v) for k, v in t.items()})


n_val = int(sys.argv[1])
m = tk.connect()
m.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, dose=400)
rng = np.random.default_rng(32)
DOSES = (50, 200, 1000, 0)  # 0 = noise-free
rows = []
for i in range(n_val):
    t = {"defocus_nm": rng.uniform(-150, -20), "astigmatism_nm": rng.uniform(0, 40), "astigmatism_deg": rng.uniform(0, 180)}
    dose = DOSES[i % 4]
    m.move(*rng.uniform(-300, 300, 2))
    m.set(defocus_nm=round(t["defocus_nm"], 1))
    m.aberrations(A1=(t["astigmatism_nm"], t["astigmatism_deg"]))
    a = m.acquire()
    im, px = np.asarray(a.image, float), a.calibration["pixel_A"]
    if dose:
        im = rng.poisson(np.clip(im, 0, None) / im.mean() * dose).astype(float)
    t["defocus_nm"] = m.state()["defocus_nm"]
    t0 = time.time(); po = ours(im, px); dt = time.time() - t0
    pr = ref(m, im, px)
    so, sr = score(po, t), score(pr, t)
    rows.append((dose, so, sr, po["defocus_nm"] - t["defocus_nm"], pr["defocus_nm"] - t["defocus_nm"], t["defocus_nm"], t["astigmatism_nm"]))
    print(f"val {i:2d} dose {dose:4d} df {t['defocus_nm']:7.1f} A1 {t['astigmatism_nm']:4.1f}  "
          f"ours {so:5.1f} (ddf {rows[-1][3]:+5.1f}, A1 {po['astigmatism_nm']:4.1f}, {dt:.0f}s)  "
          f"ref {sr:5.1f} (ddf {rows[-1][4]:+5.1f}, A1 {pr['astigmatism_nm']:4.1f})", flush=True)
r = np.array(rows)
for d in DOSES:
    k = r[:, 0] == d
    print(f"dose {d:4d}: ours {r[k,1].mean():5.1f}  ref {r[k,2].mean():5.1f}  "
          f"mean ddf ours {r[k,3].mean():+.2f} ref {r[k,4].mean():+.2f}  n {k.sum()}")
print(f"ALL: ours {r[:,1].mean():.1f}  ref {r[:,2].mean():.1f}")
np.save("align/results/exp32_val.npy", r)

out = []
for c in csv.DictReader(open(f"{C}/data/cases.csv")):
    if c["part"] != "ctf":
        continue
    im = np.load(f"{C}/data/{c['file']}")["image"].astype(float)
    px = float(c["pixel_A"])
    po, pr = ours(im, px), ref(m, im, px)
    out.append({"case": c["case"], **po, "ref_df": pr["defocus_nm"], "ref_a1": pr["astigmatism_nm"], "ref_deg": pr["astigmatism_deg"],
                "dose": c["counts_per_px"]})
    print(f"{c['case']} dose {c['counts_per_px']:>6}  ours df {po['defocus_nm']:7.1f} A1 {po['astigmatism_nm']:4.1f} @{po['astigmatism_deg']:5.1f}  "
          f"ref df {pr['defocus_nm']:7.1f} A1 {pr['astigmatism_nm']:4.1f} @{pr['astigmatism_deg']:5.1f}", flush=True)
with open("align/results/exp32_ctf_cases.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
