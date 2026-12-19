"""Practice series with known answers, made with TEM-view. python make_cases.py N SEED -> outputs/1.10/kit<SEED>
Defocus, dose rates, counts and voltages cover about the ranges seen in the 30 LABELLED series of the challenge; damaged protein goes further (3.5 against 2.7
electrons per A2 and second; the unlabelled series reach 4.0) and has the same empty gap in dose to the undamaged one (in the first version protein was made at
-800 to -2000 nm and without dose: the labelled series are at about -30 to -120 nm, and every series receives its real dose).
Sizes of the steps, drifts and defects are our own choice, from hardly visible to large: the organisers do not publish theirs."""
import csv, pathlib, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, "../../ext/TEM-view-hackathon-2026/kit")
O = pathlib.Path("../../outputs/1.10") / f"kit{sys.argv[2]}"; FOV = dict(au=20, si=20, sto=20, mof=20, bio=40, gr=6)
def one(a):
    try: return make(a)
    except Exception as e: return f"{a}: {type(e).__name__} {e}"[:300]


def make(a):
    k, seed = a; import temview_kit as tk
    r = np.random.default_rng([seed, k]); origin = ("sample", "instrument", "beam")[k % 3]; lu = lambda lo, hi: float(np.exp(r.uniform(np.log(lo), np.log(hi))))
    sp = ("gr", "bio", "mof")[k // 3 % 3] if origin == "beam" else ("gr", "bio", "sto", "si", "au")[k // 3 % 5]; hurt = origin == "beam"
    kV = {"gr": 200 if hurt else 80, "bio": 300, "mof": 300}.get(sp, 200); m = tk.connect(); pix = FOV[sp] * 10 / 224
    df = r.uniform(-8, -1) if sp == "gr" else r.uniform(-120, -25)
    if r.random() < .3: m.set(specimen="bio")                                            # the cold holder stays in: its drift settles during the series
    m.set(mode="tem", specimen=sp, kV=kV, fov_nm=FOV[sp], defocus_nm=df, corrector=sp == "gr", realistic=False); m.fresh_specimen(); m.step(int(r.integers(1, 60))); m.fresh_specimen()
    rate = {"gr": r.uniform(2400, 5000) if hurt else r.uniform(200, 650), "bio": r.uniform(1.4, 3.5) if hurt else r.uniform(.2, .95), "mof": r.uniform(.3, .55)}.get(sp) or lu(3.5, 185)
    n = {"gr": r.uniform(12000, 30000), "bio": r.uniform(4000, 9500)}.get(sp) or lu(500, 2800)
    m.set(dose=2 * rate)  # TEM-view accumulates half of its `dose` setting per second
    kind, at, size = "", int(r.integers(1, 5)), 0.
    if origin == "instrument": kind = str(r.choice(["focus", "focus", "astigmatism", "astigmatism", "drift", "hot", "column"]))
    px = np.zeros((5, 2)); px[1:] = np.cumsum(r.uniform(-9, 9, (4, 2)), 0); st = px * pix / 10; F = []; v = r.uniform(.15, .6); an = r.uniform(0, 2 * np.pi)
    hot = r.integers(0, 112, (int(r.integers(8, 25)), 2)); hv = r.uniform(4, 8); col, cg = int(r.integers(8, 104)), r.uniform(1.4, 2)
    if kind in ("focus", "astigmatism"): size = lu(2, 12) if sp == "gr" else lu(10, 60)
    for i in range(5):
        if i:
            d = st[i] - st[i - 1]
            if kind == "drift": d = d + v * np.array([np.cos(an), np.sin(an)])
            m.move(float(d[0]), float(d[1])); m.step(38)
        if i == at and kind == "focus": m.set(defocus_nm=df + r.choice([-1, 1]) * size)
        if i == at and kind == "astigmatism": m.aberrations(A1=(size, r.uniform(0, 180)))
        a = m.acquire(2).image.astype(float)[56:168, 56:168].copy(); a = a / a.mean() * n
        if i >= at and kind == "hot": a[hot[:, 0], hot[:, 1]] *= hv
        if i >= at and kind == "column": a[:, col] *= cg
        F.append(r.poisson(np.maximum(a, 0)))
    np.savez_compressed(O / f"m{k:03d}.npz", frames=np.array(F), stage_nm=np.round(st + np.r_[[[0, 0]], r.normal(0, .02, (4, 2))], 3)); m.close()
    return dict(case=f"m{k:03d}", split="test", specimen=sp, kV=kV, pixel_A=round(pix, 4), origin=origin, kind=f"{kind} {size:.0f} after {at}" if kind else "", rate=round(rate, 3))
if __name__ == "__main__":
    O.mkdir(exist_ok=True, parents=True); n, seed = int(sys.argv[1]), int(sys.argv[2])
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 3) as p: rows = p.map(one, [(k, seed) for k in range(n)], chunksize=1)
    bad = [q for q in rows if isinstance(q, str)]; print(len(bad), "failed", bad[:4]); rows = [q for q in rows if not isinstance(q, str)]
    w = csv.DictWriter(open(O / "truth.csv", "w", newline=""), list(rows[0])); w.writeheader(); w.writerows(rows)
