"""Self-scoring harness for C3 part A. Generates CTF images with known truth from the simulator (our own seeds),
fits them with a given fitter, and scores with the organisers' formula (copied from score_analysis.py).

    python shared/ctf_selfscore.py gen --n 15 --seed 1      # cache images to cache/ctf_selfscore/
    python shared/ctf_selfscore.py score [--fitter kit]     # score fitter on cached images, per dose
"""
import argparse, csv, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache", "ctf_selfscore")
DOSES = {"50": 50, "200": 200, "1000": 1000, "noise-free": None}


def g(e, t):
    return math.exp(-((e / t) ** 2))


def case_score(p, t):  # identical to challenge scorer
    s = g(p["defocus_nm"] - t["defocus_nm"], 5) * g(p["astigmatism_nm"] - t["astigmatism_nm"], 3)
    w = min(1.0, t["astigmatism_nm"] / 3)
    d = abs((p["astigmatism_deg"] - t["astigmatism_deg"] + 90) % 180 - 90)
    return 100 * s * ((1 - w) + w * g(d, 10))


def gen(n, seed):
    import temview_kit as tk
    tem = tk.connect()
    os.makedirs(CACHE, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for dose_name, dose in DOSES.items():
        for i in range(n):
            df = float(rng.uniform(-150, -20)); a = float(rng.uniform(0, 40)); ang = float(rng.uniform(0, 180))
            tem.set(mode="tem", specimen="au", kV=200, corrector=False,defocus_nm=df, fov_nm=20,
                    **({"dose": dose} if dose else {"dose": 1e7}))
            tem.aberrations(A1=(a, ang))
            img = np.asarray(tem.acquire().image, dtype=np.float32)
            f = f"{dose_name}_{seed}_{i}.npy"
            np.save(os.path.join(CACHE, f), img)
            rows.append(dict(file=f, dose=dose_name, defocus_nm=df, astigmatism_nm=a, astigmatism_deg=ang,
                             pixel_A=200.0 / img.shape[1]))  # fov 20 nm = 200 A
            print(rows[-1], img.shape, flush=True)
    with open(os.path.join(CACHE, f"truth_{seed}.json"), "w") as fh:
        json.dump(rows, fh)


def fit_kit(tem, img, pixA):
    r = tem.fit_ctf_image(img, pixA, 200, 1.2)
    return dict(defocus_nm=r["defocus_nm"], astigmatism_nm=r["astigmatism_nm"], astigmatism_deg=r["astigmatism_deg"])


def score(fitter="kit"):
    import glob, collections
    import temview_kit as tk
    tem = tk.connect()
    by = collections.defaultdict(list)
    for tf in sorted(glob.glob(os.path.join(CACHE, "truth_[1-9]*.json"))):  # seed 0 = smoke test, ignored
        for t in json.load(open(tf)):
            img = np.load(os.path.join(CACHE, t["file"]))
            p = fit_kit(tem, img, t["pixel_A"])
            s = case_score(p, t)
            by[t["dose"]].append(s)
            print(t["file"], {k: round(v, 1) for k, v in p.items()}, "truth",
                  [round(t[k], 1) for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")], round(s, 1), flush=True)
    res = {k: round(float(np.mean(v)), 1) for k, v in by.items()}
    res["mean"] = round(float(np.mean([np.mean(v) for v in by.values()])), 1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "score"])
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fitter", default="kit")
    a = ap.parse_args()
    gen(a.n, a.seed) if a.cmd == "gen" else score(a.fitter)
