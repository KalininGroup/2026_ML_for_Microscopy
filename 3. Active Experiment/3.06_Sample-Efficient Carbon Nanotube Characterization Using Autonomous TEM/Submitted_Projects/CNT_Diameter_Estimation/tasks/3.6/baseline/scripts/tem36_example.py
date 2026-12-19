"""3.6 baseline: run the tem_sim README example, the tem_cnt_data README example, and trivial score.py baselines."""
import pathlib, re, time, tomllib, sys
import numpy as np
import temtwin
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "tem_cnt_data", ROOT / "out"

def save(frame, name):
    d = frame.data.astype(float)
    lo, hi = np.percentile(d, [1, 99])
    Image.fromarray((np.clip((d - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)).save(OUT / name)

# 1. tem_sim README / demo.ipynb example
t0 = time.perf_counter()
scope, truth = temtwin.open("cnt-mix", seed=1, n=512)
print(f"[sim] open cnt-mix n=512: {time.perf_counter()-t0:.2f} s wall; specimens={scope.specimens()}")
scope.set({"mag": 2.5e3, "obj.focus": -2e-5, "c2": 23.2})
t0 = time.perf_counter(); f = scope.acquire(0.5); w = time.perf_counter() - t0
print(f"[sim] acquire: shape={f.data.shape} dx={f.dx*1e9:.1f} nm/px mean={f.data.mean():.0f} e/px instrument t={scope.t:.1f} s wall={w:.2f} s")
save(f, "tem36_cntmix_2500x.png")
o = truth.obs(); c = np.array([o["obs.view_x"], o["obs.view_y"]]); h = f.dx * len(f.data) / 2
tubes = truth.tubes(*(c - h), *(c + h))
print(f"[sim] truth.tubes in view: {len(tubes)} segments; keys={sorted(tubes[0].keys())}")
print(f"[sim] CONTROLS={len(temtwin.CONTROLS)} CONSOLE={len(temtwin.CONSOLE)} FAULTS={len(temtwin.FAULTS)}")
print("[sim] console keys:", sorted(scope.console().keys()))

# 2. tem_cnt_data README example
t0 = time.perf_counter()
scope, truth = temtwin.open("train-S1", samples=[(DATA / "train/S1.toml").read_text()])
scope.set("mag", 5000)
img = scope.acquire()
print(f"[data] train-S1 mag 5000: shape={img.data.shape} dx={img.dx*1e9:.2f} nm/px mean={img.data.mean():.1f} e/px t={scope.t:.2f} s wall={time.perf_counter()-t0:.2f} s")
save(img, "tem36_trainS1_5000x.png")
t0 = time.perf_counter()
scope.set({"mag": 1e5}); img = scope.acquire(4.0)
print(f"[data] train-S1 mag 1e5, 4 s exposure: dx={img.dx*1e9:.3f} nm/px field={img.dx*len(img.data)*1e9:.0f} nm mean={img.data.mean():.0f} e/px t={scope.t:.2f} s wall={time.perf_counter()-t0:.2f} s")
save(img, "tem36_trainS1_100kx.png")

# 3. dataset summary
for split in ("train", "eval"):
    files = sorted((DATA / split).glob("*.toml"), key=lambda p: int(p.stem[1:]))
    nk, med, walls, cat = [], [], [], []
    for p in files:
        txt = p.read_text(); d = tomllib.loads(txt)
        kinds = [k for cc in d["cnt"] for k in cc["kind"]]
        nk.append(len(kinds)); med += [k["d"][0] for k in kinds]; walls += [k["walls"][1] for k in kinds]
        cat.append(float(re.search(r"catalyst_nm = ([\d.]+)", txt).group(1)))
    print(f"[data] {split}: {len(files)} samples; kinds/sample {min(nk)}-{max(nk)}; median outer d {min(med):.2f}-{max(med):.2f} nm; max walls {max(walls)}; catalyst_nm {min(cat):.2f}-{max(cat):.2f}")

# 4. trivial baselines for score.py (uses only the reactor-log first line, which the agent may read)
est_const, est_cat = {}, {}
for p in (DATA / "eval").glob("*.toml"):
    cat = float(re.search(r"catalyst_nm = ([\d.]+)", p.read_text()).group(1))
    est_const[p.stem] = [2.0]; est_cat[p.stem] = [cat]
np.savez(OUT / "est_const2nm.npz", **est_const); np.savez(OUT / "est_catalyst.npz", **est_cat)
