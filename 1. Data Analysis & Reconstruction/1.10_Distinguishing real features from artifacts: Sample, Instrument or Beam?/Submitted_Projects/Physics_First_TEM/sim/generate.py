"""Digital-twin training data: labelled 5-frame series simulated with TEM-view, shaped like the challenge data.

    python -X utf8 sim/generate.py --out sim_data/v1 --n 2000 --workers 8 --seed 1000

Design (every choice is declared in docs/lab_notebook.md):
- Field of view = 112 px x pixel size (TEM-view's default field for each specimen); TEM-view renders 224 px, we bin 2x2.
- Metadata are drawn per specimen from the *dev* ranges, widened in log space (domain randomisation):
  dose rate x/÷3, counts per pixel x/÷1.5. Graphene kV is 80 or 200 for every class (the image must decide).
- Stage steps are resampled from the pooled per-step vectors of the 90 cases' stage logs (allowed: no labels),
  randomly rotated; the log gets N(0, 0.02 nm) readout error per frame (README).
- Accumulated dose rate = the case's dose rate (TEM-view accumulates S.dose * 0.5 per second, so S.dose = 2 x rate).
- sample / instrument: the beam is blanked between frames (no dose accumulates); beam: the beam stays on for the 2 s.
- instrument subtypes: focus step, astigmatism step, unlogged drift (jump or ramp), detector defect (a column of
  different gain and/or hot pixels fixed in detector coordinates, from an onset frame; our own model, parameters
  set after looking at the two dev defect cases, then widened).
- Each frame is normalised to its own mean and Poisson-sampled at counts_per_px (the dev frames' means equal
  counts_per_px), then clipped to uint16.
- v3 (--version v3): the beam is ON in every class (as on a real microscope) and the label `beam` is decided by
  TEM-view's own damage model: after the series we compare the damaged specimen with a fresh one at the same
  position and optics; the damage visibility (rms change / rms noise of a difference, at the case's counts) must
  be >= DAMAGE_TAU = 0.25 to call it beam. 0.25 is fixed a priori: the whole-image chi2/px excess is vis^2, its
  standard error sqrt(2/N) = 0.0126 for N = 112^2, so vis^2 >= 5 SE <=> vis >= 0.25. Intent classes for gr/bio are
  sample/instrument; a damaging intent-sample becomes beam, a damaging intent-instrument is dropped (mixed cause).
- For label sanity we also store a 'visibility' number: the clean-image change the cause produces at frame 0's
  position, in units of the Poisson noise (beam, focus, astigmatism), or the drift in px.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SPECIMENS = {  # kV options, pixel_A, default defocus nm, base-defocus jitter nm
    "gr": ((80, 200), 0.2679, -4.0, 2.0),
    "bio": ((300,), 1.7857, -1500.0, 300.0),
    "au": ((200,), 0.8929, -4.0, 2.0),
    "si": ((200,), 0.8929, -4.0, 2.0),
    "sto": ((200,), 0.8929, -4.0, 2.0),
    "mof": ((300,), 0.8929, -4.0, 2.0),
}
# v2 domain randomisation of imaging conditions (calibrated on dev frame statistics only: dev crystal contrast 0.3-0.7,
# mof ~0.2, bio ~0.08 vs 0.15-0.3 / 0.025 / 0.04 at TEM-view defaults): thickness log-uniform, defocus uniform.
THICK_NM = {"gr": None, "bio": (30, 200), "au": (15, 150), "si": (15, 150), "sto": (20, 200), "mof": (20, 200)}
DEFOCUS_NM = {"gr": None, "bio": (-3000, -300), "au": (-30, 10), "si": (-30, 10), "sto": (-30, 10), "mof": (-40, 10)}
DEFAULT_THICK_NM = {"gr": 15, "bio": 30, "au": 30, "si": 30, "sto": 30, "mof": 20}  # TEM-view defaults (state())
SPEC_P = {"gr": 0.22, "bio": 0.22, "au": 0.12, "si": 0.12, "sto": 0.12, "mof": 0.20}
CLASSES = {"gr": ("sample", "instrument", "beam"), "bio": ("sample", "instrument", "beam"),
           "au": ("sample", "instrument"), "si": ("sample", "instrument"), "sto": ("sample", "instrument"),
           "mof": ("beam",)}
INSTR = ("focus", "astig", "drift", "detector")
DAMAGE_TAU = 0.25
FOCUS_NM = {"bio": (100, 2000), "default": (1.0, 30.0)}
ASTIG_NM = {"bio": (50, 1000), "default": (1.0, 20.0)}


def dev_ranges():
    from sib.io import dev_cases
    r = {}
    for c in dev_cases():
        k = (c.specimen, int(c.kV))
        lo = r.get(k, (np.inf, -np.inf, np.inf, -np.inf))
        r[k] = (min(lo[0], c.dose_rate), max(lo[1], c.dose_rate), min(lo[2], c.counts_per_px), max(lo[3], c.counts_per_px))
    return r


def step_pool():
    from sib.io import DATA, load_cases
    out = []
    for c in load_cases():
        d = np.load(DATA / c.file)["stage_nm"]
        out.append(np.diff(d, axis=0) * 10 / c.pixel_A)
    return np.concatenate(out)


def logu(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def draw_params(rng, ranges, pool, version="v2"):
    sp = rng.choice(list(SPEC_P), p=list(SPEC_P.values()))
    kVs, pix, df0, dfj = SPECIMENS[sp]
    kV = int(rng.choice(kVs))
    classes = CLASSES[sp]
    if version == "v3" and sp in ("gr", "bio"):
        classes = ("sample", "instrument")  # beam is decided by the simulated damage
    lab = str(rng.choice(classes))
    d0, d1, c0, c1 = ranges[(sp, kV)]
    p = dict(specimen=str(sp), kV=kV, pixel_A=pix, label=lab, frame_interval_s=2.0,
             dose_rate=logu(rng, d0 / 3, d1 * 3), counts_per_px=logu(rng, c0 / 1.5, c1 * 1.5),
             defocus_nm=float(df0 + rng.uniform(-dfj, dfj)), start_nm=[float(rng.uniform(-2, 2)), float(rng.uniform(-2, 2))])
    th = rng.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    steps_px = pool[rng.integers(0, len(pool), 4)] @ R.T * rng.choice([-1, 1], 2)
    true_nm = np.vstack([[0, 0], np.cumsum(steps_px, 0)]) * pix / 10
    p["true_nm"] = true_nm.tolist()
    p["thickness_nm"] = None
    if THICK_NM.get(sp) and rng.random() < 0.85:
        p["thickness_nm"] = logu(rng, *THICK_NM[sp])
        p["defocus_nm"] = float(rng.uniform(*DEFOCUS_NM[sp]))
    e = rng.normal(0, 0.02, (5, 2))  # readout error of every absolute reading; the log is relative to frame 0
    p["logged_nm"] = (true_nm + e - e[0]).tolist()
    p["relog_done"] = True
    p["version"] = version
    p["subtype"] = None
    if lab == "instrument":
        st = str(rng.choice(INSTR))
        p["subtype"] = st
        k = int(rng.integers(1, 5))
        p["onset"] = k
        if st == "focus":
            lo, hi = FOCUS_NM.get(sp, FOCUS_NM["default"])
            p["focus_step_nm"] = float(rng.choice([-1, 1]) * logu(rng, lo, hi))
        elif st == "astig":
            lo, hi = ASTIG_NM.get(sp, ASTIG_NM["default"])
            p["astig_nm"] = logu(rng, lo, hi)
            p["astig_deg"] = float(rng.uniform(0, 180))
        elif st == "drift":
            mode = str(rng.choice(["jump", "ramp"]))
            ang = rng.uniform(0, 2 * np.pi)
            mag = logu(rng, 1.0, 10.0) if mode == "jump" else logu(rng, 0.5, 5.0)
            v = mag * np.array([np.cos(ang), np.sin(ang)]) * pix / 10  # nm
            extra = np.zeros((5, 2))
            for j in range(k, 5):
                extra[j] = v if mode == "jump" else v * (j - k + 1)
            p["drift_mode"], p["drift_px"] = mode, float(mag)
            p["true_nm"] = (np.array(p["true_nm"]) + extra).tolist()
        elif st == "detector":
            p["onset"] = int(rng.integers(0, 5))
            comp = rng.choice(["column", "hot", "both"], p=[0.3, 0.3, 0.4])
            p["column"] = None
            p["hot"] = []
            if comp in ("column", "both"):
                g = logu(rng, 1.05, 3.0)
                if rng.random() < 0.3:
                    g = 1 / g
                p["column"] = dict(index=int(rng.integers(0, 112)), gain=float(g), width=int(rng.choice([1, 1, 1, 2])))
            if comp in ("hot", "both"):
                n = int(round(logu(rng, 1, 40)))
                p["hot"] = [dict(r=int(rng.integers(0, 112)), c=int(rng.integers(0, 112)), level=logu(rng, 3, 30))
                            for _ in range(n)]
    return p


def bin2(a):
    n = a.shape[0] // 2
    return a.reshape(n, 2, n, 2).mean((1, 3))


def simulate(tem, p, rng):
    """Clean (binned, float) frames for parameters p; returns (clean (5,112,112), visibility)."""
    sp = p["specimen"]
    tem.set(mode="tem", specimen=sp, kV=p["kV"], fov_nm=112 * p["pixel_A"] / 10, defocus_nm=p["defocus_nm"],
            dose=2 * p["dose_rate"], beam=True)
    tem.set(thickness_nm=p.get("thickness_nm") or DEFAULT_THICK_NM[sp])
    tem.aberrations(A1=(0, 0))
    tem.fresh_specimen()
    true = np.array(p["true_nm"])
    tem.move(p["start_nm"][0], p["start_nm"][1])
    clean = []
    pos = np.zeros(2)
    lab, sub = p["label"], p.get("subtype")
    for k in range(5):
        if k > 0:
            if lab == "beam" or p.get("version") == "v3":
                tem.step(39)
            else:
                tem.set(beam=False)
                tem.step(39)
                tem.set(beam=True)
        d = true[k] - pos
        if np.any(d != 0):
            tem.move(float(d[0]), float(d[1]))
            pos = true[k].copy()
        if lab == "instrument" and k == p["onset"]:
            if sub == "focus":
                tem.set(defocus_nm=p["defocus_nm"] + p["focus_step_nm"])
            elif sub == "astig":
                tem.aberrations(A1=(p["astig_nm"], p["astig_deg"]))
        clean.append(bin2(tem.acquire(1).image.astype(np.float64)))
    clean = np.array(clean)
    if p.get("version") == "v3":
        dam = bin2(tem.acquire(1).image.astype(np.float64))
        tem.fresh_specimen()
        ref = bin2(tem.acquire(1).image.astype(np.float64))
        a, b = dam / dam.mean(), ref / ref.mean()
        p["damage_vis"] = float(np.sqrt(np.mean((a - b) ** 2) * p["counts_per_px"] / 2))
        if p["specimen"] in ("gr", "bio") and p["damage_vis"] >= DAMAGE_TAU:
            if lab == "instrument":
                raise RuntimeError("mixed cause (instrument + visible damage): dropped")
            p["label"] = lab = "beam"
    vis = None
    if lab == "beam" or sub in ("focus", "astig"):
        d = true[0] - pos
        tem.move(float(d[0]), float(d[1]))
        back = bin2(tem.acquire(1).image.astype(np.float64))
        a, b = clean[0] / clean[0].mean(), back / back.mean()
        vis = float(np.sqrt(np.mean((a - b) ** 2) * p["counts_per_px"] / 2))  # rms change / rms noise of a difference
    elif sub == "drift":
        vis = p["drift_px"]
    elif sub == "detector":
        vis = 99.0
    else:
        vis = 0.0
    return clean, vis


def to_counts(clean, p, rng):
    cpp = p["counts_per_px"]
    frames = np.stack([rng.poisson(np.clip(c / c.mean(), 0, None) * cpp) for c in clean]).astype(np.float64)
    if p["label"] == "instrument" and p.get("subtype") == "detector":
        k = p["onset"]
        col = p.get("column")
        for j in range(k, 5):
            if col:
                i0 = col["index"]
                frames[j, :, i0:i0 + col["width"]] = rng.poisson(clean[j][:, i0:i0 + col["width"]] / clean[j].mean() * cpp * col["gain"])
            for h in p.get("hot", []):
                frames[j, h["r"], h["c"]] = rng.poisson(cpp * h["level"] * rng.uniform(0.5, 1.5))
    return np.clip(frames, 0, 65535).astype(np.uint16)


def worker(args):
    wid, idxs, out, seed0, version = args
    sys.path.insert(0, str(ROOT / "external" / "TEM-view-hackathon-2026" / "kit"))
    os.environ["TEMVIEW_ROOT"] = str(ROOT / "external" / "TEM-view")
    import temview_kit as tk
    tem = tk.connect()
    ranges, pool = dev_ranges(), step_pool()
    man = open(Path(out) / f"manifest_w{wid}.jsonl", "a")
    done = {p.stem for p in (Path(out) / "series").glob("*.npz")}
    for i in idxs:
        name = f"s-{i:05d}"
        if name in done:
            continue
        rng = np.random.default_rng(seed0 + i)
        p = draw_params(rng, ranges, pool, version)
        t = time.time()
        try:
            clean, vis = simulate(tem, p, rng)
        except Exception as e:  # keep going; log the failure
            man.write(json.dumps({"name": name, "error": str(e), "seed": seed0 + i}) + "\n"); man.flush()
            if "mixed cause" not in str(e):
                tem = tk.connect()
            continue
        frames = to_counts(clean, p, rng)
        np.savez_compressed(Path(out) / "series" / f"{name}.npz", frames=frames,
                            stage_nm=np.array(p["logged_nm"]), clean=clean.astype(np.float32))
        p.update(name=name, seed=seed0 + i, visibility=vis, contrast=float(clean[0].std() / clean[0].mean()), sim_s=round(time.time() - t, 2))
        man.write(json.dumps(p) + "\n"); man.flush()
    return wid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sim_data/v1")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--version", default="v2", choices=["v2", "v3"])
    a = ap.parse_args()
    out = Path(a.out)
    (out / "series").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a) | {"SPEC_P": SPEC_P, "FOCUS_NM": FOCUS_NM, "ASTIG_NM": ASTIG_NM, "THICK_NM": THICK_NM, "DEFOCUS_NM": DEFOCUS_NM, "DAMAGE_TAU": DAMAGE_TAU,
                                                           "temview_commit": "54f8bba11a448ea0872020695580ede2923d27b8"}, indent=1))
    idx = list(range(a.start, a.start + a.n))
    jobs = [(w, idx[w::a.workers], str(out), a.seed, a.version) for w in range(a.workers)]
    if a.workers == 1:
        worker(jobs[0])
    else:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for w in pool.imap_unordered(worker, jobs):
                print("worker done", w, flush=True)


if __name__ == "__main__":
    main()
