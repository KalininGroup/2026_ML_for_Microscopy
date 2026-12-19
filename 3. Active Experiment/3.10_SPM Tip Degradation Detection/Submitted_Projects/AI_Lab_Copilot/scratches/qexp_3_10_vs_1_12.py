"""Quick check: do generic causal per-line quality metrics carry the 3.10 tip-degradation signal?

For each surface kind x degradation class x pixel size x seed: simulate a degraded scan and its paired
clean twin (same surface, same noise seed, same confounders). Compute per-line metrics; report
(a) paired effect: (post_deg - post_clean) / sd of clean line-to-line metric, post = onset+10..onset+110;
(b) self-referenced effect: (post_deg - pre_deg) / sd_pre (what a causal monitor sees without a twin);
(c) confound: spread of clean-scan metric means across surface kinds vs the paired tip shifts;
(d) AUROC of absolute metric value, post-onset windows of degraded scans vs clean scans (all surfaces).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import grey_opening

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import auburn_fast  # noqa: E402

auburn_fast.add_emulator_to_path()
auburn_fast.patch()
from simulator import twin  # noqa: E402
from simulator.surfaces import SURFACE_KINDS, generate_surface  # noqa: E402
from simulator.tips import CLASSES, sample_tip_schedule, tip_schedule  # noqa: E402

N = 1024
OUT = Path(__file__).with_name("qexp_results.npz")


def detrend(img: np.ndarray) -> np.ndarray:
    """Remove a per-line linear fit (tilt, bow approx, line offsets): causal, per line."""
    x = np.linspace(-1, 1, img.shape[1])
    A = np.stack([np.ones_like(x), x, x**2], 1)
    coef, *_ = np.linalg.lstsq(A, img.T.astype(np.float64), rcond=None)
    return img - (A @ coef).T


def metrics(tr: np.ndarray, rt: np.ndarray, px: float) -> dict[str, np.ndarray]:
    """Per-line causal metrics (each uses only line y, y-1 and the same line's retrace)."""
    t = detrend(tr)
    r = detrend(rt)
    d = np.diff(t, axis=1) / px  # slope nm/nm
    F = np.abs(np.fft.rfft(t, axis=1)) ** 2
    k = F.shape[1]
    hf = F[:, k // 4:].sum(1) / (F[:, 1:].sum(1) + 1e-12)  # high-frequency power fraction
    f = np.arange(1, k)
    lf, lF = np.log(f[2:k // 2]), np.log(F[:, 3:k // 2 + 1] + 1e-20)
    slope = ((lF - lF.mean(1, keepdims=True)) * (lf - lf.mean())).sum(1) / ((lf - lf.mean()) ** 2).sum()
    op = t - grey_opening(t, size=(1, 7))  # residual of features narrower than 7 px
    tr_rt = np.sqrt(np.mean((t - r) ** 2, 1))
    G = np.fft.irfft(np.abs(np.fft.rfft(d - d.mean(1, keepdims=True), n=2 * d.shape[1], axis=1)) ** 2, axis=1)
    ghost = (G[:, 4:61] / (G[:, :1] + 1e-20)).max(1)
    a = t - t.mean(1, keepdims=True)
    l2l = np.r_[np.nan, (a[1:] * a[:-1]).sum(1) / np.sqrt((a[1:] ** 2).sum(1) * (a[:-1] ** 2).sum(1) + 1e-20)]
    return {
        "grad_p99": np.log(np.percentile(np.abs(d), 99, axis=1) + 1e-9),
        "hf_frac": np.log(hf + 1e-12),
        "spec_slope": slope,
        "open_resid": np.log(op.mean(1) + 1e-9),
        "tr_rt_rms": np.log(tr_rt + 1e-9),
        "line_corr": l2l,
        "ghost_ac": ghost,
    }


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Rank AUROC (pos > neg)."""
    allv = np.r_[pos, neg]
    ranks = allv.argsort().argsort() + 1
    return (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main() -> None:
    rows = []
    t0 = time.time()
    seeds = (1, 2)
    for px in (1.0, 5.0):
        for kind in SURFACE_KINDS:
            for s in seeds:
                surf = generate_surface(kind, seed=100 + s, pixel_size_nm=px)
                conf = twin.sample_confounders(500 + s)
                for ci, cls in enumerate(CLASSES[1:], 1):
                    sched, meta = sample_tip_schedule(cls, seed=1000 * s + ci, pixel_size_nm=px)
                    onset = meta["onset_line"]
                    clean = tip_schedule("clean", -1, n_lines=N)
                    sd = twin.simulate_scan(surf, sched, px, seed=700 + s, confounders=conf)
                    sc = twin.simulate_scan(surf, clean, px, seed=700 + s, confounders=conf)
                    md = metrics(sd["height_trace"], sd["height_retrace"], px)
                    mc = metrics(sc["height_trace"], sc["height_retrace"], px)
                    rows.append(dict(px=px, kind=kind, seed=s, cls=cls, onset=onset, md=md, mc=mc,
                                     tip=meta["tip_params"]))
                print(f"{px} {kind} {s} done {time.time() - t0:.0f}s", flush=True)

    names = list(rows[0]["md"].keys())
    W0, W1 = 10, 110
    print("\n== (a) paired effect d = (post_deg - post_clean)/sd_line(clean), median |d| [and median signed d] per class ==")
    print("metric".ljust(12), *(c[:10].rjust(18) for c in CLASSES[1:]))
    for m in names:
        cells = []
        for cls in CLASSES[1:]:
            ds = []
            for r in rows:
                if r["cls"] != cls:
                    continue
                o = r["onset"]
                post = slice(o + W0, min(o + W1, N))
                dd = r["md"][m][post] - r["mc"][m][post]
                sdl = np.nanstd(r["mc"][m][1:])
                ds.append(np.nanmean(dd) / (sdl + 1e-12))
            ds = np.array(ds)
            cells.append(f"{np.median(np.abs(ds)):6.2f} [{np.median(ds):+6.2f}]")
        print(m.ljust(12), *(c.rjust(18) for c in cells))

    print("\n== (b) self-referenced d = (post - pre)/sd_pre on degraded scan; clean twin same windows for reference ==")
    print("metric".ljust(12), *(c[:10].rjust(18) for c in CLASSES[1:]), "clean(ref)".rjust(12))
    for m in names:
        cells, cref = [], []
        for cls in CLASSES[1:]:
            ds = []
            for r in rows:
                if r["cls"] != cls:
                    continue
                o = r["onset"]
                pre = slice(max(1, o - 100), o)
                post = slice(o + W0, min(o + W1, N))
                for key, store in (("md", ds), ("mc", cref)):
                    v = r[key][m]
                    store.append((np.nanmean(v[post]) - np.nanmean(v[pre])) / (np.nanstd(v[pre]) + 1e-12))
            ds = np.array(ds)
            cells.append(f"{np.median(np.abs(ds)):6.2f} [{np.median(ds):+6.2f}]")
        print(m.ljust(12), *(c.rjust(18) for c in cells), f"{np.median(np.abs(cref)):12.2f}")

    print("\n== (c) confound: sd across surface kinds of clean-scan metric mean, in units of median paired |shift| ==")
    for px in (1.0, 5.0):
        out = []
        for m in names:
            means = [np.nanmean(r["mc"][m]) for r in rows if r["px"] == px]
            shifts = []
            for r in rows:
                if r["px"] != px:
                    continue
                o = r["onset"]
                post = slice(o + W0, min(o + W1, N))
                shifts.append(abs(np.nanmean(r["md"][m][post] - r["mc"][m][post])))
            out.append(f"{m}={np.std(means) / (np.median(shifts) + 1e-12):.1f}")
        print(f"px={px}:", "  ".join(out))

    print("\n== (d) AUROC absolute metric: degraded post-onset lines vs clean-scan lines, pooled surfaces (max(A,1-A)) ==")
    print("metric".ljust(12), *(c[:10].rjust(11) for c in CLASSES[1:]))
    for m in names:
        neg = np.concatenate([r["mc"][m][1:] for r in rows])
        neg = neg[np.isfinite(neg)]
        cells = []
        for cls in CLASSES[1:]:
            pos = np.concatenate([r["md"][m][r["onset"] + W0:min(r["onset"] + W1, N)] for r in rows if r["cls"] == cls])
            pos = pos[np.isfinite(pos)]
            a = auroc(pos, neg)
            cells.append(f"{max(a, 1 - a):.2f}")
        print(m.ljust(12), *(c.rjust(11) for c in cells))

    print("\n== (d2) same, within surface kind (mean over kinds), px=1 and 5 pooled ==")
    for m in names:
        cells = []
        for cls in CLASSES[1:]:
            aa = []
            for kind in SURFACE_KINDS:
                neg = np.concatenate([r["mc"][m][1:] for r in rows if r["kind"] == kind])
                pos = np.concatenate([r["md"][m][r["onset"] + W0:min(r["onset"] + W1, N)]
                                      for r in rows if r["cls"] == cls and r["kind"] == kind])
                neg, pos = neg[np.isfinite(neg)], pos[np.isfinite(pos)]
                a = auroc(pos, neg)
                aa.append(max(a, 1 - a))
            cells.append(f"{np.mean(aa):.2f}")
        print(m.ljust(12), *(c.rjust(11) for c in cells))
    print(f"\nscans simulated: {2 * len(rows)}; time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
