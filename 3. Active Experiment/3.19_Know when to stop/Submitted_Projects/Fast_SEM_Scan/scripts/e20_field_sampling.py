"""E20 (post hoc): the second error bar. How far may one field's carbide fraction be from the whole metal? CPU.

    .venv/Scripts/python.exe -I scripts/e20_field_sampling.py

Choices fixed before any number: logs/e20_choices_before_run.md. Estimator: ImageRep (Dahari et al. 2025,
arXiv:2410.19568), re-implemented from the authors' representativity/core.py (periodic two-point correlation,
the supplementary cut-off rule, the characteristic length, the model-error interval), nothing tuned.
1. Validation on the labels: 12 standard 1024 crops against the rest of their full frame (A) and 11 pairs of
   edge crops of one frame (B); fails if 4 or more of 23 are missed or the RMS of z is outside 0.713-1.287.
2. The same estimator on the predicted masks (starter-only cached maps, fast BSE and fused) against the label
   mask of the same crop.
3. Only if 1 holds: per field, reading against sampling error, fields needed for +-2.5 and +-5 pp, beam.
Writes results/e20_field_sampling/{validation.csv, masks.csv, fields.csv (if 1 holds), summary.md,
figure_e20.png, numbers.json}.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "results/e20_field_sampling"
CROP = 1024
SEEDS = (0, 1, 2)
TARGETS_PP = (2.5, 5.0)
# ImageRep constants (representativity/core.py)
MODEL_A, MODEL_B = 48.20175315, 0.4297919  # 2-D model error r = A / N^B
RING_STEP, BAND_PX, DEV_FRAC, DEV_SHARE = 100, 10, 0.05, 0.03
CONF, GRID = 0.95, 301
SMALL_IMAGE_PX = 1000 ** 2  # the package adjusts images up to this size; never used here
# Failure rule (logs/e20_choices_before_run.md)
MAX_MISSES = 3
RMS_Z_BAND = (0.713, 1.287)
RATIO_BAND = (2 / 3, 3 / 2)
FAST_MAE_PP, FUSED_MAE_PP = 3.09, 1.44


# ---------------------------------------------------------------- ImageRep


def periodic_tpc(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Periodic two-point correlation of a binary mask by FFT, kept for shifts |r_k| <= L = min(H, W) // 2.
    Returns the (2L+1, 2L+1) TPC (centre = zero shift), the Euclidean distance of each entry and
    prod_k (N_k - |r_k|) / N (the non-periodic overlap share the package uses)."""
    b = np.asarray(mask, dtype=np.float64)
    h, w = b.shape
    f = np.fft.rfft2(b)
    ac = np.fft.irfft2(f * np.conj(f), s=b.shape) / b.size
    lim = min(h, w) // 2
    sh = np.arange(-lim, lim + 1)
    tpc = ac[np.ix_(sh % h, sh % w)]
    dy, dx = np.meshgrid(sh, sh, indexing="ij")
    dist = np.sqrt(dy.astype(float) ** 2 + dx.astype(float) ** 2)
    norm_vol = (h - np.abs(dy)) * (w - np.abs(dx)) / b.size
    return tpc, dist, norm_vol


def find_r0(phi: float, tpc: np.ndarray, dist: np.ndarray) -> int:
    """Smallest ring start (100, 200, ...) whose ring [r0, r0 + 100) has fewer than 3 % of TPC values above
    phi^2 by more than 0.05 (phi - phi^2); 100 if none."""
    max_d = float(dist.max())
    if max_d < int(200 / 2 * math.sqrt(2)):
        raise ValueError("image too small for the package's 100 px rings")
    grid = np.arange(0, int(max_d), RING_STEP)
    small = DEV_FRAC * (phi - phi ** 2)
    for i in range(1, len(grid) - 1):
        ring = (dist >= grid[i]) & (dist < grid[i + 1])
        if np.count_nonzero(tpc[ring] - phi ** 2 > small) / np.count_nonzero(ring) < DEV_SHARE:
            return int(grid[i])
    return int(grid[1])


def model_error(n_px: int) -> float:
    return MODEL_A / n_px ** MODEL_B


def prediction_interval(phi: float, s: float, r: float, conf: float = CONF, n: int = GRID) -> tuple[float, float]:
    """Interval of the bulk fraction: normals N(phi, sigma) mixed over sigma ~ N(s, r s), on the package's grids."""
    from scipy.stats import norm

    sd_of_sd = s * r
    k = min(0.9 / r, 6.0)
    sig = np.linspace(s - k * sd_of_sd, s + k * sd_of_sd, n)
    wts = norm.pdf(sig, s, sd_of_sd)
    x = np.linspace(phi - k * s, phi + k * s, n)
    mix = (norm.pdf(x[:, None], phi, sig[None, :]) * wts[None, :]).sum(1) * (sig[1] - sig[0])
    mix = mix / (np.trapezoid(mix, x) if hasattr(np, "trapezoid") else np.trapz(mix, x))
    cdf = np.cumsum(mix * (x[1] - x[0]))
    lo = x[np.argmax(cdf > (1 - conf) / 2)]
    hi = x[np.argmax(cdf > 1 - (1 - conf) / 2)]
    return float(lo), float(hi)


def imagerep(mask: np.ndarray) -> dict:
    """sigma (1 SD of the field's fraction about the bulk), 95 % half-width h95 with model error, and the parts."""
    m = np.asarray(mask, bool)
    n_px = m.size
    if n_px <= SMALL_IMAGE_PX:
        raise ValueError(f"{m.shape}: the package adjusts images up to 1000 x 1000 px; not implemented here")
    phi = float(m.mean())
    out = {"n_px": n_px, "phi": phi, "r0": np.nan, "pf2": np.nan, "cls": np.nan, "sigma": np.nan, "model_r": model_error(n_px),
           "h95": np.nan, "estimable": False}
    if phi in (0.0, 1.0):
        return out
    tpc, dist, norm_vol = periodic_tpc(m)
    r0 = find_r0(phi, tpc, dist)
    pf2 = 0.5 * (float(tpc[(dist >= r0 - BAND_PX) & (dist <= r0)].mean()) + phi ** 2)
    ball = dist < r0
    s = float(norm_vol[ball].sum())
    c1 = n_px / (n_px - s)
    p = c1 * (np.count_nonzero(ball) - s) / n_px
    while p > 1:
        p /= 1.1
    coeff = c1 / (1 - p)
    cls2 = coeff / (phi - pf2) * float((tpc[ball] - pf2).sum())
    out.update(r0=r0, pf2=pf2)
    if not np.isfinite(cls2) or cls2 <= 0:
        return out
    sigma = math.sqrt(phi * (1 - phi) * cls2 / n_px)
    lo, _ = prediction_interval(phi, sigma, out["model_r"])
    out.update(cls=math.sqrt(cls2), sigma=sigma, h95=phi - lo, estimable=True)
    return out


def fields_needed(h95: float, target: float) -> int:
    """Fields of this size for a 95 % half-width of `target` (same units as h95): the package's n with r fixed."""
    return int(math.ceil((h95 / target) ** 2 - 1e-12))


# ---------------------------------------------------------------- inputs


def regions() -> tuple[dict, dict]:
    proc = {r["roi"]: r for r in json.loads((ROOT / "data/processed/index.json").read_text())["regions"]}
    full = {r["roi"]: r for r in json.loads((ROOT / "data/processed_full/index.json").read_text())["regions"]}
    return proc, full


def label_crops(roi: str, proc: dict) -> dict:
    """The full-frame label, the standard crop (checked against data/processed) and the two edge crops."""
    full = np.load(ROOT / f"data/processed_full/labels/{roi}.npy").astype(bool)
    y, x, ch, cw = proc[roi]["crop_yxhw"]
    std = full[y:y + ch, x:x + cw]
    if not np.array_equal(std, np.load(ROOT / f"data/processed/labels/{roi}.npy").astype(bool)):
        raise SystemExit(f"{roi}: the standard crop cut from the full frame differs from data/processed")
    h, w = full.shape
    out = {"full": full, "std": std, "std_yx": (y, x)}
    if w >= 2 * CROP:
        y0 = (h - CROP) // 2
        out["left"], out["right"] = full[y0:y0 + CROP, :CROP], full[y0:y0 + CROP, w - CROP:]
    return out


def predicted_masks(roi: str, specimen: str, seed: int) -> dict:
    from ours import fuse

    d = ROOT / f"cache/probs/outer_{specimen}/seed{seed}"
    fast = np.load(d / f"{roi}__bse_low.npy")
    slow = np.load(d / f"{roi}__bse_high.npy")
    f = fuse.fuse_views({"bse_low": fast, "bse_high": slow}, fuse.REFERENCE, fuse.THRESHOLD)
    fused = f.fused_map > fuse.THRESHOLD if f.mode == "pixel" else slow.astype(np.float32) > fuse.THRESHOLD
    return {"fast": fast.astype(np.float32) > fuse.THRESHOLD, "fused": fused, "fused_mode": f.mode,
            "fused_fraction": f.fraction}


# ---------------------------------------------------------------- 1. validation


def validation(proc: dict) -> pd.DataFrame:
    rows = []
    for roi in sorted(proc):
        c = label_crops(roi, proc)
        full, std = c["full"], c["std"]
        e = imagerep(std)
        n_rest = full.size - std.size
        rest = (full.sum() - std.sum()) / n_rest
        k = math.sqrt(1 + std.size / n_rest)
        rows.append({"test": "A", "roi": roi, "kind": roi.split("_")[-2], "phi_a": e["phi"], "phi_b": rest,
                     "n_a": std.size, "n_b": n_rest, "sigma_a": e["sigma"], "h95_a": e["h95"], "cls_a": e["cls"],
                     "r0_a": e["r0"], "sigma_b": e["sigma"] * math.sqrt(std.size / n_rest) if e["estimable"] else np.nan,
                     "s_d": e["sigma"] * k, "half_width": e["h95"] * k, "estimable": e["estimable"]})
        if "left" in c:
            a, b = imagerep(c["left"]), imagerep(c["right"])
            ok = a["estimable"] and b["estimable"]
            rows.append({"test": "B", "roi": roi, "kind": roi.split("_")[-2], "phi_a": a["phi"], "phi_b": b["phi"],
                         "n_a": CROP * CROP, "n_b": CROP * CROP, "sigma_a": a["sigma"], "h95_a": a["h95"], "cls_a": a["cls"],
                         "r0_a": a["r0"], "sigma_b": b["sigma"], "h95_b": b["h95"], "cls_b": b["cls"], "r0_b": b["r0"],
                         "s_d": math.hypot(a["sigma"], b["sigma"]) if ok else np.nan,
                         "half_width": math.hypot(a["h95"], b["h95"]) if ok else np.nan, "estimable": ok})
    v = pd.DataFrame(rows)
    v["diff_pp"] = 100 * (v.phi_a - v.phi_b)
    v["z"] = (v.phi_a - v.phi_b) / v.s_d
    v["covered"] = v.estimable & ((v.phi_a - v.phi_b).abs() <= v.half_width)
    for col in ("sigma_a", "h95_a", "sigma_b", "h95_b", "s_d", "half_width"):
        if col in v:
            v[col + "_pp"] = 100 * v[col]
    return v


def judge(v: pd.DataFrame) -> dict:
    from scipy.stats import binom, chi2

    n = len(v)
    misses = int((~v.covered).sum())
    rms = float(np.sqrt(np.nanmean(v.z ** 2))) if v.estimable.any() else float("nan")
    lo, hi = (math.sqrt(chi2.ppf(q, n) / n) for q in (0.025, 0.975))
    holds = misses <= MAX_MISSES and RMS_Z_BAND[0] <= rms <= RMS_Z_BAND[1]
    return {"tests": n, "misses": misses, "covered": n - misses, "rms_z": rms, "rms_band": RMS_Z_BAND,
            "rms_band_from_chi2": (lo, hi), "p_4_or_more_misses_at_95": float(binom.sf(MAX_MISSES, n, 0.05)),
            "not_estimable": int((~v.estimable).sum()), "holds": bool(holds),
            "why": [] if holds else [s for s in (f"{misses} misses (4 or more fail)" if misses > MAX_MISSES else "",
                                                 f"RMS z {rms:.3f} outside {RMS_Z_BAND}" if not RMS_Z_BAND[0] <= rms <= RMS_Z_BAND[1] else "") if s]}


# ---------------------------------------------------------------- 2. masks and 3. fields


def mask_table(proc: dict) -> pd.DataFrame:
    rows = []
    for roi in sorted(proc):
        sp = proc[roi]["specimen"]
        lab = imagerep(label_crops(roi, proc)["std"])
        rows.append({"roi": roi, "specimen": sp, "mask": "label", "seed": -1, **{k: lab[k] for k in ("phi", "cls", "r0", "sigma", "h95", "estimable")}})
        for s in SEEDS:
            pm = predicted_masks(roi, sp, s)
            for kind in ("fast", "fused"):
                e = imagerep(pm[kind])
                rows.append({"roi": roi, "specimen": sp, "mask": kind, "seed": s, "fused_mode": pm["fused_mode"] if kind == "fused" else "",
                             "fused_fraction_e12": pm["fused_fraction"] if kind == "fused" else np.nan,
                             **{k: e[k] for k in ("phi", "cls", "r0", "sigma", "h95", "estimable")},
                             "sigma_over_label": e["sigma"] / lab["sigma"] if lab["estimable"] and e["estimable"] else np.nan})
    m = pd.DataFrame(rows)
    for col in ("phi", "sigma", "h95"):
        m[col + "_pp"] = 100 * m[col]
    return m


def known_errors() -> dict:
    e1 = pd.read_csv(ROOT / "results/e1_seeds012/roi_results.csv")
    f = e1[(e1.view == "bse_low") & e1.seed.isin(SEEDS)]
    h = pd.read_csv(ROOT / "results/e3/heldout.csv")
    h = h[(h.state == "bse_low+bse_high") & h.seed.isin(SEEDS)]
    g = h.groupby("roi").agg(est=("estimate", "mean"), ref=("reference_fraction", "first"))
    out = {"fast_mae_pp": float(f.error_pp.mean()), "fused_mean3_mae_pp": float((100 * (g.est - g.ref).abs()).mean())}
    if round(out["fast_mae_pp"], 2) != FAST_MAE_PP or round(out["fused_mean3_mae_pp"], 2) != FUSED_MAE_PP:
        raise SystemExit(f"known errors {out} are not 3.09 and 1.44 pp")
    return out


def field_table(proc: dict, m: pd.DataFrame) -> pd.DataFrame:
    e12 = pd.read_csv(ROOT / "results/e12_seed_agreement_rule/main_fields_rows.csv")
    e12 = e12[np.isclose(e12.tau_pp, 2.5)].set_index("roi")
    rows = []
    for roi in sorted(proc):
        r = proc[roi]
        dw = r["views"]["bse_high"]["dwell_s"] / r["views"]["bse_low"]["dwell_s"]
        fast = m[(m.roi == roi) & (m["mask"] == "fast")]
        fused = m[(m.roi == roi) & (m["mask"] == "fused")]
        lab = m[(m.roi == roi) & (m["mask"] == "label")].iloc[0]
        sig = float(fast.sigma.mean())
        h95 = float(fast.h95.mean())
        exp_abs = 100 * sig * math.sqrt(2 / math.pi)
        need = {t: fields_needed(h95, t / 100) for t in TARGETS_PP}
        rows.append({"roi": roi, "kind": roi.split("_")[-2], "etch": roi.split("_")[-1],
                     "fast_range_pp": float(e12.loc[roi, "fast_range_pp"]),
                     "fused_range_pp": float(e12.loc[roi, "fused_range_pp"]) if pd.notna(e12.loc[roi, "fused_range_pp"]) else np.nan,
                     "e12_decision": e12.loc[roi, "decision"],
                     "sigma_fast_pp": 100 * sig, "sigma_fast_min_pp": 100 * float(fast.sigma.min()), "sigma_fast_max_pp": 100 * float(fast.sigma.max()),
                     "h95_fast_pp": 100 * h95, "sigma_fused_pp": 100 * float(fused.sigma.mean()), "sigma_label_pp": 100 * float(lab.sigma),
                     "h95_label_pp": 100 * float(lab.h95), "expected_abs_sampling_pp": exp_abs,
                     "fields_2p5pp": need[2.5], "fields_5pp": need[5.0],
                     "more_fields_2p5pp": need[2.5] - 1, "more_fields_5pp": need[5.0] - 1,
                     "slow_scan_in_fast_fields": dw,
                     "decision": "new field" if exp_abs > FAST_MAE_PP else "slow scan can still pay"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure


def figure(fields: pd.DataFrame | None, v: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    blue, orange = "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2,
                         "ytick.color": ink, "text.color": ink})
    if fields is None:  # validation failed: observed difference against the predicted 95 % half-width, per test
        d = v.assign(order=v.kind.map({"Overview": 0, "Detail": 1})).sort_values(["order", "test", "roi"]).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(7.6, 5.4), dpi=200)
        y = np.arange(len(d))[::-1].astype(float)
        obs = d.diff_pp.abs().clip(lower=0.1)
        hw = 100 * d.half_width
        ax.grid(axis="x", color=grid, linewidth=0.8, zorder=0)
        for yi, o, h in zip(y, obs, hw):
            if np.isfinite(h):
                ax.plot([min(o, h), max(o, h)], [yi, yi], color=grid, linewidth=2, zorder=1)
        ax.scatter(hw, y, s=48, facecolor="white", edgecolor=orange, linewidth=2, zorder=3,
                   label="predicted 95 % half-width of the difference (ImageRep, from the crop)")
        ax.scatter(obs, y, s=42, color=blue, edgecolor="white", linewidth=1.5, zorder=4,
                   label="observed difference between the two areas (labels)")
        ax.set_xscale("log")
        ax.set_xlim(0.1, 400)
        for yi, r in zip(y, d.itertuples()):
            note = "not estimable" if not r.estimable else ("miss" if not r.covered else "")
            if note:
                ax.text(330, yi, note, ha="right", va="center", fontsize=7.5, color=ink)
        ax.set_yticks(y, [f"{r.test}  {r.roi.replace('_', ' ')}" for r in d.itertuples()], fontsize=7)
        ax.set_ylim(-0.7, len(d) - 0.3)
        from matplotlib.ticker import FuncFormatter

        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_xlabel("percentage points, log scale (A: crop against the rest of its frame; B: two crops of one frame)")
        ax.set_title("E20 on the labels: one crop's sampling error bar does not hold up", fontsize=9, loc="left")
        ax.legend(loc="lower left", fontsize=7, frameon=False, bbox_to_anchor=(0, -0.24), ncol=1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    else:
        d = fields.assign(order=fields.kind.map({"Overview": 0, "Detail": 1})).sort_values(["order", "roi"]).reset_index(drop=True)
        y = np.arange(len(d))[::-1].astype(float)
        fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=200)
        ax.grid(axis="x", color=grid, linewidth=0.8, zorder=0)
        f = math.sqrt(2 / math.pi)
        ax.hlines(y, d.sigma_fast_min_pp * f, d.sigma_fast_max_pp * f, color=blue, linewidth=2, zorder=2)
        ax.scatter(d.expected_abs_sampling_pp, y, s=42, color=blue, edgecolor="white", linewidth=1.5, zorder=3,
                   label="sampling error, predicted fast mask (mean, range over 3 trainings)")
        ax.scatter(d.sigma_label_pp * f, y, s=42, facecolor="white", edgecolor=orange, linewidth=2, zorder=3,
                   label="sampling error, label mask (same crop)")
        for xv, txt in ((FAST_MAE_PP, "fast-scan reading error 3.09"), (FUSED_MAE_PP, "slow-scan reading error 1.44")):
            ax.axvline(xv, color=ink2, linestyle=(0, (4, 3)), linewidth=1, zorder=1)
            ax.text(xv, len(d) - 0.35, txt, rotation=0, ha="center", va="bottom", fontsize=7.5, color=ink2)
        ax.set_yticks(y, d.roi.str.replace("_", " "), fontsize=7.5)
        ax.set_ylim(-0.7, len(d) + 0.4)
        ax.set_xlim(0, max(d.sigma_fast_max_pp.max() * f, d.sigma_label_pp.max() * f, FAST_MAE_PP) * 1.12)
        ax.set_xlabel("expected absolute error, percentage points (sampling: sigma x sqrt(2/pi); reading: known mean error)")
        ax.set_title("One 1024 x 1024 field against the whole metal (ImageRep), next to the reading error", fontsize=9, loc="left")
        ax.legend(loc="lower right", fontsize=7.5, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- main


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    proc, _ = regions()
    v = validation(proc)
    j = judge(v)
    v.to_csv(OUT / "validation.csv", index=False)
    m = mask_table(proc)
    m.to_csv(OUT / "masks.csv", index=False)
    ratios = m[m["mask"] != "label"].groupby("mask").sigma_over_label.median().to_dict()
    runtime_ok = all(RATIO_BAND[0] <= r <= RATIO_BAND[1] for r in ratios.values())
    known = known_errors()
    fields = field_table(proc, m) if j["holds"] else None
    if fields is not None:
        fields.to_csv(OUT / "fields.csv", index=False)
    figure(fields, v, OUT / "figure_e20.png")
    numbers = {"validation": j, "sigma_ratio_median_vs_label": ratios, "runtime_supported": runtime_ok, "known_errors": known,
               "fields": None if fields is None else fields.to_dict("records")}
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float) + "\n", encoding="utf-8")
    write_summary(v, j, m, ratios, runtime_ok, known, fields)
    sys.stdout.reconfigure(errors="replace")
    print((OUT / "summary.md").read_text(encoding="utf-8"))
    return 0


def write_summary(v, j, m, ratios, runtime_ok, known, fields) -> None:
    import datetime as dt

    sub = lambda sel: f"{int(v[sel].covered.sum())}/{int(sel.sum())}"  # noqa: E731
    md = ["# E20 (post hoc): how far may one field be from the whole metal?", "",
          "Choices fixed before any number: `logs/e20_choices_before_run.md`. Estimator: ImageRep (Dahari et al. 2025, "
          "arXiv:2410.19568), re-implemented from the authors' code; nothing tuned. It uses held-out labels, so it is a look; "
          "it changes no rule and no headline.", "",
          f"## 1. Validation on the labels: **{'holds' if j['holds'] else 'does not hold up'}**", "",
          f"Covered {j['covered']}/{j['tests']} (A, standard crop against the rest of its frame: {sub(v.test == 'A')}; "
          f"B, two edge crops of one frame: {sub(v.test == 'B')}; Overview {sub(v.kind == 'Overview')}, Detail "
          f"{sub(v.kind == 'Detail')}). RMS of z {j['rms_z']:.2f} (band {RMS_Z_BAND[0]}-{RMS_Z_BAND[1]}). Fails if 4 or more misses "
          f"(P = {j['p_4_or_more_misses_at_95']:.3f} at true 95 % coverage) or RMS z outside the band. Not estimable: {j['not_estimable']}.",
          "" if j["holds"] else f"Why: {'; '.join(j['why'])}. As fixed in advance, E20 stops here: no per-field table, no field count, no decision.",
          "", "| Test | Field | Fraction A (%) | Fraction B (%) | A - B (pp) | Predicted SD of A - B (pp) | 95 % half-width (pp) | z | Covered | cls A (px) | r0 A (px) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in v.itertuples():
        md.append(f"| {r.test} | {r.roi} | {100 * r.phi_a:.2f} | {100 * r.phi_b:.2f} | {r.diff_pp:+.2f} | {100 * r.s_d:.2f} | "
                  f"{100 * r.half_width:.2f} | {r.z:+.2f} | {'yes' if r.covered else 'NO'} | {r.cls_a:.0f} | {r.r0_a:.0f} |")
    est = v[v.estimable]
    r0s = pd.concat([v.r0_a, v.get("r0_b", pd.Series(dtype=float))]).dropna()
    obs = {k: v[v.kind == k].diff_pp.abs() for k in ("Overview", "Detail")}
    md += ["", "What the table shows (descriptive): the predicted half-width is wider than the observed difference in "
           f"{int(est.covered.sum())} of {len(est)} estimable tests (median {float((100 * est.half_width / est.diff_pp.abs()).median()):.1f} "
           f"times the observed difference) and narrower in {int((~est.covered).sum())}; the cut-off r0 is at the largest ring "
           f"(600 px) in {int((r0s == 600).sum())} of {len(r0s)} crops, so the carbide structure is not small against a "
           "1024 crop, which the variance formula needs (field much larger than the integral range). Observed differences "
           f"between two areas of one frame: Overview {obs['Overview'].min():.1f} to {obs['Overview'].max():.1f} pp, Detail "
           f"{obs['Detail'].min():.1f} to {obs['Detail'].max():.1f} pp."]
    md += ["", "Limits: 23 tests from 12 frames of 3 specimens; tests of one frame share area and adjacent areas are positively "
           "correlated (z comes out smaller); the rest of a frame is not the bulk metal; the labels are the truth and carry "
           "their own errors (view-to-label offsets up to about 20 px).", "",
           "## 2. The same estimator on predicted masks (no label at run time)", "",
           "Median sigma from the predicted mask over sigma from the label mask, same standard crop, 12 fields x 3 trainings: " +
           ", ".join(f"{k} {v_:.2f}" for k, v_ in ratios.items()) +
           f" (band {RATIO_BAND[0]:.2f}-{RATIO_BAND[1]:.2f}): " + (
               f"run-time use {'supported' if runtime_ok else 'NOT supported'}. " if j["holds"] else
               f"the predicted masks give {'about the same' if runtime_ok else 'a different'} estimate as the label mask, so "
               "the failure in section 1 is the estimator's on these crops, not the segmentation's; with the validation "
               "failed, no run-time use follows. ") +
           f"Fused masks that fell back to the slow mask: {int((m.fused_mode == 'fraction_mean').sum())}. Per field and seed: `masks.csv`."]
    if fields is not None:
        md += ["", "## 3. Per field: reading error next to sampling error", "",
               f"Known reading errors: fast BSE {known['fast_mae_pp']:.2f} pp, slow fused (mean of three) {known['fused_mean3_mae_pp']:.2f} pp. "
               "Sampling: sigma = 1 SD of the field's fraction about the bulk; h95 = 95 % half-width with ImageRep's model error; "
               "expected absolute sampling error = sigma sqrt(2/pi). Fields = number of 1024 fields of this kind for +-2.5 / +-5 pp at 95 % "
               "(this one included). One slow scan costs as much beam as 33 (Nital) or 20 (Vilella) fast fields.", "",
               "| Field | Fast / fused seed range (pp) | E12 | Sampling sigma, fast masks (pp, range) | Label-mask sigma (pp) | h95 (pp) | "
               "Expected abs. sampling (pp) | Fields for +-2.5 / +-5 pp | Slow scan = fast fields | Third decision |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for r in fields.itertuples():
            md.append(f"| {r.roi} | {r.fast_range_pp:.2f} / {'-' if np.isnan(r.fused_range_pp) else f'{r.fused_range_pp:.2f}'} | {r.e12_decision} | "
                      f"{r.sigma_fast_pp:.2f} ({r.sigma_fast_min_pp:.2f}-{r.sigma_fast_max_pp:.2f}) | {r.sigma_label_pp:.2f} | {r.h95_fast_pp:.2f} | "
                      f"{r.expected_abs_sampling_pp:.2f} | {r.fields_2p5pp} / {r.fields_5pp} | {r.slow_scan_in_fast_fields:.0f} | {r.decision} |")
        md += ["", "The third decision is a reading of these numbers, fixed in advance, not a tested rule: more fields shrink the "
               "sampling error but not an error all trainings share (the Q980_9h_AC Overview under-call), and fields of one "
               "specimen are independent only if the metal is uniform.", "", "![E20](figure_e20.png)"]
    else:
        md += ["", "![E20 validation](figure_e20.png)"]
    md += ["", "Files: `validation.csv`, `masks.csv`" + (", `fields.csv`" if fields is not None else "") + ", `numbers.json`, `figure_e20.png`.",
           "", "---", f"Written {dt.datetime.now().astimezone().isoformat(timespec='seconds')} by `scripts/e20_field_sampling.py`."]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
