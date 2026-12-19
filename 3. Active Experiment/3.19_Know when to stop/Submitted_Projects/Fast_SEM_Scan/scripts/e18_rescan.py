"""E18: a partial slow rescan as a check on the fast reading (post hoc exploration).

Choices fixed before the pilot and before the main run: logs/e18_choices_before_run.md.

The rule, three models per fold (seeds 0, 1, 2):
1. Fast BSE: estimate = mean of the three fractions. Range (max - min) > TAU: full slow scan, E12 step 2.
2. Range <= TAU: rescan K small windows slowly at grid positions fixed in advance. For window w,
   d_w = mean over seeds of the slow fraction - mean over seeds of the fast fraction, on the same scored
   pixels (the slow window is registered to the fast image by one integer shift per field). D = mean d_w.
   |D| <= MARGIN_PP: accept the fast estimate. Otherwise full slow scan, then E12 step 2: accept the mean of
   the three final fractions (fused or slow-only, FINAL_MODE) if their range <= TAU, else abstain.
3. Reported only: corrected estimate = fast estimate + D, standard error sd(d_w, ddof 1) / sqrt(K).
Cost = dwell x pixels: the windows are charged at the slow dwell for every scanned pixel (margin included);
a later full slow scan is charged on top.

Stages:
    --stage pilot --part crop      CPU. Inner rows (runs/inner_*, cache/probs/inner_*), every configuration,
                                   slow windows cut from the cached full slow maps (an optimistic bound).
    --stage pilot --part predict   GPU. Real window readings of the inner models, every configuration.
    --stage pilot --part report    CPU. Applies the pilot rules and writes results/e18_rescan/pilot.md.
    --stage main --confirm-main-run
                                   GPU. The 12 held-out fields with the fixed design, model sets runs (starter
                                   only), runs_e16 and runs_e17. Written and tested on fabricated data; it is run
                                   once, after review, never by the pilot.

    .venv/Scripts/python.exe -I -u scripts/e18_rescan.py --stage pilot --part crop
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import itertools
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import e12_seed_agreement_rule as e12  # noqa: E402  (imported, not copied)
from ours import fuse  # noqa: E402
from ours.common import normalise_whole, zscore_stats  # noqa: E402

TAU = 2.5  # E12 range threshold, both steps (pp)
MARGIN_PP = 2.5  # |D| above this sends the field to the full slow scan
TOLERANCE_PP = 5.0
CROP = 1024
SEEDS = (0, 1, 2)
FAST, SLOW = "bse_low", "bse_high"
THRESHOLD = 0.5
MAX_SHIFT = 32
REG_SIGMA = 1.5
REG_MIN_PEAK = 0.3
LAYOUTS = {"4x160": (2, 160), "4x192": (2, 192), "9x128": (3, 128), "4x256": (2, 256)}
READERS = {"pool-32": ("pool", 32), "paste-32": ("paste", 32), "paste-0": ("paste", 0)}
CONFIGS = tuple(f"{lay}/{rd}" for lay in LAYOUTS for rd in READERS)
FIDELITY_BAR_PP = 1.25  # pilot rule: cheapest configuration with RMS(D_real - Delta_full) <= this
FINAL_MODE_GAIN_PP = 0.2  # pilot rule: slow-only only if its error is lower by more than this
FINAL_MODES = ("fused", "slow_only")

# Fixed after the pilot (logs/e18_choices_before_run.md, Part 2). None until then; main refuses to run.
CHOSEN_CONFIG: str | None = "4x256/paste-32"
CHOSEN_FINAL_MODE: str | None = "slow_only"

OUT = ROOT / "results/e18_rescan"
CACHE = ROOT / "cache/probs"
RUNS = ROOT / "runs"
DATA = ROOT / "data/processed"
MAIN_SETS = {"starter": "runs", "e16": "runs_e16", "e17": "runs_e17"}
RANDOM_DRAWS_MAX = 20000


# ---------------------------------------------------------------- windows


@dataclass(frozen=True)
class Window:
    scored: tuple  # (y0, y1, x0, x1), half-open, crop coordinates of the slow scan
    scanned: tuple  # scored box plus the margin on every side


def grid_centres(n: int, size: int = CROP) -> list[int]:
    return [int(math.floor((i + 0.5) * size / n + 0.5)) for i in range(n)]


def make_layout(layout: str, margin: int, size: int = CROP) -> list[Window]:
    n, s = LAYOUTS[layout]
    out = []
    for cy in grid_centres(n, size):
        for cx in grid_centres(n, size):
            y0, x0 = cy - s // 2, cx - s // 2
            scored = (y0, y0 + s, x0, x0 + s)
            scanned = (y0 - margin, y0 + s + margin, x0 - margin, x0 + s + margin)
            if min(scanned) - MAX_SHIFT < 0 or max(scanned) + MAX_SHIFT > size:
                raise ValueError(f"{layout} margin {margin}: window {scanned} too close to the crop edge")
            out.append(Window(scored, scanned))
    return out


def parse_config(config: str) -> tuple[list[Window], str, int]:
    layout, reader = config.split("/")
    kind, margin = READERS[reader]
    return make_layout(layout, margin), kind, margin


def scanned_pixels(windows) -> int:
    return sum((w.scanned[1] - w.scanned[0]) * (w.scanned[3] - w.scanned[2]) for w in windows)


def box(a: np.ndarray, b: tuple, dy: int = 0, dx: int = 0) -> np.ndarray:
    y0, y1, x0, x1 = b
    if y0 + dy < 0 or x0 + dx < 0 or y1 + dy > a.shape[0] or x1 + dx > a.shape[1]:
        raise ValueError(f"box {b} shifted by ({dy}, {dx}) leaves a {a.shape} array")
    return a[y0 + dy:y1 + dy, x0 + dx:x1 + dx]


# ---------------------------------------------------------------- registration (images only)


def register(fast_img, slow_img, windows, max_shift: int = MAX_SHIFT, sigma: float = REG_SIGMA,
             min_peak: float = REG_MIN_PEAK) -> dict:
    """One integer shift per field: slow pixel (y, x) lies on fast pixel (y + dy, x + dx). Zero-mean NCC of each
    scanned slow window against the fast image around it (both smoothed), surfaces summed over windows. A peak
    below min_peak or on the edge of the search gives (0, 0) with ok False."""
    f = cv2.GaussianBlur(np.asarray(fast_img, np.float32), (0, 0), sigma)
    s = cv2.GaussianBlur(np.asarray(slow_img, np.float32), (0, 0), sigma)
    total = np.zeros((2 * max_shift + 1, 2 * max_shift + 1), np.float64)
    for w in windows:
        y0, y1, x0, x1 = w.scanned
        tmpl = np.ascontiguousarray(s[y0:y1, x0:x1])
        search = np.ascontiguousarray(box(f, (y0 - max_shift, y1 + max_shift, x0 - max_shift, x1 + max_shift)))
        if tmpl.min() == tmpl.max():
            continue
        surf = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
        total += np.nan_to_num(surf, nan=0.0, posinf=0.0, neginf=0.0)
    total /= len(windows)
    iy, ix = np.unravel_index(int(np.argmax(total)), total.shape)
    dy, dx, peak = int(iy) - max_shift, int(ix) - max_shift, float(total[iy, ix])
    ok = peak >= min_peak and abs(dy) < max_shift and abs(dx) < max_shift
    if not ok:
        dy, dx = 0, 0
    return {"dy": dy, "dx": dx, "peak": peak, "ok": ok}


# ---------------------------------------------------------------- readers of a slow window


def frac(m) -> float:
    """Share of pixels with p > 0.5 of the map stored as float16 (as the cache stores maps)."""
    return float(np.mean(np.asarray(m, np.float16).astype(np.float32) > THRESHOLD))


def pool_inputs(slow_img, windows) -> list[np.ndarray]:
    """Every scanned slow window z-scored with the mean and std pooled over all scanned slow windows."""
    pix = np.concatenate([box(slow_img, w.scanned).ravel() for w in windows])
    mean, std = zscore_stats(pix)
    return [((box(slow_img, w.scanned).astype(np.float32) / 255.0 - mean) / std).astype(np.float32) for w in windows]


def paste_composite(fast_img, slow_img, windows, shift: dict) -> np.ndarray:
    """The fast image with the scanned slow windows pasted at their registered positions, after one affine grey map
    per field (pooled mean and std of the slow windows matched to the fast pixels at the same positions)."""
    dy, dx = shift["dy"], shift["dx"]
    s = np.concatenate([box(slow_img, w.scanned).ravel() for w in windows]).astype(np.float64)
    f = np.concatenate([box(fast_img, w.scanned, dy, dx).ravel() for w in windows]).astype(np.float64)
    a = f.std() / s.std() if s.std() > 0 else 1.0
    b = f.mean() - a * s.mean()
    comp = np.array(fast_img, dtype=np.uint8, copy=True)
    for w in windows:
        y0, y1, x0, x1 = w.scanned
        vals = np.clip(np.rint(a * box(slow_img, w.scanned).astype(np.float64) + b), 0, 255).astype(np.uint8)
        comp[y0 + dy:y1 + dy, x0 + dx:x1 + dx] = vals
    return comp


def fast_window_fractions(fast_map, windows, shift: dict) -> list[float]:
    return [frac(box(fast_map, w.scored, shift["dy"], shift["dx"])) for w in windows]


def crop_slow_fractions(slow_map, windows) -> list[float]:
    """Optimistic bound: the slow reading cut from a map of the whole slow crop."""
    return [frac(box(slow_map, w.scored)) for w in windows]


def pool_slow_fractions(window_maps, windows, margin: int) -> list[float]:
    out = []
    for m, w in zip(window_maps, windows):
        s = w.scored[1] - w.scored[0]
        out.append(frac(m[margin:margin + s, margin:margin + s]))
    return out


def paste_slow_fractions(comp_map, windows, shift: dict) -> list[float]:
    return [frac(box(comp_map, w.scored, shift["dy"], shift["dx"])) for w in windows]


def real_slow_fractions(predict, fast_img, slow_img, config: str, shift: dict) -> list[float]:
    """predict: normalised float32 image (H, W) -> probability map (H, W). The real reader of one model."""
    windows, kind, margin = parse_config(config)
    if kind == "pool":
        return pool_slow_fractions([predict(x) for x in pool_inputs(slow_img, windows)], windows, margin)
    comp = paste_composite(fast_img, slow_img, windows, shift)
    return paste_slow_fractions(predict(normalise_whole(comp)), windows, shift)


# ---------------------------------------------------------------- the rule


def rescan_difference(slow_w, fast_w) -> dict:
    """slow_w, fast_w: [seed][window] fractions. d_w = mean over seeds slow - mean over seeds fast (pp)."""
    s = np.asarray(slow_w, np.float64).mean(axis=0)
    f = np.asarray(fast_w, np.float64).mean(axis=0)
    d = (s - f) * 100.0
    k = len(d)
    se = float(np.std(d, ddof=1) / math.sqrt(k)) if k > 1 else float("nan")
    return {"d_w": [float(v) for v in d], "D_pp": float(d.mean()), "se_pp": se}


def decide_e18(fast, D_pp, final, tau: float = TAU, margin: float = MARGIN_PP) -> dict:
    """fast: three fast fractions; D_pp: the rescan difference (needed only when the fast range <= tau);
    final: the three fractions after a full slow scan (fused or slow-only), or None if no slow image exists."""
    r1, e1 = e12.range_pp(fast), e12.mean3(fast)
    out = {"fast_range_pp": r1, "fast_estimate": e1, "D_pp": D_pp, "final_range_pp": None, "final_estimate": None,
           "corrected_estimate": None if D_pp is None else e1 + D_pp / 100.0}
    if r1 <= tau:
        if D_pp is None:
            raise ValueError("the fast range is within tau: the rescan difference D is needed")
        if abs(D_pp) <= margin:
            return {**out, "decision": "accept_fast_after_rescan", "stage": 2, "accepted": True,
                    "rescanned": True, "slow_scan": False, "estimate": e1}
        rescanned, prefix = True, "after_rescan_"
    else:
        rescanned, prefix = False, ""
    if final is None:
        return {**out, "decision": prefix + "abstain_no_slow_image", "stage": 3, "accepted": False,
                "rescanned": rescanned, "slow_scan": False, "estimate": e1}
    r2, e2 = e12.range_pp(final), e12.mean3(final)
    ok = r2 <= tau
    return {**out, "final_range_pp": r2, "final_estimate": e2, "decision": prefix + ("accept_slow" if ok else "abstain"),
            "stage": 3, "accepted": ok, "rescanned": rescanned, "slow_scan": True, "estimate": e2}


def charged_e18(cost_fast: float, cost_windows: float, cost_slow: float, rescanned: bool, slow_scan: bool) -> float:
    return cost_fast + (cost_windows if rescanned else 0.0) + (cost_slow if slow_scan else 0.0)


def window_cost(dwell_slow_s: float, windows) -> float:
    """Same unit as e12.region_costs: dwell in microseconds x pixels."""
    return float(dwell_slow_s) * 1e6 * scanned_pixels(windows)


def score_row(item: dict, d: dict, cost_windows: float) -> dict:
    ref = item["reference"]
    est = d["estimate"]
    fast_err = (d["fast_estimate"] - ref) * 100
    row = {k: item.get(k) for k in ("set", "specimen", "fold", "roi", "item", "inner_model", "config", "final_mode")}
    row.update({
        **{f"fast_fraction_seed{s}": item["fast"][i] for i, s in enumerate(SEEDS)},
        **{f"final_fraction_seed{s}": (item["final"][i] if item["final"] else None) for i, s in enumerate(SEEDS)},
        **{f"{k}_fraction_seed{s}": (item[k][i] if item.get(k) else None) for k in FINAL_MODES for i, s in enumerate(SEEDS)},
        "fast_estimate": d["fast_estimate"], "fast_range_pp": d["fast_range_pp"], "fast_signed_error_pp": fast_err,
        "bad_fast": abs(fast_err) > TOLERANCE_PP,
        "shift_dy": item.get("shift", {}).get("dy"), "shift_dx": item.get("shift", {}).get("dx"),
        "shift_ok": item.get("shift", {}).get("ok"),
        "d_w_pp": None if item.get("d_w") is None else ";".join(f"{v:.3f}" for v in item["d_w"]),
        "D_pp": d["D_pp"], "se_pp": item.get("se_pp"), "delta_full_pp": item.get("delta_full_pp"),
        "corrected_estimate": d["corrected_estimate"],
        "corrected_signed_error_pp": None if d["corrected_estimate"] is None else (d["corrected_estimate"] - ref) * 100,
        "final_estimate": d["final_estimate"], "final_range_pp": d["final_range_pp"],
        "decision": d["decision"], "stage": d["stage"], "accepted": d["accepted"], "rescanned": d["rescanned"],
        "slow_scan": d["slow_scan"], "flagged": d["rescanned"] and d["decision"] != "accept_fast_after_rescan",
        "estimate": est, "reference_fraction": ref, "error_pp": abs(est - ref) * 100, "signed_error_pp": (est - ref) * 100,
        "cost_fast": item["cost_fast"], "cost_windows": cost_windows if d["rescanned"] else 0.0, "cost_slow": item["cost_slow"],
        "cost_charged": charged_e18(item["cost_fast"], cost_windows, item["cost_slow"], d["rescanned"], d["slow_scan"]),
    })
    return row


def apply_e18(items: list[dict], tau: float = TAU, margin: float = MARGIN_PP) -> list[dict]:
    """items: fast (3), final (3 or None), D_pp (or None), d_w, se_pp, reference, cost_fast, cost_slow, cost_windows."""
    return [score_row(it, decide_e18(it["fast"], it.get("D_pp"), it["final"], tau, margin), it["cost_windows"])
            for it in items]


def apply_e12(items: list[dict], tau: float = TAU) -> list[dict]:
    """E12 on the same items, with the same final fractions (fused or slow-only)."""
    rows = []
    for it in items:
        d = e12.decide(it["fast"], it["final"], tau)
        est = d["final_estimate"]
        rows.append({"specimen": it["specimen"], "roi": it["roi"], "item": it.get("item"), "accepted": d["accepted"],
                     "stage": d["stage"], "slow_scan": d["slow_scan"], "estimate": est,
                     "error_pp": abs(est - it["reference"]) * 100, "cost_fast": it["cost_fast"],
                     "cost_charged": e12.charged(it["cost_fast"], it["cost_slow"], d["slow_scan"])})
    return rows


def always(items: list[dict], slow: bool) -> list[dict]:
    rows = []
    for it in items:
        est = e12.mean3(it["final"] if slow else it["fast"])
        rows.append({"specimen": it["specimen"], "accepted": True, "stage": 1, "slow_scan": slow, "estimate": est,
                     "error_pp": abs(est - it["reference"]) * 100, "cost_fast": it["cost_fast"],
                     "cost_charged": it["cost_fast"] + (it["cost_slow"] if slow else 0.0)})
    return rows


def random_control(items: list[dict], slow_counts: dict, seed: int = 0, max_draws: int = RANDOM_DRAWS_MAX) -> dict:
    """The same number of full slow scans per specimen as the rule, given to random items (every assignment if
    there are at most max_draws, else max_draws random ones). Every item is accepted: slow-scanned items at their
    final estimate, the others at the fast estimate. Returns mean and range of the metrics over assignments."""
    by_spec = {}
    for i, it in enumerate(items):
        by_spec.setdefault(it["specimen"], []).append(i)
    specs = sorted(by_spec)
    choices = [list(itertools.combinations(by_spec[s], slow_counts.get(s, 0))) for s in specs]
    n_total = math.prod(len(c) for c in choices)
    rng = np.random.default_rng(seed)
    if n_total <= max_draws:
        assignments = [set(itertools.chain.from_iterable(a)) for a in itertools.product(*choices)]
    else:
        assignments = [set(itertools.chain.from_iterable(c[rng.integers(len(c))] for c in choices))
                       for _ in range(max_draws)]
    fast_rows, slow_rows = always(items, False), always(items, True)
    stats = []
    for chosen in assignments:
        rows = [slow_rows[i] if i in chosen else fast_rows[i] for i in range(len(items))]
        stats.append(e12.metrics(rows, "specimen"))
    keys = ("wrong_accepts", "mae_all_pp", "raw_beam", "slow_scans")
    return {"n_assignments": len(assignments), "exhaustive": n_total <= max_draws,
            **{f"{k}_mean": float(np.mean([s[k] for s in stats])) for k in keys},
            **{f"{k}_min": float(np.min([s[k] for s in stats])) for k in keys},
            **{f"{k}_max": float(np.max([s[k] for s in stats])) for k in keys}}


def e18_metrics(rows: list[dict]) -> dict:
    m = e12.metrics(rows, "specimen")
    reach = [r for r in rows if r["rescanned"]]
    bad = [r for r in rows if r["bad_fast"]]
    return {**m,
            "rescans": len(reach), "flagged": sum(r["slow_scan"] for r in reach),
            "bad_rows": len(bad), "bad_caught_by_range": sum(not r["rescanned"] for r in bad),
            "bad_reaching_rescan": sum(r["rescanned"] for r in bad),
            "bad_caught_by_rescan": sum(r["rescanned"] and r["slow_scan"] for r in bad),
            "false_alarms": sum(r["rescanned"] and r["slow_scan"] and not r["bad_fast"] for r in rows),
            "accepted_after_rescan": sum(r["decision"] == "accept_fast_after_rescan" for r in rows),
            "accepted_after_slow": sum(r["accepted"] and r["slow_scan"] for r in rows)}


def rms(values) -> float:
    v = np.asarray([x for x in values if x is not None], np.float64)
    return float(np.sqrt(np.mean(v * v))) if v.size else float("nan")


def choose_config(fidelity: dict, cost_px: dict, bar: float = FIDELITY_BAR_PP) -> tuple[str, bool]:
    """Pilot rule: the cheapest configuration whose fidelity is at most `bar`; equal cost, smaller fidelity.
    If none passes, the smallest fidelity (second value False)."""
    passing = [c for c in fidelity if fidelity[c] <= bar]
    if passing:
        return min(passing, key=lambda c: (cost_px[c], fidelity[c], c)), True
    return min(fidelity, key=lambda c: (fidelity[c], cost_px[c], c)), False


def choose_final_mode(err_fused: float, err_slow_only: float, gain: float = FINAL_MODE_GAIN_PP) -> str:
    return "slow_only" if err_fused - err_slow_only > gain else "fused"


# ---------------------------------------------------------------- inputs shared by both stages


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def dataset_info():
    from reliable_sem.core import Dataset

    ds = Dataset(DATA)
    info = {r["roi"]: {"specimen": r["specimen"], "dwell_fast": float(r["views"][FAST]["dwell_s"]),
                       "dwell_slow": float(r["views"][SLOW]["dwell_s"]),
                       "shape": tuple(r["crop_yxhw"][2:])} for r in ds.regions}
    return ds, info, e12.region_costs(ds)


def guard_pilot_path(p: Path) -> Path:
    """The pilot reads only inner models and inner caches."""
    parts = Path(p).resolve().relative_to(ROOT).parts
    if parts[0] not in ("cache", "runs") or not any(x.startswith("inner_") for x in parts) or \
            any(x.startswith("outer_") or x.startswith("runs_e1") for x in parts):
        raise SystemExit(f"pilot refuses {p}: inner models and caches only")
    return p


def load_cached(fold_model: str, seed: int, roi: str, view: str) -> np.ndarray:
    p = guard_pilot_path(CACHE / fold_model / f"seed{seed}" / f"{roi}__{view}.npy")
    m = np.load(p, allow_pickle=False)
    if m.dtype != np.float16 or m.shape != (CROP, CROP):
        raise SystemExit(f"{p}: {m.dtype} {m.shape}")
    return m


def pilot_items() -> tuple[list[dict], dict]:
    """The 24 inner rows of E12's inner check with cached maps; checks that the cached maps reproduce the E3 fast
    and fused estimates exactly."""
    ds, info, costs = dataset_info()
    items = e12.load_inner(costs)
    for it in items:
        it["fast_maps"] = [load_cached(it["inner_model"], s, it["roi"], FAST) for s in SEEDS]
        it["slow_maps"] = [load_cached(it["inner_model"], s, it["roi"], SLOW) for s in SEEDS]
        for i, s in enumerate(SEEDS):
            if frac(it["fast_maps"][i]) != it["fast"][i]:
                raise SystemExit(f"{it['item']} seed {s}: cached fast fraction != results/e3* calibration estimate")
            fr, mode = e12.fused_fraction(it["fast_maps"][i], it["slow_maps"][i])
            if fr != it["fused"][i] or mode != it["fused_modes"][i]:
                raise SystemExit(f"{it['item']} seed {s}: fused {fr} ({mode}) != calibration {it['fused'][i]}")
        it["slow_only"] = [frac(m) for m in it["slow_maps"]]
        it["delta_full_pp"] = (e12.mean3(it["slow_only"]) - e12.mean3(it["fast"])) * 100
        it["dwell_slow"] = info[it["roi"]]["dwell_slow"]
    return items, {"dataset": ds, "info": info}


# ---------------------------------------------------------------- GPU helpers


def load_checked_model(runs_root: Path, fold: str, seed: int, predict_rois: list[str], dev, set_name: str | None = None):
    from ours.predict import load_model

    path = runs_root / fold / f"seed{seed}" / "final.pt"
    model, ck = load_model(path, dev)
    guard_checkpoint(ck, fold, seed, predict_rois, set_name)
    return model, path


def guard_checkpoint(ck: dict, fold: str, seed: int, predict_rois: list[str], set_name: str | None = None) -> None:
    """Fold and seed as named; never trained on a field it is about to read; E16/E17 models must record their
    settings, and E17's extra images are checked with E15's guard."""
    if ck["fold"] != fold or ck["seed"] != seed:
        raise SystemExit(f"checkpoint is {ck['fold']} seed {ck['seed']}, expected {fold} seed {seed}")
    trained = set(ck["config"]["training_rois"])
    if trained & set(predict_rois):
        raise SystemExit(f"{fold} seed {seed}: trained on {sorted(trained & set(predict_rois))}; refusing")
    settings = ck.get("settings", {})
    if set_name in ("e16", "e17") and "e16_shells" not in settings:
        raise SystemExit(f"{fold} seed {seed}: not an E16/E17 model (no e16_shells setting)")
    if set_name == "e17" or "e15_extra_file_ids" in settings:
        import e15_extra_images as ex

        ex.check_checkpoint_extras(ck, fold.split("_", 1)[1])


def make_predictor(model, dev, tta_batch: int = 4):
    import torch
    from ours.predict import tta_member_probs

    use_cuda = dev.type == "cuda"

    def model_fn(inp):
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_cuda):
            return model(inp)

    def predict(x_norm: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(x_norm, np.float32))[None, None].to(dev)
            members = tta_member_probs(model_fn, x, tta_batch)[:, 0]
            out = members.mean(0).cpu().numpy().astype(np.float16)
            del x, members
        return out

    return predict


# ---------------------------------------------------------------- pilot


def pilot_crop(items) -> list[dict]:
    """Per (row, configuration): shift, per-seed fast and crop-bound slow window fractions."""
    from reliable_sem.core import Dataset

    ds = Dataset(DATA)
    out = []
    for it in items:
        fast_img, slow_img = ds.image(it["roi"], FAST), ds.image(it["roi"], SLOW)
        for config in CONFIGS:
            windows, _, _ = parse_config(config)
            shift = register(fast_img, slow_img, windows)
            for i, s in enumerate(SEEDS):
                fw = fast_window_fractions(it["fast_maps"][i], windows, shift)
                cw = crop_slow_fractions(it["slow_maps"][i], windows)
                for w, (a, b) in enumerate(zip(fw, cw)):
                    out.append({"item": it["item"], "inner_model": it["inner_model"], "roi": it["roi"], "config": config,
                                "seed": s, "window": w, "dy": shift["dy"], "dx": shift["dx"], "peak": shift["peak"],
                                "shift_ok": shift["ok"], "fast_fraction": a, "slow_fraction_crop": b})
    return out


def pilot_predict(items, device: str = "cuda") -> list[dict]:
    """Real slow window readings of the inner models, every configuration. One model in memory at a time."""
    import gc

    import torch
    from reliable_sem.core import Dataset

    ds = Dataset(DATA)
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    by_model = {}
    for it in items:
        by_model.setdefault(it["inner_model"], []).append(it)
    out, checks = [], []
    images = {}
    for model_fold in sorted(by_model):
        rows = by_model[model_fold]
        rois = sorted({it["roi"] for it in rows})
        for s in SEEDS:
            path = guard_pilot_path(RUNS / model_fold / f"seed{s}" / "final.pt")
            model, _ = load_checked_model(RUNS, model_fold, s, rois, dev)
            predict = make_predictor(model, dev)
            for j, roi in enumerate(rois):
                if roi not in images:
                    images[roi] = (ds.image(roi, FAST), ds.image(roi, SLOW))
                fast_img, slow_img = images[roi]
                if j == 0:  # the same inference as the cache: the fast map must give the cached fraction
                    fresh = predict(normalise_whole(fast_img))
                    cached = load_cached(model_fold, s, roi, FAST)
                    checks.append({"model": f"{model_fold}/seed{s}", "roi": roi, "fresh_fraction": frac(fresh),
                                   "cached_fraction": frac(cached),
                                   "max_abs_diff": float(np.max(np.abs(fresh.astype(np.float32) - cached.astype(np.float32))))})
                for config in CONFIGS:
                    windows, _, _ = parse_config(config)
                    shift = register(fast_img, slow_img, windows)
                    for w, v in enumerate(real_slow_fractions(predict, fast_img, slow_img, config, shift)):
                        out.append({"inner_model": model_fold, "roi": roi, "config": config, "seed": s, "window": w,
                                    "slow_fraction_real": v})
            print(f"{model_fold} seed {s}: {path.relative_to(ROOT)} done", flush=True)
            del model, predict
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    write_csv(OUT / "pilot_inference_check.csv", checks)
    return out


def assemble(items, crop_rows, real_rows=None) -> dict:
    """(item, config) -> per-seed window fractions, shift, D_crop, D_real."""
    acc = {}
    for r in crop_rows:
        key = (r["item"], r["config"])
        a = acc.setdefault(key, {"shift": {"dy": int(r["dy"]), "dx": int(r["dx"]), "peak": float(r["peak"]),
                                           "ok": str(r["shift_ok"]) == "True"},
                                 "fast": {}, "crop": {}, "real": {}})
        a["fast"][(int(r["seed"]), int(r["window"]))] = float(r["fast_fraction"])
        a["crop"][(int(r["seed"]), int(r["window"]))] = float(r["slow_fraction_crop"])
    item_of = {(it["inner_model"], it["roi"]): it["item"] for it in items}
    for r in real_rows or []:
        key = (item_of[(r["inner_model"], r["roi"])], r["config"])
        acc[key]["real"][(int(r["seed"]), int(r["window"]))] = float(r["slow_fraction_real"])
    out = {}
    for key, a in acc.items():
        k = 1 + max(w for _, w in a["fast"])

        def grid(d):
            return [[d[(s, w)] for w in range(k)] for s in SEEDS] if len(d) == k * len(SEEDS) else None

        fast, crop, real = grid(a["fast"]), grid(a["crop"]), grid(a["real"])
        out[key] = {"shift": a["shift"], "fast_w": fast, "crop": rescan_difference(crop, fast),
                    "real": rescan_difference(real, fast) if real else None}
    return out


def final_fractions(it: dict, mode: str) -> list[float]:
    return list(it["fused"]) if mode == "fused" else list(it["slow_only"])


def rule_items(items, readings, config: str, mode: str, reader: str) -> list[dict]:
    windows, _, _ = parse_config(config)
    out = []
    for it in items:
        rd = readings[(it["item"], config)]
        diff = rd[reader]
        out.append({**{k: it[k] for k in ("specimen", "fold", "roi", "item", "inner_model", "fast", "reference",
                                          "cost_fast", "cost_slow", "delta_full_pp", "fused", "slow_only")},
                    "config": config, "final_mode": mode, "final": final_fractions(it, mode),
                    "D_pp": diff["D_pp"], "d_w": diff["d_w"], "se_pp": diff["se_pp"], "shift": rd["shift"],
                    "cost_windows": window_cost(it["dwell_slow"], windows)})
    return out


def f2(x) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"


def pilot_report(items, readings) -> str:
    cost_px = {c: scanned_pixels(parse_config(c)[0]) for c in CONFIGS}
    reach = [it for it in items if e12.range_pp(it["fast"]) <= TAU]
    fid, fid15, samp, reader = {}, {}, {}, {}
    for c in CONFIGS:
        fid[c] = rms([readings[(it["item"], c)]["real"]["D_pp"] - it["delta_full_pp"] for it in items])
        fid15[c] = rms([readings[(it["item"], c)]["real"]["D_pp"] - it["delta_full_pp"] for it in reach])
        samp[c] = rms([readings[(it["item"], c)]["crop"]["D_pp"] - it["delta_full_pp"] for it in items])
        reader[c] = rms([readings[(it["item"], c)]["real"]["D_pp"] - readings[(it["item"], c)]["crop"]["D_pp"]
                         for it in items])
    chosen, passed = choose_config(fid, cost_px)
    err = {}
    for mode in FINAL_MODES:
        err[mode] = e12.metrics(always([{**it, "final": final_fractions(it, mode)} for it in items], True),
                                "specimen")["mae_all_pp"]
    mode = choose_final_mode(err["fused"], err["slow_only"])

    def run(config, rd="real", md=mode):
        its = rule_items(items, readings, config, md, rd)
        return its, apply_e18(its)

    lines = [
        "# E18 pilot: partial slow rescan on the inner rows (training specimens only)", "",
        f"Run {dt.datetime.now().astimezone().isoformat(timespec='minutes')}. Rules: `logs/e18_choices_before_run.md` "
        "Part 1 (written before any window number). 24 inner rows of E12's inner check: each field read by the three "
        "inner models (seeds 0-2) trained on one other specimen; cached full maps (`cache/probs/inner_*`) and real "
        "window readings by the same models (`runs/inner_*`). No outer map and no E15/E16/E17 model was used.", "",
        f"Margin 2.5 pp, tau 2.5 pp. Bad row: fast estimate (mean of three) more than 5 pp off. Beam: dwell x pixels "
        "over the fast scan's. Error: starter `summarize()` weighting (fields within a calibration specimen, then "
        "specimens), forced answer.", "",
        "## 1. Choice of the configuration (no label used)", "",
        "Fidelity = RMS over 24 rows of (D_real - Delta_full); Delta_full = full slow minus full fast fraction, "
        "three-seed means. Sampling = RMS(D_crop - Delta_full), crop = slow window cut from the full slow map. "
        "Reader = RMS(D_real - D_crop).", "",
        "| Configuration | Scanned px | Window beam, Nital / Vilella (x fast) | Fidelity, 24 rows | Fidelity, 15 rows reaching the rescan | Sampling | Reader |",
        "|---|---|---|---|---|---|---|"]
    for c in sorted(CONFIGS, key=lambda c: (cost_px[c], c)):
        mark = " **chosen**" if c == chosen else ""
        lines.append(f"| {c}{mark} | {cost_px[c]:,} | {cost_px[c] * 10 / (0.3 * CROP * CROP):.2f} / "
                     f"{cost_px[c] * 10 / (0.5 * CROP * CROP):.2f} | {f2(fid[c])} | {f2(fid15[c])} | {f2(samp[c])} | "
                     f"{f2(reader[c])} |")
    lines += ["", f"Rule: cheapest with fidelity <= {FIDELITY_BAR_PP} pp. Chosen: **{chosen}** "
                  f"({'meets' if passed else 'does NOT meet'} the bar).", "",
              "## 2. Estimate after a full slow scan", "",
              f"Always-slow error over the 24 rows, three-seed mean: fused {f2(err['fused'])} pp, slow-only "
              f"{f2(err['slow_only'])} pp. Rule: slow-only only if lower by more than {FINAL_MODE_GAIN_PP} pp. "
              f"Chosen: **{mode}**.", ""]

    # 3. all configurations, label-based (reported, not used for the choice)
    lines += ["## 3. Every configuration on the 24 rows (real windows, final estimate as chosen)", "",
              "| Configuration | Rescans | Flagged | Bad caught by rescan | False alarms | Wrong accepts | Accepted | "
              "Error, all (pp) | Beam (x fast) | Full slow scans |", "|---|---|---|---|---|---|---|---|---|---|"]
    per_config = {}
    for c in sorted(CONFIGS, key=lambda c: (cost_px[c], c)):
        its, rows = run(c)
        m = e18_metrics(rows)
        per_config[c] = (its, rows, m)
        lines.append(f"| {c}{' **chosen**' if c == chosen else ''} | {m['rescans']} | {m['flagged']} | "
                     f"{m['bad_caught_by_rescan']} of {m['bad_reaching_rescan']} | {m['false_alarms']} | "
                     f"{m['wrong_accepts']} | {m['n_accepted']}/{m['n']} | {f2(m['mae_all_pp'])} | {f2(m['raw_beam'])} | "
                     f"{m['slow_scans']} |")

    its, rows, m = per_config[chosen]
    _, crop_rows = run(chosen, "crop")
    mc = e18_metrics(crop_rows)
    e12_rows = apply_e12(its)
    me12 = e12.metrics(e12_rows, "specimen")
    me12f = e12.metrics(apply_e12([{**it, "final": it["fused"]} for it in its]), "specimen")
    m_slow, m_fast = e12.metrics(always(its, True), "specimen"), e12.metrics(always(its, False), "specimen")
    m_slowf = e12.metrics(always([{**it, "final": it["fused"]} for it in its], True), "specimen")
    slow_counts = {}
    for r in rows:
        slow_counts[r["specimen"]] = slow_counts.get(r["specimen"], 0) + int(r["slow_scan"])
    rnd = random_control(its, slow_counts)
    lines += ["", f"## 4. Chosen design ({chosen}, final {mode}) next to the controls", "",
              "| Policy | Wrong accepts | Accepted | Error, all (pp) | Error, accepted (pp) | Beam (x fast) | Full slow scans |",
              "|---|---|---|---|---|---|---|",
              f"| **E18, real windows** | {m['wrong_accepts']} | {m['n_accepted']}/24 | {f2(m['mae_all_pp'])} | "
              f"{f2(m['mae_accepted_pp'])} | {f2(m['raw_beam'])} | {m['slow_scans']} |",
              f"| E18, crop bound (optimistic) | {mc['wrong_accepts']} | {mc['n_accepted']}/24 | {f2(mc['mae_all_pp'])} | "
              f"{f2(mc['mae_accepted_pp'])} | {f2(mc['raw_beam'])} | {mc['slow_scans']} |",
              f"| E12, same final estimate ({mode}) | {me12['wrong_accepts']} | {me12['n_accepted']}/24 | "
              f"{f2(me12['mae_all_pp'])} | {f2(me12['mae_accepted_pp'])} | {f2(me12['raw_beam'])} | {me12['slow_scans']} |",
              f"| E12 as published (fused) | {me12f['wrong_accepts']} | {me12f['n_accepted']}/24 | "
              f"{f2(me12f['mae_all_pp'])} | {f2(me12f['mae_accepted_pp'])} | {f2(me12f['raw_beam'])} | {me12f['slow_scans']} |",
              f"| Always slow ({mode}) | {m_slow['wrong_accepts']} | 24/24 | {f2(m_slow['mae_all_pp'])} | "
              f"{f2(m_slow['mae_accepted_pp'])} | {f2(m_slow['raw_beam'])} | 24 |",
              f"| Always slow (fused) | {m_slowf['wrong_accepts']} | 24/24 | {f2(m_slowf['mae_all_pp'])} | "
              f"{f2(m_slowf['mae_accepted_pp'])} | {f2(m_slowf['raw_beam'])} | 24 |",
              f"| Always fast | {m_fast['wrong_accepts']} | 24/24 | {f2(m_fast['mae_all_pp'])} | "
              f"{f2(m_fast['mae_accepted_pp'])} | 1.00 | 0 |",
              f"| Same full slow scans per specimen, random rows ({rnd['n_assignments']} assignments"
              f"{'' if rnd['exhaustive'] else ', sampled'}) | {f2(rnd['wrong_accepts_mean'])} "
              f"({rnd['wrong_accepts_min']:.0f} to {rnd['wrong_accepts_max']:.0f}) | 24/24 | {f2(rnd['mae_all_pp_mean'])} "
              f"({f2(rnd['mae_all_pp_min'])} to {f2(rnd['mae_all_pp_max'])}) | | {f2(rnd['raw_beam_mean'])} | "
              f"{rnd['slow_scans_mean']:.0f} |", "",
              f"Bad rows: {m['bad_rows']} of 24; caught by the range (step 1): {m['bad_caught_by_range']}; reaching the "
              f"rescan: {m['bad_reaching_rescan']}; caught by the rescan: {m['bad_caught_by_rescan']}. False alarms: "
              f"{m['false_alarms']}. Crop bound: caught {mc['bad_caught_by_rescan']}, false alarms {mc['false_alarms']}.", ""]

    lines += ["## 5. Rows (chosen design; pp; error = estimate - label)", "",
              "| Inner model | Field | Fast range | Fast error | Delta_full | D crop | D real | SE | Corrected error | "
              "Decision | Final error | Shift |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    crop_by = {r["item"]: r for r in crop_rows}
    for r in sorted(rows, key=lambda r: (r["inner_model"], r["roi"])):
        lines.append(f"| {r['inner_model'].replace('inner_', '')} | {r['roi']} | {f2(r['fast_range_pp'])} | "
                     f"{r['fast_signed_error_pp']:+.2f}{' (bad)' if r['bad_fast'] else ''} | {r['delta_full_pp']:+.2f} | "
                     f"{crop_by[r['item']]['D_pp']:+.2f} | {r['D_pp']:+.2f} | {f2(r['se_pp'])} | "
                     f"{r['corrected_signed_error_pp']:+.2f} | {r['decision']} | {r['signed_error_pp']:+.2f} | "
                     f"{r['shift_dy']},{r['shift_dx']}{'' if r['shift_ok'] else ' (failed)'} |")
    corr = [r for r in rows if r["rescanned"]]
    lines += ["", f"Corrected estimate (fast + D), rows reaching the rescan ({len(corr)}): mean |error| "
                  f"{f2(float(np.mean([abs(r['corrected_signed_error_pp']) for r in corr])))} pp against "
                  f"{f2(float(np.mean([abs(r['fast_signed_error_pp']) for r in corr])))} pp for the fast estimate; "
                  f"within 2 SE of the label: {sum(abs(r['corrected_signed_error_pp']) <= 2 * r['se_pp'] for r in corr)} of {len(corr)}.", ""]
    write_csv(OUT / "pilot_rows.csv", rows)
    write_csv(OUT / "pilot_configs.csv", [{"config": c, "scanned_px": cost_px[c], "fidelity_24_pp": fid[c],
                                            "fidelity_15_pp": fid15[c], "sampling_pp": samp[c], "reader_pp": reader[c],
                                            **{k: v for k, v in per_config[c][2].items()}} for c in CONFIGS])
    (OUT / "pilot_choice.json").write_text(json.dumps({"config": chosen, "config_meets_bar": passed,
                                                       "final_mode": mode, "error_fused_pp": err["fused"],
                                                       "error_slow_only_pp": err["slow_only"]}, indent=2) + "\n",
                                           encoding="utf-8")
    return "\n".join(lines) + "\n"


def run_pilot(part: str, device: str) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    items, _ = pilot_items()
    print(f"pilot: {len(items)} inner rows; cached fast and fused estimates match results/e3*", flush=True)
    if part == "crop":
        write_csv(OUT / "pilot_windows_crop.csv", pilot_crop(items))
        print(f"wrote {OUT / 'pilot_windows_crop.csv'}", flush=True)
    elif part == "predict":
        write_csv(OUT / "pilot_windows_real.csv", pilot_predict(items, device))
        print(f"wrote {OUT / 'pilot_windows_real.csv'}", flush=True)
    elif part == "report":
        readings = assemble(items, read_csv(OUT / "pilot_windows_crop.csv"), read_csv(OUT / "pilot_windows_real.csv"))
        (OUT / "pilot.md").write_text(pilot_report(items, readings), encoding="utf-8")
        print(f"wrote {OUT / 'pilot.md'}", flush=True)
    else:
        raise SystemExit(part)
    return 0


# ---------------------------------------------------------------- main stage (not run by the pilot)


def main_field_items(fields: list[dict], maps: dict, readers: dict, config: str, mode: str) -> list[dict]:
    """fields: dicts roi, specimen, fold, fast_img, slow_img, reference, cost_fast, cost_slow, dwell_slow.
    maps[(fold, seed, roi)] = (fast_map, slow_map); readers[(fold, seed)] = predict function.
    Returns rule items for apply_e18 / apply_e12."""
    windows, _, _ = parse_config(config)
    items = []
    for f in fields:
        shift = register(f["fast_img"], f["slow_img"], windows)
        fast_fr, fused, slow_only, fast_w, slow_w = [], [], [], [], []
        for s in SEEDS:
            fm, sm = maps[(f["fold"], s, f["roi"])]
            fast_fr.append(frac(fm))
            fused.append(e12.fused_fraction(fm, sm)[0])
            slow_only.append(frac(sm))
            fast_w.append(fast_window_fractions(fm, windows, shift))
        if e12.range_pp(fast_fr) <= TAU:  # windows are read only where the rule asks for them
            for s in SEEDS:
                slow_w.append(real_slow_fractions(readers[(f["fold"], s)], f["fast_img"], f["slow_img"], config, shift))
            diff = rescan_difference(slow_w, fast_w)
        else:
            diff = {"D_pp": None, "d_w": None, "se_pp": None}
        items.append({"specimen": f["specimen"], "fold": f["fold"], "roi": f["roi"], "item": f["roi"],
                      "config": config, "final_mode": mode, "fast": fast_fr,
                      "final": fused if mode == "fused" else slow_only, "fused": fused, "slow_only": slow_only,
                      "reference": f["reference"], "cost_fast": f["cost_fast"], "cost_slow": f["cost_slow"],
                      "cost_windows": window_cost(f["dwell_slow"], windows), "shift": shift,
                      "delta_full_pp": (e12.mean3(slow_only) - e12.mean3(fast_fr)) * 100, **diff})
    return items


def heldout_references() -> tuple[dict, dict]:
    """The 12 held-out fields from results/e3/heldout.csv (no label file is opened): roi -> reference fraction,
    and (roi, seed) -> the starter-only outer models' fast estimate (to check the fresh inference)."""
    ref, fast = {}, {}
    for r in read_csv(ROOT / "results/e3/heldout.csv"):
        ref.setdefault(r["roi"], set()).add(float(r["reference_fraction"]))
        if r["state"] == FAST:
            fast[(r["roi"], int(r["seed"]))] = float(r["estimate"])
    if len(ref) != 12 or any(len(v) != 1 for v in ref.values()):
        raise SystemExit("results/e3/heldout.csv: expected one reference per field, 12 fields")
    return {k: v.pop() for k, v in ref.items()}, fast


def main_rows_for_set(set_name: str, fields_by_fold: dict, load_reader, config: str, mode: str) -> list[dict]:
    """fields_by_fold: fold -> field dicts (roi, specimen, fold, fast_img, slow_img, reference, cost_fast,
    cost_slow, dwell_slow). load_reader(fold, seed) -> predict function (normalised image -> map), loaded once per
    model. Full fast and slow maps and the windows are all read by the same three models of the fold."""
    rows = []
    for fold in sorted(fields_by_fold):
        fields = fields_by_fold[fold]
        maps, readers = {}, {}
        for s in SEEDS:
            predict = load_reader(fold, s)
            for f in fields:
                maps[(fold, s, f["roi"])] = (predict(normalise_whole(f["fast_img"])), predict(normalise_whole(f["slow_img"])))
            readers[(fold, s)] = predict
        items = main_field_items(fields, maps, readers, config, mode)
        rows.extend({**r, "set": set_name} for r in apply_e18(items))
        del maps, readers
    return rows


def run_main(device: str, sets=tuple(MAIN_SETS)) -> int:
    import gc

    import torch
    from ours.common import resolve_fold

    if CHOSEN_CONFIG is None or CHOSEN_FINAL_MODE is None:
        raise SystemExit("the design is not fixed yet (CHOSEN_CONFIG / CHOSEN_FINAL_MODE)")
    if (OUT / "main_rows.csv").exists():
        raise SystemExit(f"{OUT / 'main_rows.csv'} exists: the main stage runs once")
    ds, info, costs = dataset_info()
    refs, starter_fast = heldout_references()
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    fields_by_fold = {}
    for specimen in sorted({v["specimen"] for v in info.values()}):
        fold = f"outer_{specimen}"
        fields_by_fold[fold] = [{"roi": roi, "specimen": specimen, "fold": fold, "fast_img": ds.image(roi, FAST),
                                 "slow_img": ds.image(roi, SLOW), "reference": refs[roi], "cost_fast": costs[roi][1],
                                 "cost_slow": costs[roi][2], "dwell_slow": info[roi]["dwell_slow"]}
                                for roi in resolve_fold(ds, fold).predict_rois]
    all_rows = []
    for set_name in sets:
        runs_root = ROOT / MAIN_SETS[set_name]

        def load_reader(fold, seed, runs_root=runs_root, set_name=set_name):
            rois = [f["roi"] for f in fields_by_fold[fold]]
            model, _ = load_checked_model(runs_root, fold, seed, rois, dev, set_name)
            return make_predictor(model, dev)

        all_rows.extend(main_rows_for_set(set_name, fields_by_fold, load_reader, CHOSEN_CONFIG, CHOSEN_FINAL_MODE))
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"{set_name}: done", flush=True)
    write_csv(OUT / "main_rows.csv", all_rows)
    check = [abs(r[f"fast_fraction_seed{s}"] - starter_fast[(r["roi"], s)]) for r in all_rows
             if r["set"] == "starter" for s in SEEDS]
    lines = ["# E18 main run: 12 held-out fields", "",
             f"Design fixed in `logs/e18_choices_before_run.md` Part 2: {CHOSEN_CONFIG}, final {CHOSEN_FINAL_MODE}, "
             f"margin {MARGIN_PP} pp, tau {TAU} pp. Post hoc: the whole-field fast and slow errors of these fields "
             "were known before the design was fixed.", "",
             f"Inference check: starter-only fresh fast fractions against results/e3/heldout.csv, largest difference "
             f"{max(check) if check else float('nan'):.3g}.", ""]
    for set_name in sets:
        lines += main_lines_from_rows(set_name, [r for r in all_rows if r["set"] == set_name])
    (OUT / "main.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


def items_from_rows(rows: list[dict]) -> list[dict]:
    """Rebuild rule items from scored rows (fast and final fractions, D, costs)."""
    out = []
    for r in rows:
        final = [r[f"final_fraction_seed{s}"] for s in SEEDS]
        out.append({"specimen": r["specimen"], "fold": r["fold"], "roi": r["roi"], "item": r["item"],
                    "fast": [r[f"fast_fraction_seed{s}"] for s in SEEDS],
                    "final": None if any(v is None for v in final) else final, "D_pp": r["D_pp"],
                    **{k: ([r[f"{k}_fraction_seed{s}"] for s in SEEDS] if r.get(f"{k}_fraction_seed0") is not None
                           else None) for k in FINAL_MODES},
                    "reference": r["reference_fraction"], "cost_fast": r["cost_fast"], "cost_slow": r["cost_slow"],
                    "cost_windows": r["cost_windows"] if r["rescanned"] else None})
    return out


def main_lines_from_rows(set_name: str, rows: list[dict]) -> list[str]:
    m = e18_metrics(rows)
    its = items_from_rows(rows)
    me12 = e12.metrics(apply_e12(its), "specimen")
    fused_its = [{**it, "final": it["fused"]} for it in its if it.get("fused")]
    me12f = e12.metrics(apply_e12(fused_its), "specimen") if len(fused_its) == len(its) else None
    m_slow, m_fast = e12.metrics(always(its, True), "specimen"), e12.metrics(always(its, False), "specimen")
    m_slowf = e12.metrics(always(fused_its, True), "specimen") if me12f else None
    slow_counts = {}
    for r in rows:
        slow_counts[r["specimen"]] = slow_counts.get(r["specimen"], 0) + int(r["slow_scan"])
    rnd = random_control(its, slow_counts)
    extra = [] if me12f is None else [
        f"| E12 as published (fused) | {me12f['wrong_accepts']} | {me12f['n_accepted']}/{me12f['n']} | "
        f"{f2(me12f['mae_all_pp'])} | {f2(me12f['raw_beam'])} | {me12f['slow_scans']} |",
        f"| Always slow (fused) | {m_slowf['wrong_accepts']} | {m_slowf['n']}/{m_slowf['n']} | "
        f"{f2(m_slowf['mae_all_pp'])} | {f2(m_slowf['raw_beam'])} | {m_slowf['slow_scans']} |"]
    lines = [f"## {set_name}", "",
             "| Policy | Wrong accepts | Accepted | Error, all (pp) | Beam (x fast) | Full slow scans |",
             "|---|---|---|---|---|---|",
             f"| E18 | {m['wrong_accepts']} | {m['n_accepted']}/{m['n']} | {f2(m['mae_all_pp'])} | {f2(m['raw_beam'])} | {m['slow_scans']} |",
             f"| E12 (same final estimate) | {me12['wrong_accepts']} | {me12['n_accepted']}/{me12['n']} | "
             f"{f2(me12['mae_all_pp'])} | {f2(me12['raw_beam'])} | {me12['slow_scans']} |",
             f"| Always slow | {m_slow['wrong_accepts']} | {m_slow['n']}/{m_slow['n']} | {f2(m_slow['mae_all_pp'])} | "
             f"{f2(m_slow['raw_beam'])} | {m_slow['slow_scans']} |",
             *extra,
             f"| Always fast | {m_fast['wrong_accepts']} | {m_fast['n']}/{m_fast['n']} | {f2(m_fast['mae_all_pp'])} | 1.00 | 0 |",
             f"| Same full slow scans per specimen, random fields ({rnd['n_assignments']}) | {f2(rnd['wrong_accepts_mean'])} | "
             f"{m['n']}/{m['n']} | {f2(rnd['mae_all_pp_mean'])} | {f2(rnd['raw_beam_mean'])} | {rnd['slow_scans_mean']:.0f} |",
             "", f"Bad fast fields {m['bad_rows']}; caught by the range {m['bad_caught_by_range']}; by the rescan "
             f"{m['bad_caught_by_rescan']} of {m['bad_reaching_rescan']}; false alarms {m['false_alarms']}; near misses "
             f"(accepted, 3-5 pp) {m['near_misses']}.", "",
             "| Field | Fast range | Fast error | D | SE | Corrected error | Decision | Final error |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['roi']} | {f2(r['fast_range_pp'])} | {r['fast_signed_error_pp']:+.2f} | {f2(r['D_pp'])} | "
                     f"{f2(r['se_pp'])} | {f2(r['corrected_signed_error_pp'])} | {r['decision']} | {r['signed_error_pp']:+.2f} |")
    return lines + [""]


# ---------------------------------------------------------------- command line


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=("pilot", "main"), required=True)
    ap.add_argument("--part", choices=("crop", "predict", "report"), default="crop")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--confirm-main-run", action="store_true",
                    help="the main stage runs only with this flag, once, after the design is fixed and reviewed")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    a = parse_args(argv)
    if a.stage == "pilot":
        return run_pilot(a.part, a.device)
    if not a.confirm_main_run:
        raise SystemExit("--stage main needs --confirm-main-run (run once, after review)")
    return run_main(a.device)


if __name__ == "__main__":
    sys.exit(main())
