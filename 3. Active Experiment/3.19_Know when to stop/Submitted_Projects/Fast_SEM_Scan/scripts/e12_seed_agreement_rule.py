"""E12: seed-agreement stop rule with nothing fitted (post hoc exploration).

Choices fixed before this was run: logs/e12_choices_before_run.md.

Three trainings of the fold's model (seeds 0, 1, 2).
1. Fast BSE (bse_low): estimate = mean of the three fractions. Accept if their range
   (max - min, pp) is at most tau; otherwise request bse_high.
2. After bse_high: per seed, the fused bse_low+bse_high fraction exactly as in the "always slow
   BSE (fused)" control (ours.fuse.fuse_views, bse_low as reference). Estimate = mean of the three
   fused fractions. Accept if their range is at most tau; otherwise abstain.
Same tau at both steps; tau swept over TAUS. Nothing is fitted; no model is run.
The rule itself (mean3, range_pp, decide, charged, fused_fraction) is in src/ours/agreement.py,
shared with the one-field tool (python -m ours.measure); this script applies it to the sets.

Sets, in this order: (a) inner cross-fit rows (results/e3*/calibration.csv, inner seeds 0-2);
(b) the other-microscope images (results/other_sem/roi_results.csv; fused maps from the cached
cache/other_sem/<sem>/seed<k>/<file_id>.npy); (c) the 12 held-out fields (results/e3/heldout.csv).
Costs: dwell x crop pixels per view; a field that gets the slow scan pays fast + slow.

    .venv/Scripts/python.exe scripts/e12_seed_agreement_rule.py    # writes results/e12_seed_agreement_rule/
                                                                   # (row CSVs, sweep.csv, summary.md)
    .venv/Scripts/python.exe scripts/e12_verify.py                 # independent check of the 12-field numbers
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ours import fuse  # noqa: E402  (imported, not copied)
from ours.agreement import (  # noqa: E402  (the rule itself, shared with the one-field tool ours.measure)
    FAST, FUSED, NAMED_TAU, SEEDS, SLOW, charged, decide, fused_fraction, mean3, range_pp)
from reliable_sem.benchmark import summarize  # noqa: E402
from reliable_sem.core import Dataset  # noqa: E402

TOLERANCE_PP = 5.0
NEAR_MISS_LOW_PP = 3.0  # near miss: accepted with 3 < error <= 5 pp
TAUS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
E3_DIRS = {0: Path("results/e3"), 1: Path("results/e3_seed1"), 2: Path("results/e3_seed2")}
OTHER = Path("results/other_sem/roi_results.csv")
OTHER_CACHE = Path("cache/other_sem")
SEM_SLUG = {"Helios G4 PFIB CXe": "helios_g4_pfib", "Zeiss Gemini": "zeiss_gemini", "VEGA3 XMH": "vega3_xmh"}
SEM_ORDER = ("Helios G4 PFIB CXe", "Zeiss Gemini", "VEGA3 XMH")
DATA = Path("data/processed")

ROW_FIELDS = (
    "set", "tau_pp", "specimen", "fold", "roi", "item", "inner_model", "sem",
    *(f"fast_fraction_seed{s}" for s in SEEDS), "fast_estimate", "fast_range_pp",
    *(f"fused_fraction_seed{s}" for s in SEEDS), *(f"fused_mode_seed{s}" for s in SEEDS),
    "fused_estimate", "fused_range_pp",
    "decision", "stage", "accepted", "slow_scan", "final_estimate", "reference_fraction",
    "error_pp", "signed_error_pp", "cost_fast", "cost_slow", "cost_charged",
)


# ---------------------------------------------------------------- the rule (ours.agreement) applied to a set


def apply_rule(items: list[dict], tau: float, set_name: str) -> list[dict]:
    """items: dicts with fast (3 fractions), fused (3 fractions or None), fused_modes, reference,
    cost_fast, cost_slow and identifying keys. Returns one scored row per item."""
    rows = []
    for it in items:
        d = decide(it["fast"], it["fused"], tau)
        est = d["final_estimate"]
        fused = it["fused"] or [None] * len(SEEDS)
        modes = it.get("fused_modes") or [None] * len(SEEDS)
        rows.append({
            "set": set_name, "tau_pp": tau, "specimen": it["specimen"], "fold": it.get("fold"), "roi": it["roi"],
            "item": it.get("item", it["roi"]), "inner_model": it.get("inner_model"), "sem": it.get("sem"),
            **{f"fast_fraction_seed{s}": it["fast"][i] for i, s in enumerate(SEEDS)},
            "fast_estimate": d["fast_estimate"], "fast_range_pp": d["fast_range_pp"],
            **{f"fused_fraction_seed{s}": fused[i] for i, s in enumerate(SEEDS)},
            **{f"fused_mode_seed{s}": modes[i] for i, s in enumerate(SEEDS)},
            "fused_estimate": d["fused_estimate"], "fused_range_pp": d["fused_range_pp"],
            "decision": d["decision"], "stage": d["stage"], "accepted": d["accepted"], "slow_scan": d["slow_scan"],
            "final_estimate": est, "reference_fraction": it["reference"],
            "error_pp": abs(est - it["reference"]) * 100, "signed_error_pp": (est - it["reference"]) * 100,
            "cost_fast": it["cost_fast"], "cost_slow": it["cost_slow"],
            "cost_charged": charged(it["cost_fast"], it["cost_slow"], d["slow_scan"]),
        })
    return rows


def metrics(rows: list[dict], weighting: str) -> dict:
    """weighting 'specimen': the starter's summarize() (fields within a specimen, then specimens);
    'image': plain mean over rows (as E11 for the other-microscope images)."""
    n = len(rows)
    acc = [r for r in rows if r["accepted"]]
    if weighting == "specimen":
        def starter(forced):
            return summarize([{"policy": "p", "specimen": r["specimen"], "error_pp": r["error_pp"], "iou": None,
                               "accepted": True if forced else bool(r["accepted"]),
                               "cost_proxy": r["cost_charged"]} for r in rows], TOLERANCE_PP)["p"]
        g, f = starter(False), starter(True)
        coverage, mae_acc, mae_all = g["coverage"], g["mae_pp"], f["mae_pp"]
    elif weighting == "image":
        coverage = len(acc) / n
        mae_all = float(np.mean([r["error_pp"] for r in rows]))
        mae_acc = float(np.mean([r["error_pp"] for r in acc])) if acc else None
    else:
        raise ValueError(weighting)
    near = [r for r in acc if NEAR_MISS_LOW_PP < r["error_pp"] <= TOLERANCE_PP]
    return {
        "n": n, "n_accepted": len(acc), "coverage": coverage,
        "wrong_accepts": sum(r["error_pp"] > TOLERANCE_PP for r in acc),
        "mae_all_pp": mae_all, "mae_accepted_pp": mae_acc,
        "raw_beam": sum(r["cost_charged"] for r in rows) / sum(r["cost_fast"] for r in rows),
        "slow_scans": sum(bool(r["slow_scan"]) for r in rows),
        "accepted_step1": sum(r["accepted"] and r["stage"] == 1 for r in rows),
        "accepted_step2": sum(r["accepted"] and r["stage"] == 2 for r in rows),
        "abstained": n - len(acc),
        "near_misses": len(near),
        "outside_5pp_all": sum(r["error_pp"] > TOLERANCE_PP for r in rows),
    }


# ---------------------------------------------------------------- inputs


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def region_costs(dataset: Dataset) -> dict:
    """roi -> (specimen, fast cost, slow cost): dwell_s * 1e6 * crop pixels (the starter's Replay proxy)."""
    out = {}
    for r in dataset.regions:
        px = r["crop_yxhw"][2] * r["crop_yxhw"][3]
        out[r["roi"]] = (r["specimen"], float(r["views"][FAST]["dwell_s"]) * 1e6 * px,
                         float(r["views"][SLOW]["dwell_s"]) * 1e6 * px)
    return out


def load_main(costs: dict) -> list[dict]:
    """The 12 held-out fields: per-seed fast and fused fractions of the outer models (results/e3)."""
    rows = read_csv(E3_DIRS[0] / "heldout.csv")
    est = defaultdict(dict)  # (roi, state) -> seed -> (estimate, mode)
    ref = {}
    for r in rows:
        if r["state"] in (FAST, FUSED):
            est[(r["roi"], r["state"])][int(r["seed"])] = (float(r["estimate"]), r["mode"])
            ref.setdefault(r["roi"], set()).add(float(r["reference_fraction"]))
    for seed in (1, 2):  # the D2 runs read the same outer maps: their estimates must be identical
        for r in read_csv(E3_DIRS[seed] / "heldout.csv"):
            if r["state"] in (FAST, FUSED) and float(r["estimate"]) != est[(r["roi"], r["state"])][seed][0]:
                raise SystemExit(f"{E3_DIRS[seed]}: {r['roi']} {r['state']} differs from results/e3 seed {seed}")
    items = []
    for roi in sorted(ref):
        if len(ref[roi]) != 1:
            raise SystemExit(f"{roi}: the seeds disagree on the reference fraction")
        fast, fused = est[(roi, FAST)], est[(roi, FUSED)]
        if sorted(fast) != list(SEEDS) or sorted(fused) != list(SEEDS):
            raise SystemExit(f"{roi}: seeds {sorted(fast)} / {sorted(fused)}")
        specimen, c_fast, c_slow = costs[roi]
        items.append({"specimen": specimen, "fold": f"outer_{specimen}", "roi": roi,
                      "fast": [fast[s][0] for s in SEEDS], "fused": [fused[s][0] for s in SEEDS],
                      "fused_modes": [fused[s][1] for s in SEEDS], "reference": ref[roi].pop(),
                      "cost_fast": c_fast, "cost_slow": c_slow})
    if len(items) != 12:
        raise SystemExit(f"expected 12 held-out fields, got {len(items)}")
    return items


def check_fusion_on_main(main_items: list[dict], cache_root=Path("cache/probs")) -> int:
    """fused_fraction() on the cached outer maps of the 12 fields must give results/e3's per-seed
    bse_low+bse_high estimates exactly (the same fusion is then used on the other microscopes)."""
    n = 0
    for it in main_items:
        for i, seed in enumerate(SEEDS):
            d = cache_root / it["fold"] / f"seed{seed}"
            fr, mode = fused_fraction(np.load(d / f"{it['roi']}__{FAST}.npy", allow_pickle=False),
                                      np.load(d / f"{it['roi']}__{SLOW}.npy", allow_pickle=False))
            if fr != it["fused"][i] or mode != it["fused_modes"][i]:
                raise SystemExit(f"{it['roi']} seed {seed}: fused {fr} ({mode}) != results/e3 "
                                 f"{it['fused'][i]} ({it['fused_modes'][i]})")
            n += 1
    return n


def load_inner(costs: dict) -> list[dict]:
    """24 cross-fit rows: (fold, calibration field, inner model), inner seeds 0, 1, 2."""
    est = defaultdict(dict)
    meta = {}
    for seed, d in E3_DIRS.items():
        for r in read_csv(d / "calibration.csv"):
            if r["state"] not in (FAST, FUSED):
                continue
            key = (r["fold"], r["roi"], r["inner_model"])
            if seed in est[(key, r["state"])]:
                raise SystemExit(f"{d}: duplicate row {key} {r['state']}")
            est[(key, r["state"])][seed] = (float(r["estimate"]), r["mode"])
            m = (r["calibration_specimen"], float(r["reference_fraction"]))
            if meta.setdefault(key, m) != m:
                raise SystemExit(f"{key}: calibration specimen or reference differs between inner seeds")
    items = []
    for key in sorted(meta):
        fold, roi, inner_model = key
        fast, fused = est[(key, FAST)], est[(key, FUSED)]
        if sorted(fast) != list(SEEDS) or sorted(fused) != list(SEEDS):
            raise SystemExit(f"{key}: inner seeds {sorted(fast)} / {sorted(fused)}")
        specimen, c_fast, c_slow = costs[roi]
        if specimen != meta[key][0]:
            raise SystemExit(f"{key}: specimen mismatch")
        items.append({"specimen": specimen, "fold": fold, "roi": roi, "item": f"{fold}:{roi}",
                      "inner_model": inner_model, "fast": [fast[s][0] for s in SEEDS],
                      "fused": [fused[s][0] for s in SEEDS], "fused_modes": [fused[s][1] for s in SEEDS],
                      "reference": meta[key][1], "cost_fast": c_fast, "cost_slow": c_slow})
    if len(items) != 24:
        raise SystemExit(f"expected 24 inner cross-fit rows, got {len(items)}")
    return items


def other_images() -> dict:
    """file_id -> {'meta': first seed's row, 'fraction': [3], 'reference': float}."""
    by_file = defaultdict(dict)
    for r in read_csv(OTHER):
        by_file[int(r["file_id"])][int(r["seed"])] = r
    out = {}
    for fid, per_seed in by_file.items():
        if sorted(per_seed) != list(SEEDS):
            raise SystemExit(f"file {fid}: seeds {sorted(per_seed)}")
        refs = {float(per_seed[s]["reference_fraction"]) for s in SEEDS}
        if len(refs) != 1:
            raise SystemExit(f"file {fid}: the seeds disagree on the reference fraction")
        out[fid] = {"meta": per_seed[0], "fraction": [float(per_seed[s]["predicted_fraction"]) for s in SEEDS],
                    "reference": refs.pop()}
    return out


def load_map(sem: str, seed: int, fid: int, expected_fraction: float) -> np.ndarray:
    path = OTHER_CACHE / SEM_SLUG[sem] / f"seed{seed}" / f"{fid}.npy"
    p = np.load(path, allow_pickle=False)
    if p.dtype != np.float16 or p.shape != (1024, 1024):
        raise SystemExit(f"{path}: {p.dtype} {p.shape}, expected float16 (1024, 1024)")
    got = float(np.mean(p.astype(np.float32) > fuse.THRESHOLD))
    if got != expected_fraction:
        raise SystemExit(f"{path}: fraction {got} != roi_results.csv {expected_fraction}")
    return p


def load_other_fast_bse(images: dict) -> list[dict]:
    """Fast BSE images with the slow BSE image of the same field on the same instrument (same frame
    and crop); per seed the control's fused fraction from the cached maps, fast image as reference."""
    slow_of = {}
    for fid, im in images.items():
        m = im["meta"]
        if m["detector"] == "BSE" and m["dwell_cat"] == "high":
            slow_of[(m["sem"], m["roi"])] = fid
    items = []
    for fid, im in sorted(images.items()):
        m = im["meta"]
        if not (m["detector"] == "BSE" and m["dwell_cat"] == "low"):
            continue
        sfid = slow_of.get((m["sem"], m["roi"]))
        px = int(m["crop_h"]) * int(m["crop_w"])
        c_fast = float(m["dwell_s"]) * 1e6 * px
        fused, modes, c_slow = None, None, 0.0
        if sfid is not None:
            sm = images[sfid]["meta"]
            same = all(m[k] == sm[k] for k in ("frame_h", "frame_w", "crop_top", "crop_left", "crop_h", "crop_w",
                                               "resized", "specimen", "fold"))
            if not same:
                raise SystemExit(f"files {fid} and {sfid}: frame or crop differ")
            c_slow = float(sm["dwell_s"]) * 1e6 * px
            fused, modes = [], []
            for i, seed in enumerate(SEEDS):
                fr, mode = fused_fraction(load_map(m["sem"], seed, fid, im["fraction"][i]),
                                          load_map(m["sem"], seed, sfid, images[sfid]["fraction"][i]))
                fused.append(fr)
                modes.append(mode)
        items.append({"specimen": m["specimen"], "fold": m["fold"], "roi": m["roi"], "sem": m["sem"],
                      "item": f"{fid}" + (f"+{sfid}" if sfid is not None else ""),
                      "fast": im["fraction"], "fused": fused, "fused_modes": modes, "reference": im["reference"],
                      "cost_fast": c_fast, "cost_slow": c_slow})
    return items


def single_step_rows(images: dict, tau: float) -> list[dict]:
    """Each image on its own, step 1 only (as E11 treated every image): accept if range <= tau."""
    rows = []
    for fid, im in sorted(images.items()):
        m = im["meta"]
        est = mean3(im["fraction"])
        rows.append({"tau_pp": tau, "file_id": fid, "sem": m["sem"], "detector": m["detector"],
                     "dwell_cat": m["dwell_cat"], "specimen": m["specimen"], "roi": m["roi"],
                     **{f"fraction_seed{s}": im["fraction"][i] for i, s in enumerate(SEEDS)},
                     "estimate": est, "range_pp": range_pp(im["fraction"]), "accepted": range_pp(im["fraction"]) <= tau,
                     "reference_fraction": im["reference"], "error_pp": abs(est - im["reference"]) * 100,
                     "signed_error_pp": (est - im["reference"]) * 100})
    return rows


def single_step_counts(rows: list[dict]) -> dict:
    acc = [r for r in rows if r["accepted"]]
    return {"n": len(rows), "outside": sum(r["error_pp"] > TOLERANCE_PP for r in rows),
            "acc_within": sum(r["error_pp"] <= TOLERANCE_PP for r in acc),
            "wrong_accepts": sum(r["error_pp"] > TOLERANCE_PP for r in acc),
            "rej_within": sum(r["error_pp"] <= TOLERANCE_PP for r in rows if not r["accepted"]),
            "rej_outside": sum(r["error_pp"] > TOLERANCE_PP for r in rows if not r["accepted"]),
            "coverage": len(acc) / len(rows),
            "mae_all_pp": float(np.mean([r["error_pp"] for r in rows])),
            "mae_accepted_pp": float(np.mean([r["error_pp"] for r in acc])) if acc else None}


# ---------------------------------------------------------------- comparison rows


EXPECTED_COMPARISON = {  # (wrong accepts, coverage, error all pp, raw beam), 2 decimals, as reported before
    ("always fast BSE", 0): (0, 1.00, 2.43, 1.00), ("always fast BSE", 1): (2, 1.00, 3.24, 1.00),
    ("always fast BSE", 2): (3, 1.00, 3.60, 1.00),
    ("always slow BSE (fused)", 0): (0, 1.00, 1.47, 26.00), ("always slow BSE (fused)", 1): (0, 1.00, 1.58, 26.00),
    ("always slow BSE (fused)", 2): (0, 1.00, 1.53, 26.00),
    ("primary E4 (B100)", 0): (0, 1.00, 1.86, 7.25), ("primary E4 (B100)", 1): (0, 0.92, 2.13, 7.25),
    ("primary E4 (B100)", 2): (0, 0.92, 1.83, 9.33),
    ("D2 (B100)", 0): (0, 1.00, 1.86, 7.25), ("D2 (B100)", 1): (1, 1.00, 2.51, 3.08),
    ("D2 (B100)", 2): (2, 1.00, 2.82, 3.08),
    ("E11 two-step (1.0 pp sd)", None): (0, 0.75, 2.05, 7.25),
}


def e4_rows(path: Path, policy: str, seed: int) -> list[dict]:
    rows = []
    for r in read_csv(path):
        if r["policy"] == policy and int(r["seed"]) == seed:
            slow = SLOW in r["views_acquired"].split(";")
            rows.append({"specimen": r["specimen"], "roi": r["roi"], "accepted": r["accepted"] == "True",
                         "error_pp": float(r["error_pp"]), "estimate": float(r["estimate"]),
                         "cost_charged": float(r["cost_charged"]), "cost_fast": float(r["cost_bse_low"]),
                         "slow_scan": slow, "stage": int(r["stage"]) if r["stage"] else (2 if slow else 1)})
    if len(rows) != 12:
        raise SystemExit(f"{path} {policy} seed {seed}: {len(rows)} rows")
    return rows


def e11_two_step(costs: dict) -> list[dict]:
    """E11's two-step description on the 12 fields (logs/e11_choices_before_run.md, After the run)."""
    by = {(r["roi"], r["state"]): r for r in read_csv("results/e11_seed_spread_rule/main_fields.csv")}
    rows = []
    for roi in sorted({k[0] for k in by}):
        specimen, c_fast, c_slow = costs[roi]
        low, high = by[(roi, FAST)], by[(roi, FUSED)]
        if low["accepted"] == "True":
            final, slow, stage = low, False, 1
        else:
            final, slow, stage = high, True, 2
        rows.append({"specimen": specimen, "roi": roi, "accepted": final["accepted"] == "True",
                     "error_pp": float(final["error_pp"]), "cost_fast": c_fast,
                     "cost_charged": charged(c_fast, c_slow, slow), "slow_scan": slow, "stage": stage})
    return rows


def comparison(costs: dict, main_items: list[dict]) -> list[dict]:
    e4 = Path("results/e4_bse_low_bse_high/policy_results.csv")
    out = []
    for label, path_of, policy in (
            ("always fast BSE", lambda s: e4, "always_low"),
            ("always slow BSE (fused)", lambda s: e4, "always_high"),
            ("primary E4 (B100)", lambda s: e4, "ours@B100"),
            ("D2 (B100)", lambda s: e4 if s == 0 else Path(f"results/e4_seed{s}_bse_low_bse_high/policy_results.csv"),
             "ours@B100")):
        for seed in SEEDS:
            rows = e4_rows(path_of(seed), policy, seed)
            if policy == "always_high":  # the control's estimate is the per-seed fused fraction E12 uses
                fused = {it["roi"]: it["fused"][seed] for it in main_items}
                if any(r["estimate"] != fused[r["roi"]] for r in rows):
                    raise SystemExit(f"always_high seed {seed}: estimate differs from results/e3 {FUSED}")
            out.append({"label": label, "seed": seed, **metrics(rows, "specimen")})
    out.append({"label": "E11 two-step (1.0 pp sd)", "seed": None, **metrics(e11_two_step(costs), "specimen")})
    for c in out:
        exp = EXPECTED_COMPARISON[(c["label"], c["seed"])]
        got = (c["wrong_accepts"], round(c["coverage"], 2), round(c["mae_all_pp"], 2), round(c["raw_beam"], 2))
        if got != exp:
            raise SystemExit(f"comparison row {c['label']} seed {c['seed']}: {got} != reported {exp}")
    return out


def like_for_like(main_items: list[dict]) -> list[dict]:
    """Always fast and always slow (fused) with the same three-seed mean, forced answer."""
    out = []
    for label, slow in (("always fast BSE, mean of 3 seeds", False), ("always slow BSE fused, mean of 3 seeds", True)):
        rows = []
        for it in main_items:
            est = mean3(it["fused"] if slow else it["fast"])
            rows.append({"specimen": it["specimen"], "accepted": True, "error_pp": abs(est - it["reference"]) * 100,
                         "cost_fast": it["cost_fast"], "cost_charged": charged(it["cost_fast"], it["cost_slow"], slow),
                         "slow_scan": slow, "stage": 2 if slow else 1})
        out.append({"label": label, "seed": None, **metrics(rows, "specimen")})
    return out


# ---------------------------------------------------------------- output


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    fields = list(fields or rows[0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def f2(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def sweep_table(by_tau: dict, mark=NAMED_TAU) -> list[str]:
    md = ["| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | "
          "Slow scans | Accepted fast / after slow / abstained | Near misses (3-5 pp) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for tau, m in by_tau.items():
        t = f"**{tau:.1f}**" if tau == mark else f"{tau:.1f}"
        md.append(f"| {t} | {m['wrong_accepts']} | {m['coverage']:.2f} | {f2(m['mae_all_pp'])} | "
                  f"{f2(m['mae_accepted_pp'])} | {m['raw_beam']:.2f} | {m['slow_scans']} | "
                  f"{m['accepted_step1']} / {m['accepted_step2']} / {m['abstained']} | {m['near_misses']} |")
    return md


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/e12_seed_agreement_rule")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    costs = region_costs(Dataset(DATA))
    sweep = []
    # inputs and checks first (no E12 number): the 12 fields' per-seed fractions, the fusion, the earlier rows
    main_items = load_main(costs)
    n_fused = check_fusion_on_main(main_items)
    comp = comparison(costs, main_items)
    print(f"checks passed: fusion reproduces {n_fused} per-seed fused estimates of results/e3; "
          f"{len(comp)} earlier rows match", flush=True)

    # (a) inner cross-fit rows
    inner_items = load_inner(costs)
    inner_rows = [r for tau in TAUS for r in apply_rule(inner_items, tau, "inner")]
    write_csv(out / "inner_rows.csv", inner_rows, ROW_FIELDS)
    inner_m = {tau: metrics([r for r in inner_rows if r["tau_pp"] == tau], "specimen") for tau in TAUS}
    sweep += [{"set": "inner", "group": "all", "tau_pp": t, **m} for t, m in inner_m.items()]
    print("(a) inner cross-fit rows done", flush=True)

    # (b) other microscopes
    images = other_images()
    if len(images) != 189:
        raise SystemExit(f"expected 189 other-microscope images, got {len(images)}")
    other_items = load_other_fast_bse(images)
    if len(other_items) != 35:
        raise SystemExit(f"expected 35 fast BSE images, got {len(other_items)}")
    other_rows = [r for tau in TAUS for r in apply_rule(other_items, tau, "other_fast_bse")]
    write_csv(out / "other_sem_fast_bse_rows.csv", other_rows, ROW_FIELDS)
    other_m = {}
    for tau in TAUS:
        sel = [r for r in other_rows if r["tau_pp"] == tau]
        other_m[(tau, "all")] = metrics(sel, "image")
        for sem in SEM_ORDER:
            other_m[(tau, sem)] = metrics([r for r in sel if r["sem"] == sem], "image")
    sweep += [{"set": "other_fast_bse", "group": g, "tau_pp": t, **m} for (t, g), m in other_m.items()]
    single = [r for tau in TAUS for r in single_step_rows(images, tau)]
    write_csv(out / "other_sem_single_step_rows.csv", single)
    groups = {"fast BSE (35)": lambda r: r["detector"] == "BSE" and r["dwell_cat"] == "low",
              "all BSE, fast and slow (71)": lambda r: r["detector"] == "BSE",
              "all detectors (189)": lambda r: True}
    single_m = {(tau, g): single_step_counts([r for r in single if r["tau_pp"] == tau and fn(r)])
                for tau in TAUS for g, fn in groups.items()}
    print("(b) other-microscope images done", flush=True)

    # (c) the 12 held-out fields
    main_rows = [r for tau in TAUS for r in apply_rule(main_items, tau, "main")]
    write_csv(out / "main_fields_rows.csv", main_rows, ROW_FIELDS)
    main_m = {tau: metrics([r for r in main_rows if r["tau_pp"] == tau], "specimen") for tau in TAUS}
    sweep += [{"set": "main", "group": "all", "tau_pp": t, **m} for t, m in main_m.items()]
    write_csv(out / "sweep.csv", sweep)
    print("(c) 12 held-out fields done", flush=True)

    lfl = like_for_like(main_items)

    # ------------------------------------------------------------ summary.md
    named = [r for r in main_rows if r["tau_pp"] == NAMED_TAU]
    md = ["# E12: seed-agreement stop rule, nothing fitted (post hoc)", "",
          "Choices fixed before the run: `logs/e12_choices_before_run.md`. Post hoc: the per-field errors and E11's "
          "seed spreads had been seen, and τ = 2.5 pp was not pre-specified, so the τ sweep is the main result.", "",
          "Rule (three outer models per fold, seeds 0, 1, 2): fast BSE, estimate = mean of the three fractions; accept "
          "if their range (max − min) ≤ τ, otherwise take the slow BSE. Then, per seed, the fused fast+slow fraction "
          "of the \"always slow BSE (fused)\" control; estimate = their mean; accept if their range ≤ τ, otherwise "
          "abstain. Same τ at both steps, no budget cap. Beam: dwell × pixels; a field that gets the slow scan pays "
          "fast + slow; raw beam = sum charged / sum of the fast scans. Three models read the same images, so beam "
          "is not tripled, but inference is three times one model.", "",
          f"## 12 held-out fields, τ = {NAMED_TAU} pp, against earlier rows (BSE-only order, largest budget)", "",
          "| Analysis | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | "
          "Slow scans |", "|---|---|---|---|---|---|---|"]

    def sl(label, key, fmt):
        vals = [c for c in comp if c["label"] == label]
        return " / ".join(fmt(c[key]) for c in vals)

    m = main_m[NAMED_TAU]
    md.append(f"| **E12, τ = {NAMED_TAU} pp (three seeds)** | {m['wrong_accepts']} | {m['coverage']:.2f} | "
              f"{m['mae_all_pp']:.2f} | {f2(m['mae_accepted_pp'])} | {m['raw_beam']:.2f} | {m['slow_scans']} |")
    for label in ("always fast BSE", "always slow BSE (fused)", "primary E4 (B100)", "D2 (B100)"):
        md.append(f"| {label}, seeds 0 / 1 / 2 | {sl(label, 'wrong_accepts', str)} | "
                  f"{sl(label, 'coverage', lambda x: f'{x:.2f}')} | {sl(label, 'mae_all_pp', lambda x: f'{x:.2f}')} | "
                  f"{sl(label, 'mae_accepted_pp', f2)} | {sl(label, 'raw_beam', lambda x: f'{x:.2f}')} | "
                  f"{sl(label, 'slow_scans', str)} |")
    e11 = comp[-1]
    md.append(f"| E11 two-step (sd ≤ 1.0 pp, E8 ensemble map) | {e11['wrong_accepts']} | {e11['coverage']:.2f} | "
              f"{e11['mae_all_pp']:.2f} | {f2(e11['mae_accepted_pp'])} | {e11['raw_beam']:.2f} | {e11['slow_scans']} |")
    for c in lfl:
        md.append(f"| {c['label']} | {c['wrong_accepts']} | {c['coverage']:.2f} | {c['mae_all_pp']:.2f} | "
                  f"{f2(c['mae_accepted_pp'])} | {c['raw_beam']:.2f} | {c['slow_scans']} |")
    md += ["", "Earlier rows are recomputed from `results/e4_bse_low_bse_high`, `results/e4_seed{1,2}_bse_low_bse_high` "
           "and `results/e11_seed_spread_rule/main_fields.csv`, and checked against the values reported before. "
           "Errors use the starter's `summarize()` weighting (fields within a specimen, then specimens).", "",
           "## 12 held-out fields: τ sweep (the main result)", "", *sweep_table(main_m), "",
           f"## 12 held-out fields, per field, τ = {NAMED_TAU} pp", "",
           "| Specimen | Field | Fast range (pp) | Fast error (pp) | Decision | Fused range (pp) | Final error (pp) |",
           "|---|---|---|---|---|---|---|"]
    for r in named:
        fast_err = (r["fast_estimate"] - r["reference_fraction"]) * 100
        md.append(f"| {r['specimen']} | {r['roi']} | {r['fast_range_pp']:.2f} | {fast_err:+.2f} | {r['decision']} | "
                  f"{f2(r['fused_range_pp'])} | {r['signed_error_pp']:+.2f} |")
    md += ["", f"Per specimen, τ = {NAMED_TAU} pp:", "",
           "| Specimen | Fields | Accepted | Wrong accepts | Error, all (pp) | Error, accepted (pp) | Slow scans |",
           "|---|---|---|---|---|---|---|"]
    for s in sorted({r["specimen"] for r in named}):
        g = [r for r in named if r["specimen"] == s]
        acc = [r["error_pp"] for r in g if r["accepted"]]
        md.append(f"| {s} | {len(g)} | {len(acc)} | {sum(e > TOLERANCE_PP for e in acc)} | "
                  f"{np.mean([r['error_pp'] for r in g]):.2f} | {f2(float(np.mean(acc)) if acc else None)} | "
                  f"{sum(r['slow_scan'] for r in g)} |")
    md += ["", "## Near misses: accepted fields 3-5 pp off (the shared-error floor)", ""]
    for tau in TAUS:
        near = [r for r in main_rows if r["tau_pp"] == tau and r["accepted"]
                and NEAR_MISS_LOW_PP < r["error_pp"] <= TOLERANCE_PP]
        md.append(f"- τ = {tau:.1f}: " + ("; ".join(f"{r['roi']} {r['signed_error_pp']:+.2f} pp "
                                                    f"({'fast' if r['stage'] == 1 else 'after slow'})" for r in near)
                                          or "none"))
    md += ["", "## Other microscopes: fast BSE images, two-step rule (35 images, all with a slow BSE partner)", "",
           "Plain mean over images, as E11. The slow image is the same field on the same instrument, same frame and "
           "crop; the fused fraction is computed per seed from the cached maps with the control's fusion.", "",
           *sweep_table({t: other_m[(t, "all")] for t in TAUS}), "", f"Per instrument, τ = {NAMED_TAU} pp:", "",
           "| Instrument | Images | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam | "
           "Slow scans | Outside 5 pp (final estimate, all) |", "|---|---|---|---|---|---|---|---|---|"]
    for sem in SEM_ORDER:
        mm = other_m[(NAMED_TAU, sem)]
        md.append(f"| {sem} | {mm['n']} | {mm['wrong_accepts']} | {mm['coverage']:.2f} | {mm['mae_all_pp']:.2f} | "
                  f"{f2(mm['mae_accepted_pp'])} | {mm['raw_beam']:.2f} | {mm['slow_scans']} | "
                  f"{mm['outside_5pp_all']} |")
    md += ["", "Wrong accepts on the fast BSE images, every τ:"]
    for tau in TAUS:
        wrong = [r for r in other_rows if r["tau_pp"] == tau and r["accepted"] and r["error_pp"] > TOLERANCE_PP]
        md.append(f"- τ = {tau:.1f}: " + ("; ".join(
            f"files {r['item']} {r['sem']} {r['roi']} {r['signed_error_pp']:+.2f} pp "
            f"({'fast' if r['stage'] == 1 else 'after slow'}, range {r['fused_range_pp'] if r['stage'] == 2 else r['fast_range_pp']:.2f} pp)"
            for r in wrong) or "none"))
    md += ["", "Fast-image failures (fast estimate > 5 pp off) on the other microscopes, τ = "
           f"{NAMED_TAU} pp:", ""]
    for r in (r for r in other_rows if r["tau_pp"] == NAMED_TAU):
        fast_err = (r["fast_estimate"] - r["reference_fraction"]) * 100
        if abs(fast_err) > TOLERANCE_PP:
            md.append(f"- files {r['item']}, {r['sem']}, {r['roi']}: fast {fast_err:+.2f} pp, range "
                      f"{r['fast_range_pp']:.2f} pp -> {r['decision']}"
                      + (f" (fused {r['signed_error_pp']:+.2f} pp, range {r['fused_range_pp']:.2f} pp)"
                         if r["stage"] == 2 else ""))
    md += ["", "## Other microscopes: each image on its own, step 1 only (E11's sets, for comparison with E11)", "",
           "E11 (sd ≤ 1.0 pp) wrong accepts: fast BSE 0 of 35, all BSE 1 of 71, all detectors 9 of 189.", "",
           "| τ (pp) | Set | Images | Outside 5 pp | Accepted within | Wrong accepts | Not accepted within | "
           "Not accepted outside | Coverage | Error all (pp) | Error accepted (pp) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for tau in TAUS:
        for g in groups:
            c = single_m[(tau, g)]
            md.append(f"| {tau:.1f} | {g} | {c['n']} | {c['outside']} | {c['acc_within']} | {c['wrong_accepts']} | "
                      f"{c['rej_within']} | {c['rej_outside']} | {c['coverage']:.2f} | {c['mae_all_pp']:.2f} | "
                      f"{f2(c['mae_accepted_pp'])} |")
    md += ["", "## Inner cross-fit rows (24; inner models, seeds 0-2; description only)", "",
           "Each training specimen's fields predicted by the inner model trained on the other training specimen. "
           "E11's inner spreads had been seen.", "", *sweep_table(inner_m), "",
           f"Wrong accepts and near misses on inner rows, τ = {NAMED_TAU} pp:"]
    for r in (r for r in inner_rows if r["tau_pp"] == NAMED_TAU and r["accepted"] and r["error_pp"] > NEAR_MISS_LOW_PP):
        md.append(f"- {r['item']} ({r['inner_model']}): {r['signed_error_pp']:+.2f} pp, "
                  f"{'fast' if r['stage'] == 1 else 'after slow'}, "
                  f"{'WRONG ACCEPT' if r['error_pp'] > TOLERANCE_PP else 'near miss'}")
    def mode_count(its):
        ms = [m_ for it in its for m_ in (it["fused_modes"] or [])]
        return f"{ms.count('pixel')} pixel, {ms.count('fraction_mean')} fraction_mean (alignment test failed)"
    modes = [f"12 fields {mode_count(main_items)}", f"inner rows {mode_count(inner_items)}",
             f"other-microscope pairs {mode_count(other_items)}"]
    md += ["", "## Files", "",
           "- `main_fields_rows.csv`, `inner_rows.csv`, `other_sem_fast_bse_rows.csv`: one row per field and τ "
           "(per-seed fractions, ranges, decision, final estimate, error, costs).",
           "- `other_sem_single_step_rows.csv`: each of the 189 images on its own, per τ.",
           "- `sweep.csv`: every number of the sweep tables.",
           "- `verify.md`: the independent recomputation of the 12-field numbers (`scripts/e12_verify.py`).",
           f"- Per-seed fusions, as in the control: {'; '.join(modes)}.",
           "", "---",
           "Inputs (sha256): " + "; ".join(f"`{p}` {sha(p)[:16]}" for p in (
               E3_DIRS[0] / "heldout.csv", E3_DIRS[1] / "heldout.csv", E3_DIRS[2] / "heldout.csv",
               E3_DIRS[0] / "calibration.csv", E3_DIRS[1] / "calibration.csv", E3_DIRS[2] / "calibration.csv",
               OTHER)) + ".",
           f"Written {dt.datetime.now().astimezone().isoformat(timespec='seconds')} by "
           "`scripts/e12_seed_agreement_rule.py`."]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(errors="replace")  # the console may not encode the tau character
    print("\n".join(md[:60]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
