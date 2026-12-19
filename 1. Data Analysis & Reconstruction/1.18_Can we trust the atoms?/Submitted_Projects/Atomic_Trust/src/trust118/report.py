"""Report helpers for the notebook: load result files and write the data-driven summary text.

Every sentence that states a number is generated from the result files, so the text cannot
drift from the results. Fixed caveats ("what the results do not establish") are stated as such.
"""

import json
from pathlib import Path

import pandas as pd

from . import config


def _read(path):
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text()) if path.suffix == ".json" else pd.read_csv(path)


def load(out=None):
    out = Path(out or config.OUT)
    r = {"freeze": _read(out / "freeze.json"), "reproduction": _read(out / "reproduction.json"),
         "dev": _read(out / "development_log.json")}
    for name in ("ladder", "experimental", "wei"):
        d = out / name
        r[name] = {k: _read(d / f) for k, f in {
            "full": "full_coverage.csv", "selective": "selective_scores.csv",
            "official": "official_summary.json", "per_image": "per_image.csv",
            "calibration": "calibration.csv", "columns": "column_calibration.csv",
            "acceptance": "acceptance_rule.json", "ap": "ap_v2.csv", "per_material": "per_material.csv",
            "tolerance": "tolerance_sweep.csv", "floor": "annotation_floor.csv",
            "half_angstrom": "half_angstrom.csv", "bv_check": "bias_variance_fidelity.csv",
            "measure_on_raw": "measure_on_raw.csv"}.items()}
    return r


def _row(full, method, det):
    if full is None:
        return None
    s = full[(full.method == method) & (full.detector == det)]
    return s.iloc[0] if len(s) else None


def _f1(row):
    return f"{row.f1:.3f} [{row.f1_lo:.3f}-{row.f1_hi:.3f}]" if row is not None else "n/a"


def _sel(sel, method, det, signal="conf"):
    if sel is None:
        return None
    s = sel[(sel.method == method) & (sel.detector == det) & (sel.signal == signal)]
    return s.iloc[0] if len(s) else None


def headline(r):
    """Five-line answer with the key numbers."""
    ch = r["freeze"]["choice"]
    m, d = ch["method"], ch["detector"]
    L = r["ladder"]
    main, raw = _row(L["full"], m, d), _row(L["full"], "raw", d)
    lines = [f"**Main track (chosen on dev-calib before evaluation): {m} + detector {d}.**"]
    if main is not None and raw is not None:
        lines.append(f"- Synthetic evaluation scenes, full coverage: F1 {_f1(main)} versus raw {_f1(raw)}; "
                     f"matched error {main.mean_error_px:.3f} px versus {raw.mean_error_px:.3f} px; "
                     f"failures (F1 < 0.8) {main.failure_rate:.1%} versus {raw.failure_rate:.1%}.")
    for name in ("experimental", "wei"):
        X = r[name]
        a, b = _row(X["full"], m, d), _row(X["full"], "raw", d)
        if a is not None:
            lines.append(f"- {name.capitalize()} ({int(a.n_images)} images): F1 {_f1(a)} enhanced versus "
                         f"{_f1(b)} raw.")
    s_raw, s_start = _sel(L["selective"], "raw", d), _sel(L["selective"], "raw", d, "score_median")
    if s_raw is not None and s_start is not None:
        lines.append(f"- Knowing when it fails (raw images, where failures exist): AUGRC "
                     f"{s_raw.augrc:.4f} with the calibrated confidence versus {s_start.augrc:.4f} for the "
                     f"starter prominence (oracle {s_raw.augrc_oracle:.4f}); failure-detection AUROC "
                     f"{s_raw.auroc:.3f} versus {s_start.auroc:.3f}.")
    w = _sel(r["wei"]["selective"], m, d) if r["wei"]["selective"] is not None else None
    if w is not None:
        lines.append(f"- On Wei, frozen confidence: AUROC {w.auroc:.3f}, E-AURC {w.e_aurc:.4f} "
                     f"(failure rate {w.failure_rate:.1%}).")
    return "\n".join(lines)


def interpretation(r):
    """What the data demonstrate, and what they do not establish."""
    ch = r["freeze"]["choice"]
    m, d = ch["method"], ch["detector"]
    L, E, W = r["ladder"], r["experimental"], r["wei"]
    out = ["### What the data demonstrate"]
    main, raw = _row(L["full"], m, d), _row(L["full"], "raw", d)
    if main is not None and raw is not None:
        verb = "improves" if main.f1_lo > raw.f1_hi else "does not clearly change"
        out.append(f"1. On procedural synthetic scenes, {m} {verb} detection with the same fixed detector "
                   f"(F1 {main.f1:.3f} versus {raw.f1:.3f}, scene-bootstrap intervals).")
    e_main, e_raw = _row(E["full"], m, d), _row(E["full"], "raw", d)
    if e_main is not None and e_raw is not None:
        rel = "transfers" if e_main.f1 >= e_raw.f1 else "does not transfer"
        out.append(f"2. The synthetic gain {rel} to the ten experimental images "
                   f"(F1 {e_main.f1:.3f} enhanced versus {e_raw.f1:.3f} raw); the synthetic ranking is "
                   f"therefore {'consistent with' if rel == 'transfers' else 'not a predictor of'} the "
                   f"experimental one on this small set.")
    w_main, w_raw = _row(W["full"], m, d), _row(W["full"], "raw", d)
    if w_main is not None and w_raw is not None:
        out.append(f"3. On Wei ({int(w_main.n_images)} raw images, {W['per_image'].group_id.nunique() if W['per_image'] is not None else 'n/a'} "
                   f"label groups), F1 is {w_main.f1:.3f} enhanced versus {w_raw.f1:.3f} raw; per-material "
                   f"results and per-image nm errors are in the Wei section.")
    s_raw, s_start = _sel(L["selective"], "raw", d), _sel(L["selective"], "raw", d, "score_median")
    if s_raw is not None and s_start is not None:
        better = s_raw.augrc < s_start.augrc
        out.append(f"4. The calibrated image confidence {'ranks failures better than' if better else 'does not beat'} "
                   f"the starter heuristic on synthetic raw images (AUGRC {s_raw.augrc:.4f} versus "
                   f"{s_start.augrc:.4f}).")
    acc = L["acceptance"]
    if acc:
        if acc["threshold"] is None:
            targets = ", ".join(f"{a:.0%}" for a in acc.get("targets", [0.05]))
            out.append(f"5. No acceptance threshold could be certified at any pre-registered risk target "
                       f"({targets}) with 95 % probability on dev-calib scenes: the guarantee is reported "
                       "as not achieved.")
        else:
            out.append(f"5. The acceptance threshold certified on dev-calib ({acc['threshold']}) accepts "
                       f"{acc['coverage']:.1%} of evaluation images with an accepted failure rate of "
                       f"{(acc['accepted_failure_rate'] or 0):.1%} (certified target {acc['target']:.0%}, "
                       f"probability {1 - acc['delta']:.0%}).")
    cc = L["columns"]
    if cc is not None and len(cc):
        c = cc[cc.detector == d].iloc[0]
        out.append(f"6. Column confidence: ECE {c.ece:.3f}; the {c.target:.0%} conformal error bound covers "
                   f"{c.bound_coverage:.1%} of true columns on evaluation scenes.")
    out += ["", "### What the results do not establish",
            "- Scores measure agreement with reference coordinates, not physical atomic positions.",
            "- The synthetic ladder is procedural and not dose-calibrated: no physical precision claim follows.",
            "- Ten experimental images do not demonstrate general robustness; their references are approximate.",
            "- The acceptance guarantee holds only for scenes exchangeable with dev-calib scenes; it is not "
            "a guarantee on experimental images.",
            "- Wei images share labels within groups: 94 images are not 94 independent acquisitions."]
    return "\n".join(out)
