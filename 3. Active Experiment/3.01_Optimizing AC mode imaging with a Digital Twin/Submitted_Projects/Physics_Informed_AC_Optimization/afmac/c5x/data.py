"""Unified C5 calibration dataset.

A *condition* = one tip radius on one sample at one probe/operating point. Its settled
lines are a single measurement (lines are NOT independent samples). Records:

  dict(source, probe, A0_nm, r, sample, family, rough_set_nm, order, lines=[line features],
       agg=aggregate(lines), raw_available, label=dict(R_nm, sample_params))

``label`` is the only place a true radius appears. Inference code never imports this module.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from . import features

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
NM = 1e-9

FAMILY = {"flat_70GPa": "flat", "stiff_soft": "stiffsoft", "steps50_1GPa_rough": "lamellar", "flat70G": "flat",
          "flat1G": "flat", "stiffsoft": "stiffsoft", "lam50": "lamellar"}
LEGACY_PARAMS = {"flat_70GPa": {"profile": "flat", "E_sample": 7e10, "roughness_rms": 3e-10},
                 "stiff_soft": {"profile": "stiff/soft"},
                 "steps50_1GPa_rough": {"profile": "lamellar", "depth": 5e-8, "E_sample": 1e9, "roughness_rms": 1.5e-9},
                 "flat70G": {"profile": "flat", "E_sample": 7e10},
                 "flat1G": {"profile": "flat", "E_sample": 1e9, "roughness_rms": 1e-9},
                 "stiffsoft": {"profile": "stiff/soft"},
                 "lam50": {"profile": "lamellar", "depth": 5e-8, "E_sample": 1e10}}


def family_of(params: dict) -> str:
    p = params.get("profile", "stiff/soft").replace("/", "")
    return p


def _rec(source, probe, A0, r, sample, params, R, lines, order="up", raw=False, extra=None):
    agg = features.aggregate(lines)
    rough = params.get("roughness_rms", 5e-10 if source != "table" else params.get("roughness_rms", 5e-10))
    d = dict(source=source, probe=probe, A0_nm=A0, r=r, sample=sample, family=family_of(params),
             rough_set_nm=rough / NM, order=order, lines=lines, agg=agg, raw_available=raw,
             label=dict(R_nm=R, sample_params=params))
    if extra:
        d.update(extra)
    return d


def legacy_tables():
    """Deployed AC240/AC160 tables: 3 samples x 22 radii x 4 lines (per-line medians only;
    line 0 of each radius is a settling line and is dropped, as in the builder)."""
    out = []
    for probe in ("AC240", "AC160"):
        t = json.loads((ROOT / "afmac" / "tip_tables" / f"{probe}.json").read_text())
        if "per_line" not in t:
            # The public export contains only per-sample calibration aggregates.
            for s, per_R in t["per_sample"].items():
                for R, force in zip(t["radius"], per_R):
                    out.append(_rec("table", probe, 4.0, 0.5, f"T_{s}", LEGACY_PARAMS[s],
                                    R / NM, [{"mf_med": force / NM}]))
            continue
        for s, per_R in t["per_line"].items():
            for R, vals in zip(t["radius"], per_R):
                lines = [{"mf_med": v / NM} for v in vals[1:]]
                out.append(_rec("table", probe, 4.0, 0.5, f"T_{s}", LEGACY_PARAMS[s], R / NM, lines,
                                extra={"settle_line": vals[0] / NM}))
    return out


def legacy_sweeps():
    """results/minforce_*.json: per radius 2 lines (the second is used), whole-line medians."""
    out = []
    for p in sorted(RES.glob("minforce_*.json")):
        m = re.match(r"minforce_(?:(AC\d+)_)?A(\d+)_r([\d.]+)", p.stem)
        probe, A0, r = m.group(1) or "AC240", float(m.group(2)), float(m.group(3))
        d = json.loads(p.read_text())
        for s, rows in d.items():
            for i in range(1, len(rows), 2):
                R, med, p5, xmed, touch = rows[i]
                lines = [{"mf_med": med / NM, "mf_p05": p5 / NM, "mx_med": xmed / NM, "touch_frac": touch}]
                out.append(_rec("sweep", probe, A0, r, f"W_{s}", LEGACY_PARAMS[s], R / NM, lines))
    return out


def bench_c5():
    """The 8 original benchmark estimates (summary only: aggregated MinForce, no raw lines)."""
    out = []
    for p in sorted((RES / "bench").glob("c[0-9][0-9]_*_c5.json")):
        d = json.loads(p.read_text())
        params = d["condition"]["params"]
        rec = _rec("bench", d.get("probe", "AC240"), 4.0, 0.5, p.stem.replace("_c5", ""), params,
                   d["true_radius"] / NM, [{"mf_med": d["minforce"] / NM}])
        rec["agg"]["envelope"] = d["minforce"] / NM          # A's aggregated value as recorded
        rec["agg"]["between_mad"] = d["minforce_mad"] / NM
        rec["A_estimate_nm"] = d["radius"] / NM
        rec["A_range_nm"] = [x / NM for x in d["radius_range"]]
        rec["geometry"] = d.get("geometry")
        out.append(rec)
    return out


def calib_files(sets=("cal1", "op", "cal2", "cal160", "long", "ident")):
    """New raw calibration (results/c5x/calib/<set>/*.json)."""
    out = []
    for setn in sets:
        for p in sorted((RES / "c5x" / "calib" / setn).glob("*.json")):
            d = json.loads(p.read_text())
            lab = d["labels"]
            blocks = {}
            for L in d["lines"]:
                f = features.line_features(L["data"])
                f["in_block"] = L["in_block"]
                blocks.setdefault(L["block"], []).append(f)
            op = d["operating_point"]
            for b, ls in blocks.items():
                settled = [f for f in ls if f["in_block"] > 0]
                rec = _rec(setn, d["probe"], op["A0"] / NM, op["r"], d["id"], lab["sample_params"],
                           lab["block_radius"][b] / NM, settled, order=lab["order"], raw=True,
                           extra={"settle_line": ls[0].get("mf_med"), "block": b, "file": str(p.name)})
                out.append(rec)
    return out


def measurements_to_lines(res: dict) -> list[dict]:
    """Line features of an inference measurement (estimate.py output)."""
    return [features.line_features(L["data"]) for L in res["lines"]]


def select(recs, **kw):
    out = []
    for r in recs:
        if all((r.get(k) == v) if not callable(v) else v(r.get(k)) for k, v in kw.items()):
            out.append(r)
    return out


def table_rows(recs):
    """Flat rows for CSV (labels kept in their own columns, prefixed 'label_')."""
    rows = []
    for r in recs:
        a = r["agg"]
        rows.append({"source": r["source"], "probe": r["probe"], "A0_nm": r["A0_nm"], "r": r["r"], "sample": r["sample"],
                     "family": r["family"], "order": r["order"], "n_lines": a["n_lines"], "raw": r["raw_available"],
                     **{k: a.get(k) for k in features.AGG_KEYS + ("between_mad", "envelope", "n_states", "strong",
                                                                  "weak", "strong_n", "weak_n")},
                     "label_R_nm": r["label"]["R_nm"], "label_rough_nm": r["rough_set_nm"]})
    return rows


def as_array(recs, key):
    return np.array([r["agg"].get(key, np.nan) for r in recs], float)
