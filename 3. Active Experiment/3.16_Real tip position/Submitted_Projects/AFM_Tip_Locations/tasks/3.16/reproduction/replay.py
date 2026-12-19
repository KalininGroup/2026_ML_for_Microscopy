"""Offline recorded-result replay for Task 3.16 (AFM tip localization confirmation & transfer).

Python 3.10+ standard library only, no arguments, working-directory independent.
Verifies evidence SHA-256 digests and recalculates Round 3 confirmation trade-offs
(including V5 failure and repeated-feature refgrid failure), fair-rival baselines,
and Round 2 development vs polymer transfer failure from actual saved trial rows.
Rejects tampering even under `python -O`.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent

DIGESTS = {
    "safety_v3.csv": "41b798048d7b63c82e260cdcd0a76dfc826d082af1e16e49459a02f36c07b498",
    "rivals_v3.csv": "b394330703eb77ec6b07834703b663ee72eea3d6e16e0efe40d76ac714de1c42",
    "transfer_r2.csv": "0c12a5d4bd395edfaa2560d1328d48d9c5ee9a99d1d0a7aad738692ddfcd6f23",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_verified_csv(filename: str) -> list[dict[str, str]]:
    path = HERE / filename
    require(path.is_file(), f"missing evidence file: {filename}")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == DIGESTS[filename], f"SHA-256 mismatch for {filename}: {digest}")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def summarize_v3(rows: list[dict[str, str]], prefix: str) -> dict:
    n = len(rows)
    require(n > 0, f"empty rows for prefix {prefix}")
    found = sum(r[f"{prefix}verdict"] == "found" for r in rows)
    wrong = sum(
        r[f"{prefix}verdict"] == "found" and float(r[f"{prefix}err_um"]) > 0.30
        for r in rows
    )
    correct = found - wrong
    return {
        "n": n,
        "found": found,
        "correct": correct,
        "wrong": wrong,
        "found_pct": round(100.0 * found / n, 1),
        "correct_pct": round(100.0 * correct / n, 1),
        "wrong_pct": round(100.0 * wrong / n, 1),
        "mean_contacts": round(mean(float(r[f"{prefix}contacts"]) for r in rows), 1),
        "mean_travel_um": round(mean(float(r[f"{prefix}travel_um"]) for r in rows), 1),
    }


def verify() -> dict:
    safety_rows = load_verified_csv("safety_v3.csv")
    rival_rows = load_verified_csv("rivals_v3.csv")
    r2_rows = load_verified_csv("transfer_r2.csv")

    require(len(safety_rows) == 520, f"expected 520 safety rows, found {len(safety_rows)}")
    require(len(rival_rows) == 640, f"expected 640 rival rows, found {len(rival_rows)}")
    require(len(r2_rows) == 870, f"expected 870 round-2 rows, found {len(r2_rows)}")

    # 1. Round 3 confirmation trade-off & repeated-feature risk (freeze b35cd23c192a0c38)
    by_safety: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in safety_rows:
        by_safety[r["condition"]].append(r)

    require(
        {k: len(v) for k, v in by_safety.items()}
        == {"real_in_R2": 200, "real_out_R2": 200, "refgrid_out_R2": 120},
        "unexpected safety condition counts",
    )
    # Paired seeds check on real_in_R2 and real_out_R2
    seeds_in = [int(r["seed"]) for r in by_safety["real_in_R2"]]
    seeds_out = [int(r["seed"]) for r in by_safety["real_out_R2"]]
    require(seeds_in == list(range(6000, 6200)) and seeds_out == list(range(6000, 6200)), "unmatched safety seeds")

    safety_summary: dict[str, dict[str, dict]] = {}
    for cond in ("real_in_R2", "real_out_R2", "refgrid_out_R2"):
        safety_summary[cond] = {
            f"confirm_{k}": summarize_v3(by_safety[cond], f"k{k}_")
            for k in (0, 3, 8)
        }

    # Verify exact Round 3 safety numbers & V5 pre-registered check (analyse_v3.py lines 218-227)
    in0 = safety_summary["real_in_R2"]["confirm_0"]
    in3 = safety_summary["real_in_R2"]["confirm_3"]
    in8 = safety_summary["real_in_R2"]["confirm_8"]
    out0 = safety_summary["real_out_R2"]["confirm_0"]
    out3 = safety_summary["real_out_R2"]["confirm_3"]
    out8 = safety_summary["real_out_R2"]["confirm_8"]
    ref0 = safety_summary["refgrid_out_R2"]["confirm_0"]
    ref3 = safety_summary["refgrid_out_R2"]["confirm_3"]
    ref8 = safety_summary["refgrid_out_R2"]["confirm_8"]

    require((in0["correct"], in3["correct"], in8["correct"]) == (198, 196, 194), "real_in_R2 correct counts mismatch")
    require((in0["wrong"], in3["wrong"], in8["wrong"]) == (2, 2, 0), "real_in_R2 wrong counts mismatch")
    require((in0["mean_contacts"], in3["mean_contacts"], in8["mean_contacts"]) == (13.7, 16.7, 21.6), "real_in_R2 contacts mismatch")
    require((in0["mean_travel_um"], in3["mean_travel_um"], in8["mean_travel_um"]) == (7.0, 14.5, 26.3), "real_in_R2 travel mismatch")

    require((out0["wrong"], out3["wrong"], out8["wrong"]) == (109, 13, 1), "real_out_R2 wrong counts mismatch")
    require((out0["wrong_pct"], out3["wrong_pct"], out8["wrong_pct"]) == (54.5, 6.5, 0.5), "real_out_R2 wrong pct mismatch")
    require((out0["mean_contacts"], out3["mean_contacts"], out8["mean_contacts"]) == (25.2, 26.2, 26.5), "real_out_R2 contacts mismatch")

    # V5 pre-registered gate: out3 wrong <= 6% (12/200). 13/200 = 6.5% -> FAIL!
    v5_wrong_pass = (out3["wrong"] / out3["n"]) <= 0.06
    require(v5_wrong_pass is False, "expected V5 gate FAIL (13/200 = 6.5% > 6.0% cap)")

    # Repeated-feature risk (refgrid outside R=2): severe wrong rate even with 3 and 8 confirmations!
    require((ref0["wrong"], ref3["wrong"], ref8["wrong"]) == (112, 90, 75), "refgrid_out_R2 wrong counts mismatch")
    require((ref0["wrong_pct"], ref3["wrong_pct"], ref8["wrong_pct"]) == (93.3, 75.0, 62.5), "refgrid_out_R2 wrong pct mismatch")
    require(ref3["wrong_pct"] > 50.0 and ref8["wrong_pct"] > 50.0, "repeated-feature risk must exceed 50% wrong")

    # 2. Round 3 fair-rival baselines (smart vs fixed raster5 on polymer & repeating grid)
    by_rival: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rival_rows:
        by_rival[r["condition"]].append(r)
    require(
        {k: len(v) for k, v in by_rival.items()}
        == {
            "real_R2_smart": 200,
            "real_R2_raster5": 200,
            "refgrid_R2_smart": 120,
            "refgrid_R2_raster5": 120,
        },
        "unexpected rival condition counts",
    )
    rivals_summary = {cond: summarize_v3(rs, "") for cond, rs in sorted(by_rival.items())}
    require(rivals_summary["real_R2_smart"]["correct"] == 199, "real_R2_smart correct mismatch")
    require(rivals_summary["real_R2_raster5"]["correct"] == 183, "real_R2_raster5 correct mismatch")
    require(rivals_summary["refgrid_R2_smart"]["correct"] == 116 and rivals_summary["refgrid_R2_smart"]["wrong"] == 4, "refgrid_R2_smart mismatch")
    require(rivals_summary["refgrid_R2_raster5"]["correct"] == 50, "refgrid_R2_raster5 mismatch")

    # 3. Round 2 Albert development vs fresh polymer transfer failure (freeze a619f793...)
    alb_by_noise: dict[str, list[dict[str, str]]] = defaultdict(list)
    poly_pos: list[dict[str, str]] = []
    poly_ctrl: list[dict[str, str]] = []
    for r in r2_rows:
        if r["group"] == "albert_dev":
            alb_by_noise[r["noise_nm"]].append(r)
        elif r["group"] == "polymer_transfer":
            poly_pos.append(r)
        elif r["group"] == "polymer_control":
            poly_ctrl.append(r)
        else:
            raise ValueError(f"unexpected round-2 group: {r['group']}")

    require(
        {k: len(v) for k, v in alb_by_noise.items()} == {"0.03": 280, "0.10": 280, "0.30": 280},
        "unexpected Albert development counts",
    )
    require(len(poly_pos) == 18 and len(poly_ctrl) == 12, "unexpected polymer transfer/control counts")

    alb_summary = {}
    for noise, exp_corr, exp_ct in (("0.03", 273, 17.7), ("0.10", 273, 23.1), ("0.30", 15, 39.7)):
        rs = alb_by_noise[noise]
        corr = sum(int(r["correct"]) for r in rs)
        wrg = sum(int(r["confident_wrong"]) for r in rs)
        ct = round(mean(float(r["contacts"]) for r in rs), 1)
        require(corr == exp_corr and wrg == 0 and ct == exp_ct, f"Albert {noise} nm mismatch: {corr}, {wrg}, {ct}")
        alb_summary[f"noise_{noise}_nm"] = {
            "n": len(rs),
            "correct": corr,
            "correct_pct": round(100.0 * corr / len(rs), 1),
            "confident_wrong": wrg,
            "mean_contacts": ct,
        }

    p_corr = sum(int(r["correct"]) for r in poly_pos)
    p_wrong = sum(int(r["confident_wrong"]) for r in poly_pos)
    p_silent = sum(r["verdict"] != "found" for r in poly_pos)
    p_found = sum(r["verdict"] == "found" for r in poly_pos)
    p_between = p_found - p_corr - p_wrong
    p_ct = round(mean(float(r["contacts"]) for r in poly_pos), 1)
    p_med_unc = round(median(float(r["truth_uncertainty_nm"]) for r in poly_pos), 1)

    c_found = sum(r["verdict"] == "found" for r in poly_ctrl)
    c_scram_found = sum(r["control_type"] == "scrambled" and r["verdict"] == "found" for r in poly_ctrl)
    c_other_found = sum(r["control_type"] == "other_material" and r["verdict"] == "found" for r in poly_ctrl)

    require((p_corr, p_wrong, p_silent, p_between) == (1, 8, 7, 2), "polymer transfer breakdown mismatch")
    require(p_ct == 30.4 and p_med_unc == 21.6, f"polymer contacts/uncertainty mismatch: {p_ct}, {p_med_unc}")
    require((c_found, c_scram_found, c_other_found) == (3, 3, 0), "polymer controls mismatch")

    # Round 2 frozen limits Q3 (>=70% polymer correct) and Q4 (0 polymer wrong, <=5% control found) both FAIL
    q3_pass = (p_corr / len(poly_pos)) >= 0.70
    q4_pass = (p_wrong == 0) and ((c_found / len(poly_ctrl)) <= 0.05)
    require(q3_pass is False and q4_pass is False, "expected Round 2 Q3 and Q4 FAIL")

    return {
        "task": "3.16",
        "scope": "simulated_touch_confirmation_tradeoff_repeated_feature_risk_and_r2_transfer_failure",
        "counts": {
            "round3_safety_rows": len(safety_rows),
            "round3_rival_rows": len(rival_rows),
            "round2_albert_dev_rows": 840,
            "round2_polymer_transfer_rows": len(poly_pos),
            "round2_polymer_control_rows": len(poly_ctrl),
        },
        "round3_safety": safety_summary,
        "round3_rivals": rivals_summary,
        "round3_v5_pass": v5_wrong_pass,
        "round2_albert_dev": alb_summary,
        "round2_polymer_transfer": {
            "n": len(poly_pos),
            "correct": p_corr,
            "confident_wrong": p_wrong,
            "silent": p_silent,
            "declared_between_thresholds": p_between,
            "mean_contacts": p_ct,
            "median_truth_uncertainty_nm": p_med_unc,
            "controls_false_found": f"{c_found}/{len(poly_ctrl)}",
            "q3_pass": q3_pass,
            "q4_pass": q4_pass,
        },
        "limitations": {
            "live_afm_or_force_curve_validation": False,
            "abstention_guaranteed_outside_search_radius": False,
            "repeated_feature_refgrid_out_wrong_pct_k0_k3_k8": [ref0["wrong_pct"], ref3["wrong_pct"], ref8["wrong_pct"]],
            "repeated_feature_refgrid_in_smart_wrong_pct": rivals_summary["refgrid_R2_smart"]["wrong_pct"],
            "round3_v5_outside_wrong_exceeds_6pct_cap": f"{out3['wrong']}/{out3['n']} ({out3['wrong_pct']}%)",
            "round2_polymer_transfer_failed": f"{p_corr}/18 correct, {p_wrong}/18 confident wrong, {c_found}/12 control false finds",
            "round2_albert_silent_at_0p30nm_noise": f"{alb_summary['noise_0.30_nm']['correct']}/280",
        },
    }


def main() -> int:
    try:
        summary = verify()
    except (OSError, ValueError, KeyError, ArithmeticError) as err:
        print(f"FAIL 3.16 {err}", file=sys.stderr)
        return 1
    out = summary["round3_safety"]["real_out_R2"]
    ref = summary["round3_safety"]["refgrid_out_R2"]
    pt = summary["round2_polymer_transfer"]
    print(
        "PASS 3.16 "
        f"scope={summary['scope']} "
        f"rows=520+640+870 "
        f"r3_out_wrong={out['confirm_0']['wrong_pct']}/{out['confirm_3']['wrong_pct']}/{out['confirm_8']['wrong_pct']}%(V5=FAIL) "
        f"refgrid_out_wrong={ref['confirm_0']['wrong_pct']}/{ref['confirm_3']['wrong_pct']}/{ref['confirm_8']['wrong_pct']}% "
        f"r2_polymer={pt['correct']}/18_correct,{pt['confident_wrong']}/18_wrong,ctrl={pt['controls_false_found']}"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
