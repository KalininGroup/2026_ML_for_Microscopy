"""Offline recorded-result replay for Task 3.5 (CoPc df(z) height-schedule interpolation).

Python 3.10+ standard library only, no arguments, working-directory independent.
Verifies evidence SHA-256 digests and recalculates headlines, baselines, band-RMS
consistency, and limitations from saved rows. Rejects tampering even under `python -O`.
Scope: frequency-shift interpolation on one cleaned CoPc scan ONLY (no energy accuracy,
apex/bulk separation, 10x claim, acquisition-time saving, or new-specimen transfer).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

DIGESTS = {
    "evidence.csv": "51c881503e9b881623bcd1e0de841e77090cd9f971bb000bcbf5612f943bed4c",
    "band_rmse.csv": "87c0db77e559f10e9a9d75eb3e6aff5eafed0fa2a3efc3d79ed3d510c7abfd15",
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


def verify() -> dict:
    ev_rows = load_verified_csv("evidence.csv")
    band_rows = load_verified_csv("band_rmse.csv")
    require(len(ev_rows) == 9, f"expected 9 summary rows, found {len(ev_rows)}")
    require(len(band_rows) == 30, f"expected 30 band rows, found {len(band_rows)}")

    by_offset: dict[int, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in ev_rows:
        off = int(row["offset"])
        arm = row["arm"]
        require(arm not in by_offset[off], f"duplicate arm {arm} at offset {off}")
        require(int(row["measurements"]) == 1_240_000, f"budget mismatch at offset {off} arm {arm}")
        by_offset[off][arm] = row

    require(sorted(by_offset) == [0, 1, 5, 9], f"unexpected offsets: {sorted(by_offset)}")
    require(set(by_offset[0]) == {"uniform", "power15", "hybrid_svd"}, "missing offset-0 arms")
    for off in (1, 5, 9):
        require(set(by_offset[off]) == {"uniform", "power15"}, f"missing offset-{off} arms")

    # Offset 0 (base grid, 301 levels)
    o0 = by_offset[0]
    for arm in ("uniform", "power15", "hybrid_svd"):
        require(int(o0[arm]["levels"]) == 301, "offset-0 level count mismatch")
        require(int(o0[arm]["common_missing_points"]) == 8_678_400, "offset-0 common-missing count mismatch")

    u0_rmse = float(o0["uniform"]["rmse_hz"])
    p0_rmse = float(o0["power15"]["rmse_hz"])
    h0_rmse = float(o0["hybrid_svd"]["rmse_hz"])
    u0_cm = float(o0["uniform"]["common_missing_rmse_hz"])
    p0_cm = float(o0["power15"]["common_missing_rmse_hz"])
    h0_cm = float(o0["hybrid_svd"]["common_missing_rmse_hz"])
    u0_ct = float(o0["uniform"]["contrast_rel_l2"])
    p0_ct = float(o0["power15"]["contrast_rel_l2"])
    h0_ct = float(o0["hybrid_svd"]["contrast_rel_l2"])

    require(round(u0_rmse, 5) == 0.03365, f"unexpected offset-0 uniform rmse: {u0_rmse}")
    require(round(p0_rmse, 5) == 0.01284, f"unexpected offset-0 power15 rmse: {p0_rmse}")
    require(round(h0_rmse, 5) == 0.05304, f"unexpected offset-0 hybrid_svd rmse: {h0_rmse}")
    require(round(u0_cm, 6) == 0.032702 and round(p0_cm, 6) == 0.013849, "offset-0 common-missing mismatch")
    require(round(u0_ct, 6) == 0.031713 and round(p0_ct, 6) == 0.015248, "offset-0 contrast mismatch")
    require(h0_rmse > u0_rmse > p0_rmse, "hybrid_svd must remain worse than both PCHIP arms on RMSE")
    require(h0_cm > u0_cm > p0_cm, "hybrid_svd must remain worse than both PCHIP arms on common-missing")
    require(h0_ct > u0_ct > p0_ct, "hybrid_svd must remain worse than both PCHIP arms on df contrast")

    # Cross-check band_rmse.csv against shifted offsets 1, 5, 9
    bands_by_off: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in band_rows:
        bands_by_off[int(row["offset"])].append(row)

    expected_shift = {
        1: (2.665, 2.387, 2.165, 2.760, 1.368, 195),
        5: (2.951, 2.641, 1.818, 3.103, 1.351, 193),
        9: (3.428, 3.067, 1.581, 3.672, 1.334, 194),
    }

    shifted_summary: dict[str, dict] = {}
    full_ratios: list[float] = []
    near_shares: list[float] = []
    sigma_ratios: list[float] = []
    levels_worse_list: list[int] = []

    for off in (1, 5, 9):
        u = by_offset[off]["uniform"]
        p = by_offset[off]["power15"]
        require(int(u["levels"]) == 300 and int(p["levels"]) == 300, f"offset-{off} level count mismatch")
        require(
            int(u["common_missing_points"]) == 9_640_000 and int(p["common_missing_points"]) == 9_640_000,
            f"offset-{off} common-missing count mismatch",
        )

        # Band RMS identity check: 10 equal bands of 30 levels each
        b_rows = sorted(bands_by_off[off], key=lambda r: int(r["band_index"]))
        require(len(b_rows) == 10, f"offset-{off} expected 10 bands")
        require([int(r["band_index"]) for r in b_rows] == list(range(10)), f"offset-{off} band indices invalid")
        require(all(int(r["band_levels"]) == 30 for r in b_rows), f"offset-{off} band level count invalid")

        u_bands = [float(r["uniform_band_rmse_hz"]) for r in b_rows]
        p_bands = [float(r["power15_band_rmse_hz"]) for r in b_rows]
        u_from_bands = math.sqrt(sum(x * x for x in u_bands) / len(u_bands))
        p_from_bands = math.sqrt(sum(x * x for x in p_bands) / len(p_bands))
        u_rmse = float(u["rmse_hz"])
        p_rmse = float(p["rmse_hz"])
        require(abs(u_from_bands - u_rmse) < 1e-12, f"offset-{off} uniform band RMS disagrees with total RMSE")
        require(abs(p_from_bands - p_rmse) < 1e-12, f"offset-{off} power15 band RMS disagrees with total RMSE")

        bands_worse = [i for i in range(10) if p_bands[i] > u_bands[i]]
        require(bands_worse == [3, 4, 6, 7, 8, 9], f"offset-{off} unexpected degraded bands: {bands_worse}")

        r_full = u_rmse / p_rmse
        r_cm = float(u["common_missing_rmse_hz"]) / float(p["common_missing_rmse_hz"])
        r_ct = float(u["contrast_rel_l2"]) / float(p["contrast_rel_l2"])
        r_near = float(u["near_rmse_hz"]) / float(p["near_rmse_hz"])
        r_far = float(u["far_rmse_hz"]) / float(p["far_rmse_hz"])
        lw = int(p["levels_worse_of_300"])
        near_share = float(u["near_sse_share"])
        sigma_ratio = float(p["common_missing_over_sigma_med"])

        exp = expected_shift[off]
        require(round(r_full, 3) == exp[0], f"offset-{off} full ratio mismatch: {r_full}")
        require(round(r_cm, 3) == exp[1], f"offset-{off} common-missing ratio mismatch: {r_cm}")
        require(round(r_ct, 3) == exp[2], f"offset-{off} contrast ratio mismatch: {r_ct}")
        require(round(r_near, 3) == exp[3], f"offset-{off} near ratio mismatch: {r_near}")
        require(round(r_far, 3) == exp[4], f"offset-{off} far ratio mismatch: {r_far}")
        require(lw == exp[5], f"offset-{off} levels_worse mismatch: {lw}")

        # Negative / limitation invariants
        require(r_full < 10.0, f"unexpected >=10x ratio at offset {off}")
        require(lw > 150, f"missing per-height regression at offset {off}")
        require(sigma_ratio < 0.5, f"raw noise floor check unexpected at offset {off}")

        full_ratios.append(r_full)
        near_shares.append(near_share)
        sigma_ratios.append(sigma_ratio)
        levels_worse_list.append(lw)

        shifted_summary[f"offset_{off}"] = {
            "uniform_rmse_hz": round(u_rmse, 6),
            "power15_rmse_hz": round(p_rmse, 6),
            "full_rmse_ratio_u_over_p": round(r_full, 3),
            "common_missing_ratio_u_over_p": round(r_cm, 3),
            "df_contrast_ratio_u_over_p": round(r_ct, 3),
            "near_ratio_u_over_p": round(r_near, 3),
            "far_ratio_u_over_p": round(r_far, 3),
            "uniform_first_3A_sse_share": round(near_share, 4),
            "power15_levels_worse_of_300": lw,
            "power15_bands_worse": bands_worse,
            "power15_common_missing_over_sigma_med": round(sigma_ratio, 4),
        }

    return {
        "task": "3.5",
        "scope": "cleaned_CoPc_single_scan_df_interpolation_only_no_energy_claim",
        "counts": {
            "evidence_rows": len(ev_rows),
            "band_rows": len(band_rows),
            "grid_offsets": 4,
            "measurements_per_arm": 1_240_000,
            "offset_0_common_missing": 8_678_400,
            "shifted_common_missing_each": 9_640_000,
        },
        "offset_0": {
            "uniform_rmse_hz": round(u0_rmse, 6),
            "power15_rmse_hz": round(p0_rmse, 6),
            "hybrid_svd_rmse_hz": round(h0_rmse, 6),
            "full_rmse_ratio_u_over_p": round(u0_rmse / p0_rmse, 3),
            "common_missing_ratio_u_over_p": round(u0_cm / p0_cm, 3),
            "df_contrast_ratio_u_over_p": round(u0_ct / p0_ct, 3),
            "hybrid_svd_loses_to_both_pchip_arms": True,
        },
        "shifted_grids": shifted_summary,
        "headline_range_shifted_rmse_ratio": [round(min(full_ratios), 2), round(max(full_ratios), 2)],
        "limitations": {
            "energy_accuracy_established": False,
            "apex_bulk_separation_established": False,
            "ten_x_gain_established": False,
            "universal_height_improvement": False,
            "raw_sigma_bounds_cleaned_residuals": False,
            "new_specimen_transfer_established": False,
            "acquisition_time_saving_established": False,
            "uniform_first_3A_sse_share_range": [round(min(near_shares), 4), round(max(near_shares), 4)],
            "power15_levels_worse_of_300": levels_worse_list,
            "power15_degraded_bands_of_10": [3, 4, 6, 7, 8, 9],
            "power15_common_missing_over_sigma_med": [round(x, 4) for x in sigma_ratios],
        },
    }


def main() -> int:
    try:
        summary = verify()
    except (OSError, ValueError, KeyError, ArithmeticError) as err:
        print(f"FAIL 3.5 {err}", file=sys.stderr)
        return 1
    print(
        "PASS 3.5 "
        f"scope={summary['scope']} "
        f"rows={summary['counts']['evidence_rows']}+{summary['counts']['band_rows']} "
        f"offset0_rmse={summary['offset_0']['uniform_rmse_hz']:.6f}->{summary['offset_0']['power15_rmse_hz']:.6f}Hz "
        f"(hybrid={summary['offset_0']['hybrid_svd_rmse_hz']:.6f}Hz) "
        f"shifted_ratios={summary['headline_range_shifted_rmse_ratio'][0]:.2f}-{summary['headline_range_shifted_rmse_ratio'][1]:.2f}x "
        f"levels_worse={summary['limitations']['power15_levels_worse_of_300']}/300"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
