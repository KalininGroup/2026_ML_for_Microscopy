"""Offline recorded-result replay for Task 3.17 (synthetic 3D AFM wall navigation).

Python 3.10+ standard library only, no arguments, working-directory independent.
Verifies evidence SHA-256 digests and recalculates per-wall-type RMSE and proxy
collision sums across all 660 synthetic development records (6 wall shapes x 10
seeds x 11 method labels), verifies shared-behavior/unimplemented-margin limitations,
and checks the separate 9-step synthetic block visibility loop.
Private real-wall Nanosurf data is excluded entirely. Rejects tampering even under `python -O`.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent

DIGESTS = {
    "dev_wall_records.csv": "50c6c4886f1735089bc30a78dd9c9eb69b44cc478869dcdeb0fa4c269169dd71",
    "synthetic_block_loop.csv": "79bbd20dd5cf4a7679fa64351fb71346f7d6b350ba5438545b24f295657851ad",
}

WALL_TYPES = ("undercut", "scalloped", "stepped", "strong_roughness", "curved", "pit_bump")
METHODS = (
    "envelope",
    "nav3d_safe",
    "uncertainty_only",
    "largest_gap",
    "raster",
    "random",
    "nav3d_safe_margin",
    "uncertainty_only_margin",
    "largest_gap_margin",
    "raster_margin",
    "random_margin",
)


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
    dev_rows = load_verified_csv("dev_wall_records.csv")
    loop_rows = load_verified_csv("synthetic_block_loop.csv")

    require(len(dev_rows) == 660, f"expected 660 dev wall records, found {len(dev_rows)}")
    require(len(loop_rows) == 9, f"expected 9 synthetic block steps, found {len(loop_rows)}")

    # 1. Synthetic 6-wall development sweep (660 records = 6 shapes x 10 seeds x 11 methods)
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    seeds_seen: set[int] = set()
    for r in dev_rows:
        require(int(r["moves"]) == 8, f"unexpected move count: {r['moves']}")
        grouped[(r["wall_type"], r["method"])].append(r)
        seeds_seen.add(int(r["seed"]))

    require(seeds_seen == set(range(17000, 17060)), "expected deterministic seeds 17000..17059")
    require(len(grouped) == len(WALL_TYPES) * len(METHODS), "incomplete (wall_type, method) grid")

    table: dict[str, dict[str, dict]] = {}
    for wt in WALL_TYPES:
        table[wt] = {}
        for m in METHODS:
            rs = grouped[(wt, m)]
            require(len(rs) == 10, f"expected 10 instances for ({wt}, {m}), found {len(rs)}")
            table[wt][m] = {
                "rmse_nm": round(mean(float(r["rmse_nm"]) for r in rs), 3),
                "proxy_collisions": sum(int(r["proxy_collisions"]) for r in rs),
            }

    # Exact verification against saved summary.json (envelope vs largest_gap, raster, random)
    expected_primary = {
        "undercut": ((95.515, 0), (52.979, 30), (73.102, 10), (59.779, 30)),
        "scalloped": ((106.534, 2), (113.211, 49), (106.029, 36), (106.504, 52)),
        "stepped": ((57.334, 0), (52.681, 0), (47.503, 10), (45.097, 15)),
        "strong_roughness": ((25.194, 0), (26.006, 34), (25.927, 34), (25.138, 41)),
        "curved": ((43.087, 0), (33.187, 30), (73.985, 12), (43.723, 22)),
        "pit_bump": ((19.640, 0), (21.036, 10), (19.512, 0), (23.954, 10)),
    }
    for wt, (exp_env, exp_gap, exp_ras, exp_rnd) in expected_primary.items():
        for m, exp in (
            ("envelope", exp_env),
            ("largest_gap", exp_gap),
            ("raster", exp_ras),
            ("random", exp_rnd),
        ):
            got = (table[wt][m]["rmse_nm"], table[wt][m]["proxy_collisions"])
            require(got == exp, f"{wt}/{m} mismatch: got {got}, expected {exp}")

    # Preserve negative counterexamples across walls
    worse_rmse_walls = [
        wt for wt in WALL_TYPES if table[wt]["envelope"]["rmse_nm"] > table[wt]["largest_gap"]["rmse_nm"]
    ]
    both_improved_walls = [
        wt
        for wt in WALL_TYPES
        if table[wt]["envelope"]["rmse_nm"] < table[wt]["largest_gap"]["rmse_nm"]
        and table[wt]["envelope"]["proxy_collisions"] < table[wt]["largest_gap"]["proxy_collisions"]
    ]
    require(worse_rmse_walls == ["undercut", "stepped", "curved"], f"unexpected worse-RMSE walls: {worse_rmse_walls}")
    require(
        both_improved_walls == ["scalloped", "strong_roughness", "pit_bump"],
        f"unexpected both-improved walls: {both_improved_walls}",
    )

    # Verify documented limitation: margin labels share identical results with non-margin baselines
    for wt in WALL_TYPES:
        for base in ("nav3d_safe", "uncertainty_only", "largest_gap", "raster", "random"):
            require(
                table[wt][base] == table[wt][f"{base}_margin"],
                f"expected shared behavior between {base} and {base}_margin on {wt}",
            )
    identical_to_legacy = [
        wt for wt in WALL_TYPES if table[wt]["envelope"] == table[wt]["nav3d_safe"] == table[wt]["uncertainty_only"]
    ]
    require(len(identical_to_legacy) == 5, f"expected 5/6 walls where envelope == legacy labels, got {identical_to_legacy}")

    # 2. Separate synthetic block closed-loop visibility demonstration (steps 0..8)
    steps = [int(r["step"]) for r in loop_rows]
    hidden = [float(r["hidden_wall_unseen_frac"]) for r in loop_rows]
    cutout = [float(r["cutout_wall_unseen_frac"]) for r in loop_rows]

    require(steps == list(range(9)), f"unexpected block steps: {steps}")
    require(all(hidden[i] >= hidden[i + 1] for i in range(8)), "hidden wall unseen fraction not monotone")
    require(all(cutout[i] >= cutout[i + 1] for i in range(8)), "cutout wall unseen fraction not monotone")
    require(hidden[0] == 1.0 and hidden[8] == 0.0, "unexpected hidden wall start/end")
    require(round(cutout[0], 6) == 0.099375 and cutout[4] == 0.0 and cutout[8] == 0.0, "unexpected cutout start/end")

    first_zero_hidden = next(i for i, v in enumerate(hidden) if v == 0.0)
    first_zero_cutout = next(i for i, v in enumerate(cutout) if v == 0.0)
    require(first_zero_hidden == 8 and first_zero_cutout == 4, "unexpected zero-coverage step")

    compact_comparison = {
        wt: {
            "envelope_rmse_nm": table[wt]["envelope"]["rmse_nm"],
            "largest_gap_rmse_nm": table[wt]["largest_gap"]["rmse_nm"],
            "raster_rmse_nm": table[wt]["raster"]["rmse_nm"],
            "random_rmse_nm": table[wt]["random"]["rmse_nm"],
            "envelope_proxy_collisions": table[wt]["envelope"]["proxy_collisions"],
            "largest_gap_proxy_collisions": table[wt]["largest_gap"]["proxy_collisions"],
        }
        for wt in WALL_TYPES
    }

    return {
        "task": "3.17",
        "scope": "synthetic_dev_wall_counterexample_and_block_visibility_only_private_real_cloud_excluded",
        "counts": {
            "dev_records": len(dev_rows),
            "wall_shapes": len(WALL_TYPES),
            "instances_per_shape": 10,
            "method_labels": len(METHODS),
            "moves_per_instance": 8,
            "synthetic_block_steps": len(loop_rows),
        },
        "dev_wall_comparison": compact_comparison,
        "synthetic_block_loop": {
            "hidden_wall_start_unseen": hidden[0],
            "hidden_wall_zero_at_step": first_zero_hidden,
            "cutout_wall_start_unseen": round(cutout[0], 6),
            "cutout_wall_zero_at_step": first_zero_cutout,
        },
        "limitations": {
            "envelope_prototype_killed_in_dev": True,
            "heldout_final_run_completed": False,
            "real_wall_data_included": False,
            "operator_validation_completed": False,
            "envelope_worse_rmse_than_largest_gap_on": worse_rmse_walls,
            "undercut_tradeoff": "95.515 vs 52.979 nm (+42.536 nm worse RMSE) despite 0 vs 30 coarse proxy flags",
            "stepped_tradeoff": "57.334 vs 52.681 nm worse RMSE at equal 0 vs 0 proxy flags",
            "shared_behavior_walls_envelope_eq_legacy": len(identical_to_legacy),
            "margin_baselines_identical_to_unmargined": True,
            "zero_proxy_flags_certifies_physical_clearance": False,
            "block_visibility_guarantees_reconstruction_accuracy": False,
        },
    }


def main() -> int:
    try:
        summary = verify()
    except (OSError, ValueError, KeyError, ArithmeticError) as err:
        print(f"FAIL 3.17 {err}", file=sys.stderr)
        return 1
    c = summary["dev_wall_comparison"]
    b = summary["synthetic_block_loop"]
    print(
        "PASS 3.17 "
        f"scope={summary['scope']} "
        f"rows=660+9 "
        f"undercut_env_vs_gap={c['undercut']['envelope_rmse_nm']:.3f}_vs_{c['undercut']['largest_gap_rmse_nm']:.3f}nm(flags=0_vs_30) "
        f"stepped={c['stepped']['envelope_rmse_nm']:.3f}_vs_{c['stepped']['largest_gap_rmse_nm']:.3f}nm(flags=0_vs_0) "
        f"scalloped={c['scalloped']['envelope_rmse_nm']:.3f}_vs_{c['scalloped']['largest_gap_rmse_nm']:.3f}nm(flags=2_vs_49) "
        f"block_zero_step=cutout@{b['cutout_wall_zero_at_step']},hidden@{b['hidden_wall_zero_at_step']}"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
