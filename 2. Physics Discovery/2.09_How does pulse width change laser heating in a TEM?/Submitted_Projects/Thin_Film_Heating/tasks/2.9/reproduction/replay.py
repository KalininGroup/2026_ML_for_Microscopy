"""Offline reproducible replay for MIC3 Task 2.9 (Laser pulse heating in TEM).

Python 3.10+ standard library only. No arguments required. CWD-independent.
Verifies SHA-256 digests of the compact evidence tables and packaged standalone
v4 solver files, recomputes measurement-design criteria, paired interval widths,
sensitivity-to-CW gaps, BDF trajectory discrepancy across 301 time steps, and
separate earlier-fit reference bounds directly from saved rows, and rejects
tampering even under `python3 -O`.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent

EXPECTED_SHA256 = {
    "evidence_paired_summary.csv": "3119cfedc86b2d332b22d586cfa5f9f5644c1b4a21f2bcef2326e7b88743ea49",
    "evidence_measurement_design.csv": "8e4d3a31b4edbcde76ff754a7cefd9deb6ba8762cfcc2f9bb6d5613945dfe2ab",
    "evidence_sensitivity.csv": "4035a450d80f4d4f4245c130e2f22dfb4f59e132afbc3678a697c80c5c72745c",
    "evidence_bdf_trajectory.csv": "51cf429a0cdb627fa3ef3529ba60124f0f90005c4aa73af2097eb55b6f9f137b",
    "evidence_earlier_fit.csv": "0912087a89897acb3b43b1aacb0a765a26ddbbf45702cf10fedc9d95eb913503",
    "solver/inputs.csv": "59e22358c9d65040f3b2f610d8cca9cde36bd8e0edb2fabb3d9c8981943f3b43",
    "solver/requirements.txt": "b5d7d32dbb9df1b801abc1070caf6870a54af542248e03991107040e13a81dd6",
    "solver/v4/heat2.py": "396533233dd59364f106d5de4d40144efc6879ea9f2a6607072d76f6130a7226",
    "solver/v4/draws.py": "eac6aeccc9141004fa024b9abd52afd5b48878e8924315944e324b20e44173d1",
    "solver/v4/sensitivity.py": "045492aa90dfab9e047c38f418de704d032ed27a9342b4335dc79aad5dc9f046",
    "solver/v4/bdf_check.py": "2f9406121556af53ee56b68d5f1e92ec5eb5d2a2f15c8a273c7a1c4add8b42c8",
    "solver/v4/test_heat2.py": "a9f9edf4c5bffda5b6e4458319f6b612c3f1328adcb2563a64968b49ef2e4e65",
    "solver/v4/dashboard.py": "4cf633e876eef477f8f5fd5e3de8e03b69a790ba6cca3db10b8a8256510d5f32",
    "solver/v4/run_all.sh": "46a663e5534e41c4125f1a0028afa959d54a6052df2ab9d1f2c6280c91002d72",
}

LIMITATIONS = [
    "Same-model synthetic study only; no observed transition, damage threshold, or transient film thermometry exists.",
    "Shorter pulse (300 us vs 10 ms at 9.2 mW) cuts incident energy 33.3x (2.76 vs 92.0 uJ); an equal-energy control is missing.",
    "Default coated-pulse slope (105.91 K/mW) exceeds the bare 77 K CW comparison (16.86 K/mW) by 6.28x; no tested in-range single factor or pair reaches within 20%, and unweighted endpoints (929-4079 K) remain physically unresolved.",
    "Shared film/membrane temperature, circular geometry, fixed linear properties, linearized radiation, and no separate WSex layer or vertical interface resistance; power likelihoods omit draw-dependent scale normalization.",
    "BDF check (max diff 6.78e-6 K across 301 steps) validates time-stepping on the same equations only; planned explicit RK4 comparison is absent.",
    "Earlier CW-fitted model (4,000 draws, seed 0) uses different priors, geometry, and calibration and must not be pooled with v4.",
    "regions-unverified.py is excluded because movie frame 78 power mapping is unverified.",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_verified_bytes(rel: str, normalize_lf: bool = False) -> bytes:
    path = HERE / rel
    require(path.is_file(), f"missing required file: {rel}")
    data = path.read_bytes()
    if normalize_lf:
        data = data.replace(b"\r\n", b"\n")
    digest = hashlib.sha256(data).hexdigest()
    require(digest == EXPECTED_SHA256[rel], f"sha256 mismatch for {rel}: got {digest}")
    return data


def load_csv(rel: str) -> list[dict[str, str]]:
    raw = read_verified_bytes(rel, normalize_lf=True)
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def main() -> int:
    # Verify all packaged solver files
    for rel in EXPECTED_SHA256:
        if rel.startswith("solver/"):
            read_verified_bytes(rel, normalize_lf=False)

    # 1. Paired summary (2 rows: unweighted, cw_weighted)
    paired_rows = load_csv("evidence_paired_summary.csv")
    require(len(paired_rows) == 2, f"expected 2 paired rows, got {len(paired_rows)}")
    paired = {r["condition"]: r for r in paired_rows}
    require(set(paired) == {"unweighted", "cw_weighted"}, "unexpected paired conditions")

    unw = paired["unweighted"]
    cww = paired["cw_weighted"]
    require(int(unw["seed"]) == 290417 and int(unw["draws"]) == 500, "unexpected seed/draws")
    prior_width = float(unw["diff_q95_K"]) - float(unw["diff_q05_K"])
    cw_width = float(cww["diff_q95_K"]) - float(cww["diff_q05_K"])
    require(round(prior_width, 2) == 628.74, f"prior width mismatch: {prior_width}")
    require(round(float(unw["diff_q50_K"]), 2) == -251.84, "unweighted median mismatch")
    require(round(float(cww["diff_q50_K"]), 2) == -123.78, "CW-weighted median mismatch")
    require(float(unw["share_short_cooler"]) == 1.0 and float(cww["share_short_cooler"]) == 1.0, "cooler share mismatch")
    require(round(float(cww["ess"]), 2) == 96.81, "CW ESS mismatch")

    power_mw = float(unw["pulse_power_mW"])
    long_uJ = power_mw * 1e-3 * float(unw["long_width_s"]) * 1e6
    short_uJ = power_mw * 1e-3 * float(unw["short_width_s"]) * 1e6
    require(round(long_uJ, 2) == 92.0 and round(short_uJ, 2) == 2.76, "pulse energy mismatch")

    # 2. Measurement design (3 assumed observations, 200 hidden cases)
    design_rows = load_csv("evidence_measurement_design.csv")
    require(len(design_rows) == 3, f"expected 3 measurement design rows, got {len(design_rows)}")
    design_results = {}
    for row in design_rows:
        obs = row["observation"]
        require(int(row["hidden_draws"]) == 200, f"unexpected hidden_draws for {obs}")
        cov = float(row["coverage_90"])
        width = float(row["median_interval_width_K"])
        narrowing = 1.0 - width / prior_width
        cov_ok = 0.85 <= cov <= 0.95
        width_ok = narrowing >= 0.10
        design_results[obs] = {
            "coverage_pct": round(100.0 * cov, 1),
            "median_width_K": round(width, 2),
            "narrowing_pct": round(100.0 * narrowing, 1),
            "cov_ok": cov_ok,
            "width_ok": width_ok,
            "passes_both": cov_ok and width_ok,
        }

    require(
        design_results == {
            "temperature_trace": {
                "coverage_pct": 49.0,
                "median_width_K": 97.27,
                "narrowing_pct": 84.5,
                "cov_ok": False,
                "width_ok": True,
                "passes_both": False,
            },
            "known_transition_power": {
                "coverage_pct": 88.0,
                "median_width_K": 431.74,
                "narrowing_pct": 31.3,
                "cov_ok": True,
                "width_ok": True,
                "passes_both": True,
            },
            "absorbed_power": {
                "coverage_pct": 88.0,
                "median_width_K": 576.88,
                "narrowing_pct": 8.2,
                "cov_ok": True,
                "width_ok": False,
                "passes_both": False,
            },
        },
        f"measurement design mismatch: {design_results}",
    )
    passing_designs = [k for k, v in design_results.items() if v["passes_both"]]
    require(passing_designs == ["known_transition_power"], f"unexpected passing designs: {passing_designs}")

    # 3. Sensitivity study (13 rows: 7 one-factor + 6 multi/alt)
    sens_rows = load_csv("evidence_sensitivity.csv")
    require(len(sens_rows) == 13, f"expected 13 sensitivity rows, got {len(sens_rows)}")
    baseline_slope = float(sens_rows[0]["baseline_K_per_mW"])
    cw_target = float(sens_rows[0]["cw_target_K_per_mW"])
    require(round(baseline_slope, 2) == 105.91, f"baseline slope mismatch: {baseline_slope}")
    require(round(cw_target, 2) == 16.86, f"CW target mismatch: {cw_target}")

    in_range_within_20pct = 0
    in_range_total = 0
    out_range_within_20pct = 0
    out_range_total = 0
    for row in sens_rows:
        lo = float(row["low_K_per_mW"])
        hi = float(row["high_K_per_mW"])
        min_rel_gap = min(abs(lo - cw_target), abs(hi - cw_target)) / cw_target
        within = min_rel_gap <= 0.20
        if row["in_stated_range"] == "True":
            in_range_total += 1
            in_range_within_20pct += int(within)
        else:
            out_range_total += 1
            out_range_within_20pct += int(within)
    require(in_range_total == 12 and in_range_within_20pct == 0, "in-range CW gap check failed")
    require(out_range_total == 1 and out_range_within_20pct == 1, "outside-range CW gap check failed")

    # 4. BDF trajectory check (301 time steps x 3 summaries = 903 temperature pairs)
    bdf_rows = load_csv("evidence_bdf_trajectory.csv")
    require(len(bdf_rows) == 301, f"expected 301 BDF trajectory rows, got {len(bdf_rows)}")
    max_bdf_diff = 0.0
    for idx, row in enumerate(bdf_rows):
        require(int(row["step"]) == idx, f"non-sequential BDF step at {idx}")
        for col_a, col_b in (
            ("exact_hole_mean_K", "bdf_hole_mean_K"),
            ("exact_center_K", "bdf_center_K"),
            ("exact_edge_K", "bdf_edge_K"),
        ):
            diff = abs(float(row[col_a]) - float(row[col_b]))
            if diff > max_bdf_diff:
                max_bdf_diff = diff
    require(abs(max_bdf_diff - 6.7808819039782975e-06) < 1e-10, f"BDF max diff mismatch: {max_bdf_diff}")
    require(max_bdf_diff <= 2.0, "BDF discrepancy exceeded 2 K tolerance")

    # 5. Separate earlier CW-fitted reference (3 rows, unpooled)
    ear_rows = load_csv("evidence_earlier_fit.csv")
    require(len(ear_rows) == 3, f"expected 3 earlier-fit rows, got {len(ear_rows)}")
    ear = {r["case"]: r for r in ear_rows}
    require(int(ear["S1 graphene, long"]["draws"]) == 4000, "earlier draws mismatch")
    require(round(float(ear["S1 graphene, long"]["fitted_q50_K"]), 0) == 408, "earlier graphene median mismatch")
    require(round(float(ear["S2 MoSe2, long"]["fitted_q50_K"]), 0) == 605, "earlier MoSe2 long median mismatch")
    require(round(float(ear["S2 MoSe2, short"]["fitted_q50_K"]), 0) == 536, "earlier MoSe2 short median mismatch")
    require(round(float(ear["S2 MoSe2, short"]["drop_q50_K"]), 0) == 62, "earlier drop median mismatch")
    require(all(float(r["zero_power_max_K"]) == 0.0 for r in ear_rows), "earlier zero-power rise must be 0.0")

    report = {
        "task": "2.9",
        "scope": "offline replay of v4 paired draws (500 prior, 200 hidden), measurement design (3 observations), sensitivity (13 scenarios), BDF trajectory (301 steps / 903 pairs), separate earlier-fit summary (3 cases), and 9 standalone v4 solver files",
        "verified_files": len(EXPECTED_SHA256),
        "v4_paired": {
            "seed": 290417,
            "draws": 500,
            "hidden_draws": 200,
            "unweighted_diff_median_K": round(float(unw["diff_q50_K"]), 2),
            "unweighted_prior_width_K": round(prior_width, 2),
            "cw_weighted_diff_median_K": round(float(cww["diff_q50_K"]), 2),
            "cw_weighted_width_K": round(cw_width, 2),
            "cw_ess": round(float(cww["ess"]), 2),
            "incident_energy_uJ": {"10ms": round(long_uJ, 2), "300us": round(short_uJ, 2)},
        },
        "measurement_design": design_results,
        "sensitivity_vs_cw": {
            "default_coated_pulse_K_per_mW": round(baseline_slope, 2),
            "bare_77K_cw_target_K_per_mW": round(cw_target, 2),
            "ratio_default_over_cw": round(baseline_slope / cw_target, 2),
            "in_stated_range_within_20pct": f"{in_range_within_20pct}/{in_range_total}",
            "outside_stated_range_within_20pct": f"{out_range_within_20pct}/{out_range_total}",
        },
        "bdf_time_step_check": {
            "steps": len(bdf_rows),
            "temperature_pairs": len(bdf_rows) * 3,
            "max_abs_diff_K": max_bdf_diff,
            "rk4_present": False,
        },
        "earlier_fit_separate_unpooled": {
            "draws": 4000,
            "effective_draws": round(float(ear["S1 graphene, long"]["effective_draws"]), 2),
            "graphene_10ms_median_K": round(float(ear["S1 graphene, long"]["fitted_q50_K"]), 2),
            "mose2_10ms_median_K": round(float(ear["S2 MoSe2, long"]["fitted_q50_K"]), 2),
            "mose2_300us_median_K": round(float(ear["S2 MoSe2, short"]["fitted_q50_K"]), 2),
            "paired_drop_median_K": round(float(ear["S2 MoSe2, short"]["drop_q50_K"]), 2),
        },
        "limitations": LIMITATIONS,
    }
    print(
        "PASS 2.9 | scope=offline_saved_rows+v4_solver_digests "
        f"| files={len(EXPECTED_SHA256)} "
        f"| design_pass={len(passing_designs)}/3 (known_transition_power cov=88.0% narrow=31.3%; "
        f"trace cov=49.0% FAIL; absorbed narrow=8.2% FAIL) "
        f"| paired_unweighted={round(float(unw['diff_q50_K']))}K width={prior_width:.2f}K "
        f"| sens_in_range_within_20pct={in_range_within_20pct}/{in_range_total} "
        f"| bdf_max_diff={max_bdf_diff:.2e}K (n={len(bdf_rows)})"
    )
    print(json.dumps(report, indent=2, sort_keys=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"FAIL 2.9 {exc}", file=sys.stderr)
        sys.exit(1)
