"""Recompute the reported rates from aggregate counts. No training happens here."""

import csv
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"


def table(name):
    with (RESULTS / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def total(rows, field):
    return sum(float(row[field]) for row in rows)


def rate(rows):
    return 100 * total(rows, "passed") / total(rows, "n")


def leave_one_out(x, y):
    """Fit a straight line to three scan medians and predict the fourth."""
    return np.array([np.polyval(np.polyfit(x[x != h], y[x != h], 1), h) for h in x])


def verify():
    def check(label, observed, expected, digits=2):
        print(f"{label:<42} {observed:.{digits}f}")
        if round(observed, digits) != expected:
            raise ValueError(f"{label}: expected {expected}")

    print("Experimental summaries | percentages unless units shown")
    for r in table("map"):
        k = int(r["k"])
        i = int(r["method"] == "adaptive")
        check(
            f"{k} points, {r['method']}",
            100 * (1 - int(r["failed"]) / int(r["n"])),
            {75: [96.29, 99.90], 50: [88.45, 98.14], 30: [55.55, 88.35]}[k][i],
        )
        check(
            "    late minimum outside limit",
            100 * int(r["dip_failed"]) / int(r["n"]),
            {75: [2.05, 0.03], 50: [4.74, 1.72], 30: [18.13, 7.53]}[k][i],
        )
    for name, expected in zip(
        ["adaptive", "linear", "fourier", "residual", "vib"],
        [99.67, 97.07, 87.86, 77.0, 0.13],
    ):
        check(
            f"Six scans, {name}",
            rate([r for r in table("within_scan") if r["method"] == name]),
            expected,
        )
    for scan, pair in zip(
        ["P20", "P40", "P60", "P80"],
        [(37.06, 59.17), (64.67, 65.20), (50.06, 55.02), (39.20, 43.53)],
    ):
        for method, value in zip(["nn", "physics_nn"], pair):
            check(
                f"Held out {scan}, {method}",
                rate(
                    [
                        r
                        for r in table("transfer")
                        if r["scan"] == scan and r["method"] == method
                    ]
                ),
                value,
            )
    s = table("storage")
    hybrid = [r for r in s if r["method"] == "half-SZ3-0.099"]
    plain = [r for r in s if r["method"] == "SZ3"]
    lossless = [r for r in s if r["method"] == "delta-zstd"]
    if len(hybrid) != 15 or len(plain) != 5 or len(lossless) != 5:
        raise ValueError("Missing or duplicated storage benchmarks")
    check("Delta + Zstandard, MB", total(lossless, "encoded_bytes") / 1e6, 47.47)
    check("SZ3, MB", total(plain, "encoded_bytes") / 1e6, 17.16)
    check("Scored rows", total(hybrid, "n") / 3, 655290, 0)
    check("Invalid rows", total(hybrid, "invalid") / 3, 70, 0)
    check("Mean copies per run", total(hybrid, "fallback") / 3, 3483, 0)
    saved = total(hybrid, "encoded_bytes") / 3
    check("Deflection channel, MB", total(hybrid, "raw_bytes") / 3e6, 94.90)
    check("Compressed, MB", saved / 1e6, 10.04)
    check("Reduction", 100 * (1 - 3 * saved / total(hybrid, "raw_bytes")), 89.4, 1)
    check(
        "Reduction relative to SZ3",
        100 * (1 - saved / total(plain, "encoded_bytes")),
        41.5,
        1,
    )
    check(
        "Before full-row corrections",
        100 * (1 - total(hybrid, "fallback") / total(hybrid, "n")),
        99.47,
    )
    check(
        "Predicted points only, MAE (nN)",
        total(hybrid, "sum_abs_prediction_error_nN") / total(hybrid, "points"),
        0.088,
        3,
    )
    x, y, z = np.array([[float(v) for v in r.values()] for r in table("properties")]).T
    err = np.mean(abs(y - leave_one_out(x, y)))
    check("Median maximum MAE (nN)", err, 0.064, 3)
    check(
        "Median late minimum MAE (nN)", np.mean(abs(z - leave_one_out(x, z))), 1.605, 3
    )
    check("Maximum MAE reduction vs 5 nN", 100 * (1 - err / np.mean(abs(y - 5))), 62, 0)
    profiles = table("mean_curves")
    if len(profiles) != 28 or any(r["profile_pass"] != "False" for r in profiles):
        raise ValueError("Mean curve results changed")
    print("0 of 28 mean profiles passed.")
    verify_pairs()
    verify_offsets()
    verify_thresholds()


def verify_pairs():
    """Rebuild both margins independently for each map and change the dip threshold."""
    rows = table("paired")
    if len(rows) != 30 or len({(r["k"], r["criterion"]) for r in rows}) != 30:
        raise ValueError("Missing or duplicated paired comparisons")
    for r in table("map"):
        group = [p for p in rows if p["k"] == r["k"]]
        last = 0
        for p in group:
            both, u, a, f = [
                int(p[key])
                for key in ("both", "uniform_only", "adaptive_only", "neither")
            ]
            if min(both, u, a, f) < 0 or both + u + a + f != int(r["n"]):
                raise ValueError("Invalid paired table")
            n = both + (u if r["method"] == "uniform" else a)
            t = p["criterion"]
            if t != "all":
                if n < last:
                    raise ValueError("Nonmonotone count")
                last = n
            if t in ("all", "0.10"):
                field = "failed" if t == "all" else "dip_failed"
                if n + int(r[field]) != int(r["n"]):
                    raise ValueError("Paired results disagree with map")
    decisions = {r["criterion"]: r for r in rows if r["k"] == "30"}
    for name, t in [("all", 21496), ("0.10", 6944), ("0.50", -73)]:
        row = decisions[name]
        gain = int(row["adaptive_only"]) - int(row["uniform_only"])
        if gain != t:
            raise ValueError("Changed 30-point comparison")
        print(f"30 retained, {name} criterion, net curves gained {gain:+d}")
    print("Paired decisions agree with all six map rows.")


def verify_offsets():
    """Cross-check all starts against the original map and the independent rerun."""
    data = table("offsets")
    if len(data) != 13:
        raise ValueError("Expected 10 uniform patterns and 3 learned patterns")
    for k, reference in [
        (30, (55.88, 88.35, 0.0613)),
        (50, (92.24, 98.14, 0.0440)),
        (75, (96.51, 99.90, 0.0379)),
    ]:
        rows = [r for r in data if int(r["k"]) == k]
        index = {r["start"]: r for r in rows}
        if set(index) != {"selected", *(str(i) for i in range(150 // k))}:
            raise ValueError("Missing starting position")
        for row in rows:
            if int(row["n"]) != 65536 or int(row["hidden"]) != 65536 * (150 - k):
                raise ValueError("Incorrect sample count")
            if row["method"] != (
                "adaptive" if row["start"] == "selected" else "uniform"
            ):
                raise ValueError("Incorrect method")
            for feature in ["hidden", "maximum", "dip"]:
                avg, p50, p90, p95 = [
                    float(row[f"{feature}_{s}_nN"])
                    for s in ["mean", "p50", "p90", "p95"]
                ]
                if not (
                    np.isfinite([avg, p50, p90, p95]).all()
                    and avg >= 0
                    and 0 <= p50 <= p90 <= p95
                ):
                    raise ValueError("Invalid error distribution")
            if row["start"] in ["selected", "0"]:
                orig = next(
                    m
                    for m in table("map")
                    if m["method"] == row["method"] and int(m["k"]) == k
                )
                if int(row["passed"]) + int(orig["failed"]) != int(
                    row["n"]
                ) or not np.isclose(
                    float(row["dip_mean_nN"]), float(orig["dip_mae_nN"])
                ):
                    raise ValueError("Inconsistent map counts or errors")
        best = max(rate([r]) for r in rows if r["method"] == "uniform")
        learned = index["selected"]
        score = rate([learned])
        mae = float(learned["hidden_mean_nN"])
        if (round(best, 2), round(score, 2), round(mae, 4)) != reference:
            raise ValueError("Changed sampling comparison")
        print(
            f"{k} kept | best uniform {best:.2f}% | adaptive {score:.2f}% | hidden MAE {mae:.4f} nN"
        )
        if k == 30:
            for feature in ["hidden", "dip"]:
                field = feature + "_mean_nN"
                reduction = 100 * (1 - float(learned[field]) / float(index["0"][field]))
                print(
                    f"  {feature} MAE reduction vs first uniform start {reduction:.1f}%"
                )


def verify_thresholds():
    """Cross-check the original counts and compare all starts at each tolerance."""
    rows = table("thresholds")
    reference = {r["start"]: r for r in table("offsets") if r["k"] == "50"}
    expected = {1.0: (92.24, 98.14), 0.75: (78.50, 96.68), 0.5: (49.10, 92.55)}
    previous = {s: int(r["passed"]) for s, r in reference.items()}
    if len(rows) != len(reference) * len(expected):
        raise ValueError("Unexpected threshold table size")
    for scale, target in expected.items():
        group = {r["start"]: r for r in rows if float(r["limit_scale"]) == scale}
        if group.keys() != reference.keys():
            raise ValueError("Missing sampling pattern")
        for start, r in group.items():
            if any(r[key] != reference[start][key] for key in ("method", "k", "n")):
                raise ValueError("Sampling pattern or denominator changed")
            count = int(r["passed"])
            if not 0 <= count <= previous[start] or (
                scale == 1 and count != previous[start]
            ):
                raise ValueError("Inconsistent threshold counts")
            previous[start] = count
        uniform = max(rate([r]) for r in group.values() if r["method"] == "uniform")
        adaptive = rate([group["selected"]])
        if (round(uniform, 2), round(adaptive, 2)) != target:
            raise ValueError("Threshold rates disagree with README")
        print(
            f"50 kept | {scale:.0%} of limits | best uniform {uniform:.2f}% | guided {adaptive:.2f}%"
        )
