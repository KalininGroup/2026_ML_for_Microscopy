"""Markdown tables from aggregate products. No reading or recomputing tune predictions."""
from pathlib import Path
import json
import os
import sys

ORDER = ("official", "interior", "nominal", "offset", "scale", "affine", "reg1", "reg2",
         "reg3", "curve", "bias", "tip", "joint")
LEVELS = ("easy", "medium", "hard")
GROUPS = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")


def table(head, rows):
    lines = [head.split("|"), ["---"] * (head.count("|") + 1), *rows]
    assert all(len(row) == len(lines[0]) for row in lines)
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def hit(r, k):
    return f'{r[k + "_n"]}/{r["n"]} ({r[k]:.1%})'


def metric_table(data, order):
    rows = []
    for name in order:
        row = data[name]
        for level in LEVELS:
            r = row["metrics"][level]
            rows.append([name, level, hit(r, "near"), hit(r, "exact"),
                         f'{r["mean_dtheta"]:.5f}', f'{r["mean_deps"]:.4f}'])
    return table("Arm|Level|Near|Exact|Angle MAE (°)|ε MAE", rows)


def pilot_table(data):
    return table("Arm|Build (s)|Mean (ms)|Max (ms)|60 maps (s)|240 maps (s)", [
        [name, f'{r["build"]:.2f}', f'{1000*r["mean"]:.2f}', f'{1000*r["max"]:.2f}',
         f'{r["projected60"]:.2f}', f'{r["projected240"]:.2f}']
        for name in ORDER for r in [data["timing"][name]]])


def transition(row, outcome):
    v = row[outcome]
    return f'{v["rescue"]}/{v["loss"]}'


def paired(row):
    lo, hi = row["interval_pp"]
    return f'{row["delta_pp"]:+.2f} [{lo:.2f}, {hi:.2f}]'


def training_table(data):
    lines, profiles, gaps, changes = [], [], [], []
    for name in ORDER:
        row = data[name]
        c = row["contrasts"]
        lines.append([name, f'{row["metrics"]["overall"]:.2%}', row["near"], row["exact"],
                      paired(c["official"]), paired(c["nominal"]),
                      f'{row["build_seconds"]:.2f}', f'{row["prediction_seconds"]:.2f}'])
        p = row["profiles"]
        profiles.append([name] + [f'{p[g]["near"]}/{p[g]["exact"]}' for g in GROUPS]
                        + [row["confusion"][k] for k in ("theta", "eps", "w0w1")])
        changes.append([name] + [transition(c[ref]["transition"], key)
                                 for ref in ("official", "nominal") for key in ("near", "exact")])
        d = row["details"]
        if d:
            s = d["penalized"]
            gaps.append([name, f'{s["peak"]["mean"]:.4f}', f'{s["gap"]["median"]:.4f}',
                         f'{d["raw"]["gap"]["median"]:.4f}', f'{s["outside"]["mean"]:.4f}',
                         f'{s["far_gap"]["median"]:.4f}', s["ties"], d["boundary"],
                         d["gain_n"], d["gain_lost"], d["gain_still_wrong"]])
    return "\n\n".join([
        table("Arm|W|Near|Exact|Δ official [95%]|Δ nominal [95%]|Build s|Predict s", lines),
        "Each profile cell shows near / exact counts out of 12. Last columns count marginal failures of the near criterion out of 48, which may overlap.",
        table("Arm|Noisy tip|Warm broad|Miscalibrated|Mixed|θ|ε|Ratio", profiles),
        "Rescues / losses out of 48 for each comparator.",
        table("Arm|Near vs official|Exact vs official|Near vs nominal|Exact vs nominal", changes),
        "For each A1 arm, peak and outside are mean winning score and mean best score outside its near neighborhood. Gaps are medians to second place, second place by raw score along the search path, and the best distant triple. Boundary counts maps where any winning coordinate reached a box bound. The last three columns count maps with increased winning correlation vs nominal, the subset losing a near hit and the subset staying wrong.",
        table("Arm|Peak|Gap|Raw gap|Outside|Far gap|Ties|Boundary|Higher ρ|Lost|Still wrong", gaps),
        metric_table(data, ORDER)])


def injection_table(data):
    recovery, errors = [], []
    for group in ("clean", "affine", "combined"):
        for arm in ("nominal", "direct", "known", "affine", "joint"):
            r = data["groups"][group][arm]
            s = r["metrics"]
            recovery.append([group, arm, hit(s, "near"), hit(s, "exact"),
                             transition(r["transitions"], "near"), transition(r["transitions"], "exact"),
                             f'{s["mean_dtheta"]:.5f}', f'{s["mean_deps"]:.4f}', f'{r["seconds"]:.3f}'])
            errors.append([group, arm] + [f'{r["mae"][k]:.5f}' for k in ("b", "a", "c", "delta", "gamma")]
                          + [f'{r["mean_rmse"]:.5f}', f'{r["pooled_rmse"]:.5f}'])
    return "\n\n".join([
        table("View|Arm|Near|Exact|Near R/L|Exact R/L|θ MAE (°)|ε MAE|Predict s", recovery),
        "R/L means rescues and losses vs nominal. Direct and known both receive the true calibration. Direct uses the full forward model, known uses the A1 approximation. Prediction excludes shared rendering and setup. Calibration columns show mean absolute errors, including residuals for coordinates fixed at nominal. RMSE in filling units is averaged over maps or pooled over all interior gates and maps.",
        table("View|Arm|b (V)|a (V/filling)|c (V/filling²)|δ (meV)|γ (meV/filling)|Mean RMSE|Pooled RMSE", errors)])

def tuning_table(data):
    rows = data["rows"]
    names = [target.split("/")[-1] for target in data["order"]]
    summary = []
    for name in names:
        r = rows[name]
        summary.append([name, f'{r["metrics"]["overall"]:.4%}', f'{r["near"]}/60',
                        f'{r["exact"]}/60', f'{r["delta_official_pp"]:+.2f}',
                        f'{r["delta_nominal_pp"]:+.2f}', f'{r["seconds"]:.2f}',
                        f'{r["wall"]:.2f}', "Yes" if r["eligible"] else "—"])
    return "\n\n".join([table("Arm|W|Near|Exact|Δ official (pp)|Δ nominal (pp)|Predict s|Wall s|Eligible",
                              summary), metric_table(rows, names)])


def main():
    base = Path(sys.argv[1])
    out = Path(os.environ["A1_OUTPUT"])
    for key, fn in (("pilot", pilot_table), ("controls", injection_table),
                    ("development", training_table), ("diagnostic", training_table),
                    ("tuning", tuning_table)):
        data = json.loads((base / (key + ".json")).read_text())
        if key in ("development", "diagnostic"):
            data = data["rows"]
        (out / (key + ".md")).write_text(fn(data) + "\n")


if __name__ == "__main__":
    main()
