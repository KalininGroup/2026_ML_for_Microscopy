"""Check the Geometry headline from the saved aggregate tables, without a simulator."""
import csv
from math import fsum, isclose
from pathlib import Path
from runpy import run_path


STUDY = Path(__file__).resolve().parent / "study"
IDENTIFICATION = STUDY / "evidence" / "identifiability" / "released"
POSITION = "gun_deflector.z_mm"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def class_counts(properties):
    """Rebuild the unresolved-reference row from individual property counts."""
    with (IDENTIFICATION / "margins.csv").open(newline="", encoding="utf-8") as f:
        unresolved = {
            r["parameter"] for r in csv.DictReader(f)
            if r["method"] == "full" and float(r["nominal_sd_over_prior"]) >= 0.5
        }
    check(len(unresolved) == 5, "Expected five unresolved reference properties")
    with (IDENTIFICATION / "ref_matrix.csv").open(newline="", encoding="utf-8") as f:
        reference = {
            r["method"]: (int(r["well"]), int(r["coarse"]), int(r["not"]))
            for r in csv.DictReader(f) if r["reference"] == "not"
        }
    counts = {}
    for method, expected in (("full", (251, 63, 1)), ("original", (251, 1, 63))):
        rows = [r for r in properties if r["arm"] == method and r["parameter"] in unresolved]
        counts[method] = tuple(sum(int(r[k]) for r in rows)
                               for k in ("well", "coarse", "unresolved"))
        check(counts[method] == reference[method] == expected, f"Class mismatch for {method}")
    return counts


def main():
    # Reuse the frozen digest and consistency checks without modifying the study.
    audit = run_path(str(STUDY / "science" / "check63.py"))
    data = audit["read_exports"](audit["DEFAULT"])
    audit["reconcile"](data)
    properties = data["properties"]
    summaries = {r["arm"]: r for r in data["summary"]}
    scores, errors, covered = {}, {}, {}

    for method in ("distance", "full"):
        rows = [r for r in properties if r["arm"] == method]
        check(len(rows) == 52, "Expected all 52 components")
        position = next(r for r in rows if r["parameter"] == POSITION)
        covered[method] = int(position["covered"])
        errors[method] = 1000 * float(position["mae_native"])  # mm to micrometres
        # Each property has equal weight across the same 63 instruments.
        scores[method] = fsum(
            0.6 * float(r["accuracy"]) + 0.4 * float(r["interval"]) for r in rows
        ) / len(rows)
        check(isclose(scores[method], float(summaries[method]["total"]), abs_tol=1e-12,
                      rel_tol=0), f"Practice score mismatch for {method}")

    delta = errors["distance"] - errors["full"]
    percent = 100 * delta / errors["distance"]
    contrast = next(r for r in data["contrasts"]
                    if r["metric"] == "height_saved_mm" and r["against"] == "distance")
    check(isclose(delta, 1000 * float(contrast["full_advantage"]), abs_tol=1e-9, rel_tol=0),
          "The difference between means disagrees with the archived paired mean")
    check(covered == {"distance": 55, "full": 54}, "Unexpected axial coverage")
    counts = class_counts(properties)
    low, high = (1000 * float(contrast[k]) for k in ("lower", "upper"))

    print("PASS | 63 simulated practice instruments | 102 images and 51 units each")
    print("Fit                            Axial MAE    Covered (±2 SD)    52-property score")
    for key, label in (("distance", "Displacement alone"), ("full", "Width + recalibration")):
        print(f"{label:28s} {errors[key]:8.3f} µm        {covered[key]}/63            {scores[key]:.6f}")
    print(f"Mean axial error reduction   {delta:.3f} µm ({percent:.2f}%)")
    print(f"Archived 95% interval for the mean reduction   {low:.0f}–{high:.0f} µm")
    print(f"Practice score change   {scores['full'] - scores['distance']:+.6f}")
    print("315 reference-unresolved entries, ordered as well identified / coarse / unresolved")
    for key in ("full", "original"):
        print(f"  {key:10s}", " / ".join(map(str, counts[key])))
    print("Saved aggregates only. No individual case replay, resampling or acquisition.")


if __name__ == "__main__":
    main()
