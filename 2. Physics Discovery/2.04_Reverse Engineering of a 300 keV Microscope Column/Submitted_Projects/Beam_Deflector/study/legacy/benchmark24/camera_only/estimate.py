"""Reproduce one study estimate from camera summaries alone.

This module intentionally imports neither the challenge generator nor its scorer.
Inputs must be a single Level 1 or 2 record with nominal design and camera moments.
"""
import argparse
import json
from pathlib import Path
import sys

from design import nom

HERE = Path(__file__).resolve().parent


def infer_l1(record):
    from anchor import adjust, scale_for
    from fit import solve
    from refine import bundle

    obs = record["obs"]
    reference = json.loads((HERE / "reference.json").read_text())
    corrections, width_change, _ = scale_for(obs, reference)
    point, _, _ = solve(nom, obs, "full")
    beam, _, _ = bundle(nom, obs, point, steps=4)
    estimates, rms, _ = bundle(nom, adjust(obs, corrections), beam, steps=3)
    # The prior calibration panel fixed this uncertainty multiplier before evaluation.
    for parameters in estimates.values():
        for value in parameters.values():
            value[1] *= 1.6884184304127936
    return {
        "level": "L1",
        "frames": 19,
        "estimates": estimates,
        "width_change": width_change,
        "residual_rms": rms,
    }


def infer_l2(record):
    import inverse
    import condenser

    obs, orders = record["obs"], record["det"]
    first = inverse.fit(obs, orders, use_bragg=True, use_radii=True)
    c = json.loads((HERE / "calibration.json").read_text())
    solution = condenser.solve(obs, c["slope"], c["factors"])
    first["c3_lens"] = {
        key: [x, sigma] for key, x, sigma in zip(
            ["z_mm", "half_width_mm", "gain"], solution["params"], solution["sigma"]
        )
    }
    return {
        "level": "L2",
        "frames": 38,
        "estimates": first,
        "usable_diffraction_vectors": sum(o is not None for o in orders),
    }


def infer(record):
    if not set(record) <= {"obs", "nom", "det"}:
        raise ValueError("Input must contain only observed camera data and the nominal design")
    # The serialized reference and Mac ray engine differ in the last digits
    # of peak_field_T_at_1. Preserve exact checks for every other constant.
    current=record["nom"]
    if set(current)!=set(nom):
        raise ValueError("unexpected public column")
    for element,params in nom.items():
        row=current[element]
        if set(row)!=set(params):
            raise ValueError("unexpected public schema")
        for key,v in params.items():
            if row[key]!=v and not (key=="peak_field_T_at_1" and abs(row[key]-v)<1e-13):
                raise ValueError("unexpected public parameter "+element+"."+key)
    n = len(record["obs"])
    if n == 19 and "det" not in record:
        return infer_l1(record)
    if n == 34 and len(record.get("det", [])) == 8:
        return infer_l2(record)
    raise ValueError("Use the 19-frame L1 or the 34+4-frame L2 camera protocol")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    answer = infer(json.loads(args.input.read_text()))
    assert "mlm3.column_oracle" not in sys.modules
    print(json.dumps(answer, allow_nan=False, indent=2))
