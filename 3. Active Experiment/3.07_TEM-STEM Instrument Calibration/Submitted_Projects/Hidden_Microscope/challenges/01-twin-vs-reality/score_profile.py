"""Score a recovered instrument profile against the answer key (Challenge 1, mystery-instrument track).

    python score_profile.py my_profile.json ANSWER.json

Each parameter scores 100·exp(−|error| / tolerance); the total is the mean. Tolerances are what a careful
calibration on real data achieves. Parameters missing from your profile score 0. The ellipticity axis only
counts in proportion to how elliptical the projector actually is (an axis means little at 0.2 %).
"""
import json
import math
import sys

TOL = {"CsUnc": 0.05, "Cc": 0.15, "dE": 0.08, "convTEM": 0.015, "magCal": 0.005, "camLCal": 0.005, "ellip": 0.003,
       "ellipAng": 5.0, "sourceSize": 0.1, "scanAspect": 0.005, "scanShear": 0.3}


def score(mine: dict, answer: dict) -> dict:
    per, weights = {}, {}
    for k, tol in TOL.items():
        if k not in answer:
            continue
        w = 1.0
        if k == "ellipAng":
            w = min(1.0, answer.get("ellip", 0) / 0.01)  # little weight when there is little ellipticity
        if k not in mine:
            per[k], weights[k] = 0.0, w
            continue
        err = mine[k] - answer[k]
        if k == "ellipAng":
            err = (err + 90) % 180 - 90  # an axis, not a direction
        per[k], weights[k] = round(100 * math.exp(-abs(err) / tol), 1), w
    total = sum(per[k] * weights[k] for k in per) / max(sum(weights.values()), 1e-9)
    return {"total": round(total, 1), "per_parameter": per}


if __name__ == "__main__":
    mine = json.load(open(sys.argv[1]))
    ans = json.load(open(sys.argv[2]))["profile"]
    print(json.dumps(score(mine, ans), indent=1))
