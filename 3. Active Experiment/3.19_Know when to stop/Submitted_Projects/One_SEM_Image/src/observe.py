"""Show a single sequential challenge decision, sealing it before optional reference access."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, VIEWS, dump, read_json, require, sha
from controller import CAPS, FIXED, MAIN_CAP, TOLERANCE, Report, decide, fixed
from field_replay import (
    CFG,
    PREDICTIONS,
    Dataset,
    Log,
    Replay,
    calibration,
    check_receipt,
    fold_id,
    train_gate,
)
from measure import Cached, expand
from score import iou

RECIPE = "aloe_pair"
ACTIONS = ("select", "forced", "low", "high", "fuse_low", "fuse_all")


def check_starter() -> None:
    """Check acquisition IDs and dwell without opening any hidden image or tracing."""
    regions = read_json(DATA / "starter/index.json")["regions"]
    require(
        len({region["roi"] for region in regions}) == len(regions) == 12, "Expected twelve fields"
    )
    ids = set()
    for region in regions:
        require(set(region["views"]) == set(VIEWS), "Missing detector or dwell")
        for view in region["views"].values():
            require(
                view["dwell_s"] > 0 and view["file_id"] not in ids,
                "Invalid dwell or duplicate image",
            )
            ids.add(view["file_id"])


def decide_region(
    ds: Dataset, roi: str, pool: str, method: str, cap: float, cache: Path
) -> tuple[Report, dict[str, Any]]:
    """Select the permitted ensemble, then reveal one test image per paid request."""
    require(pool in CFG["pools"] and cap in CAPS and method in ACTIONS, "Invalid invocation")
    matches = [e for e in ds.regions if e["roi"] == roi]
    require(len(matches) == 1 and not ds.synthetic, "Unknown challenge region")
    entry = matches[0]
    train = [e for e in ds.regions if e["specimen"] != entry["specimen"]]
    fold = fold_id({e["specimen"] for e in train})
    require(len(train) == 8 and len(fold) == 2, "Invalid split")
    sources = {}

    def engine(f: str) -> Cached:
        """Open the ensemble trained without the test specimen."""
        sources[f] = check_receipt(cache, RECIPE, pool, f)["index_sha256"]
        return Cached(cache, RECIPE, pool, f)

    predictor = engine(fold)
    if method in FIXED:
        report = fixed(Replay(entry, ds.image), predictor, method)
    else:
        engines = {k: engine(k) for k in fold}
        rows = calibration(ds, train, engines.__getitem__)
        rule = train_gate(rows, fold)
        budget = (entry["views"]["bse_low"]["dwell_s"] * 1e6 + cap + 1e-10) * 1024**2
        report = decide(
            Replay(entry, ds.image, budget=budget),
            predictor,
            rule,
            cap,
            allow_abstain=method == "select",
        )
    record = Log().append(entry, method, report, cap=None if method in FIXED else cap)
    record.update(
        training_specimens=fold,
        pool=pool,
        arm=RECIPE,
        source_indexes=sources,
        issued_fraction=report.fraction if report.accepted else None,
        mean_us=report.cost_proxy / 1024**2,
    )
    return report, record


def run(
    ds: Dataset,
    roi: str,
    pool: str,
    method: str,
    cap: float,
    cache: Path,
    out: Path,
    *,
    reveal: bool = False,
) -> dict[str, Any]:
    """Save candidate mask and invoice before opening the held-out reference if requested."""
    require(not out.exists(), "Choose a new output directory")
    report, record = decide_region(ds, roi, pool, method, cap, cache)
    out.mkdir(parents=True, exist_ok=False)
    mask = expand(report.mask)
    np.save(out / "candidate.npy", mask, allow_pickle=False)
    record["npy_sha256"] = sha(out / "candidate.npy")
    dump(out / "decision.json", record)
    print(roi, pool, method)
    for i, t in enumerate(report.steps, 1):
        risk = t.get("risk_pp")
        risk_text = f", estimated error {risk:.3f} pp" if risk is not None else ""
        print(
            f"{i}. {t['view']} -> {t['action']}{risk_text}, "
            f"cumulative {t['cost_proxy'] / 1024**2:g} us/pixel"
        )
    print(
        f"Issued area {report.fraction * 100:.3f}%"
        if report.accepted
        else "Withheld. The saved candidate is for audit only."
    )
    if reveal:
        sealed = sha(out / "decision.json")
        truth = ds.label(roi)
        error = 100 * abs(report.fraction - float(truth.mean()))
        check = {
            "decision_sha256": sealed,
            "reference_fraction": float(truth.mean()),
            "candidate_error_pp": error,
            "candidate_iou": iou(mask, truth),
            "accepted": report.accepted,
            "wrong_stop": bool(report.accepted and error > TOLERANCE),
            "reported_error_pp": error if report.accepted else None,
        }

        dump(out / "evaluation.json", check)
        print(f"Reference {truth.mean() * 100:.3f}%, candidate error {error:.3f} pp")
    return record


if __name__ == "__main__":
    check_starter()
    data = Dataset(DATA / "starter")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--region", choices=[e["roi"] for e in data.regions], default="AsCast_Detail_Nital"
    )
    p.add_argument("--pool", choices=CFG["pools"], default="compact")
    p.add_argument("--policy", choices=ACTIONS, default="select")
    p.add_argument(
        "--cap", type=float, choices=CAPS, help="Additional dwell limit for select and forced"
    )
    p.add_argument("--cache", type=Path, default=PREDICTIONS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reveal", action="store_true")
    args = p.parse_args()
    require(
        args.policy not in FIXED or args.cap is None,
        "Fixed controls do not accept budget overrides",
    )
    run(
        data,
        args.region,
        args.pool,
        args.policy,
        MAIN_CAP if args.cap is None else args.cap,
        args.cache,
        args.out,
        reveal=args.reveal,
    )
