"""Run acquisition before scoring. This module has no access to the target layers."""

from dataclasses import asdict
from math import isfinite

import numpy as np

from . import controls
from .dataset import (
    LONG,
    PANEL_SIZES,
    QUICK,
    SE,
    data_file,
    fields,
    locations,
    pixel_hash,
    prices,
    scan_id,
)
from .files import ROOT, check, checked, read_json, sha, write_csv, write_json
from .masks import mask_for
from .observations import Ledger, Observation
from .policy import DEFAULT_CAP, METHODS, decide, read_long
from .readouts import TOL


def diagnostics(ledger, decision):
    """Describe only the quick readout and the one follow-up actually acquired."""
    key = decision.v3_readout.removeprefix("quick_")
    quick = ledger.summary(QUICK, key)
    change = paid = 0.0
    if LONG in ledger.views:
        long = ledger.summary(LONG, "fixed")
        initial = decision.v3_point if decision.v2_flat else decision.v2_point
        change = 100 * abs(initial - decision.result.estimate)
        spread = long["span_pp"] if long["span_pp"] is not None else 100.0
        paid = max(spread / 2, 50 * abs(long["local"] - long["hard"]))
    elif SE in ledger.views:
        paid = 100 * abs(decision.result.estimate - decision.se_point)
    return {
        "span_pp": quick["span_pp"] if quick["span_pp"] is not None else 100.0,
        "hard_gap_pp": 100 * abs(quick["local"] - quick["hard"]),
        "long_change_pp": change,
        "paid_check_pp": paid,
    }


def transaction(observation, costs, budget=DEFAULT_CAP, method="unified"):
    """Run a fresh acquisition even when several methods share cached embeddings."""
    ledger = Ledger(observation, costs, budget)
    if method == "unified":
        decision = decide(ledger.acquire, costs, budget)
        result = decision.result
        details = asdict(decision)
        del details["result"]
        details.update(diagnostics(ledger, decision))
    else:
        controller = {"dinov3": controls.dinov3, "dinov2": controls.dinov2}[method]
        result = controller(ledger.acquire, costs, budget)
        details = {}

    bought = len(ledger.views) == 2
    check(bought == ("request" in result.steps), "Request and receipt differ")
    check(
        result.steps.endswith("report" if result.report else "flag"), "Release mismatch"
    )
    extra = "long" if LONG in ledger.views else "se"
    order = dict(
        method=method,
        estimate=result.estimate,
        accepted=int(result.report),
        steps=result.steps,
        views="+".join(ledger.views),
        cost=ledger.cost,
        cap=budget,
        first_charge=costs[QUICK],
        extra_charge=costs[ledger.views[-1]] if bought else 0.0,
        encodes=result.count,
        mask=result.mask,
        score_type=result.score_type,
        score_pp=result.score,
        model_gap_pp=result.gap,
        quick_sha256=ledger.source("quick"),
        extra_sha256=ledger.source(extra) if bought else "",
        **details,
    )
    packed = np.packbits(mask_for(ledger, order))
    order["mask_sha256"] = pixel_hash(packed)
    return order, packed


def alternatives(observation, costs):
    """Measure potential outcomes for the paper controls under separate charges.

    No values from here are passed to the three controllers. A forced SE check
    and a forced long read are two different hypothetical follow-ups.
    """
    quick = Ledger(observation, costs, costs[QUICK])
    decision = decide(quick.acquire, costs, quick.budget)
    result = decision.result
    needs_se = decision.reason.endswith("no SE budget")
    needs_long = decision.reason.endswith("no long budget")
    mean = (decision.v2_point + decision.v3_point) / 2 if needs_se else result.estimate

    repeat = Ledger(observation, costs, DEFAULT_CAP)
    small = repeat.acquire(QUICK)("small")
    point, report, *_ = read_long(small, repeat.acquire(LONG)("fixed"))
    confirm = Ledger(observation, costs, DEFAULT_CAP)
    confirm.acquire(QUICK)
    se = confirm.acquire(SE)("soft")
    return {
        "quick": result.estimate,
        "quick_ok": int(result.report),
        "quick_cost": quick.cost,
        "quick_encodes": result.count,
        "needs_long": int(needs_long),
        "quick_mean": mean,
        "mean_ok": int(needs_se or result.report),
        "long": point,
        "long_ok": int(report),
        "long_cost": repeat.cost,
        "se": se,
        "se_price": costs[SE],
        "se_cost": confirm.cost,
    }


def map_path(scan, folder, full):
    name = f"{scan}.npz"
    if folder is None:
        return data_file("maps/" + name)
    manifest = read_json(folder / "manifest.json")
    check(not full or manifest["full"], "Rebuild with --full for shifted positions")
    check(
        manifest["models"] == sha(data_file("models.json")), "Model inventory changed"
    )
    check(
        manifest["locations"] == sha(data_file("locations.csv")),
        "Crop inventory changed",
    )
    return checked(folder / name, manifest["files"][name])


def source_hashes():
    package = ROOT / "sem319"
    return {
        p.relative_to(package).as_posix(): sha(p) for p in sorted(package.rglob("*.py"))
    }


def predict(
    output, *, full=False, compare=False, budget=DEFAULT_CAP, maps=None, study=False
):
    """Write all orders and packed masks, then bind them to their inputs by digest."""
    check(isfinite(budget) and budget >= 0.5, "All fields require at least 0.5 units")
    check(
        not study or (compare and budget == DEFAULT_CAP),
        "Controls require the default budget",
    )
    methods = METHODS if compare else METHODS[:1]
    sources = source_hashes()
    orders, controls, scenarios, masks, inputs = [], [], [], {}, {}
    for region in fields():
        scan = scan_id(region)
        costs = prices(region)
        path = map_path(scan, maps, full)
        inputs[path.name] = sha(path)
        with np.load(path, allow_pickle=False) as archive:
            for site in locations(region):
                if not full and site["panel"] != "centre":
                    continue
                identity = {k: site[k] for k in ("panel", "scan", "window", "x", "y")}
                identity.update(roi=region["roi"], specimen=region["specimen"])
                observation = Observation(archive, site)
                for method in methods:
                    order, mask = transaction(observation, costs, budget, method)
                    masks[order["mask_sha256"]] = mask
                    group = orders if method == "unified" else controls
                    group.append(identity | order)
                if study and site["panel"] in ("centre", "shift2"):
                    scenarios.append(identity | alternatives(observation, costs))
        print(f"Predicted {region['roi']}", flush=True)

    expected = 12 * sum(PANEL_SIZES.values()) if full else 12
    check(
        len(orders) == expected and len(controls) == expected * (len(methods) - 1),
        "Incomplete trace",
    )
    check(sources == source_hashes(), "Source changed during prediction")
    write_csv(output / "trace.csv", orders)
    np.savez_compressed(output / "masks.npz", **masks)
    files = ["trace.csv", "masks.npz"]
    if compare:
        write_csv(output / "controls.csv", controls)
        files.append("controls.csv")
    if study:
        write_csv(output / "alternatives.csv", scenarios)
        files.append("alternatives.csv")
    write_json(
        output / "locked.json",
        {
            "methods": methods,
            "full": full,
            "budget": budget,
            "tolerance_pp": TOL,
            "sources": sources,
            "maps": inputs,
            "rebuilt": maps is not None,
            "data": sha(ROOT / "data/checksums.json"),
            "files": {f: sha(output / f) for f in files},
        },
    )
