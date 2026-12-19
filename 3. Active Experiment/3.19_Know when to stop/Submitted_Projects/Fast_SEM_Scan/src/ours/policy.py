"""E4: the sequential accept / request / abstain rule (PREREGISTRATION.md sections 6 and 8)
and its controls, from the cached outer probability maps and the frozen E3 risk models.

    python -m ours.policy --data data/processed --cache-root cache/probs \\
        --risk-models results/e3/risk_models.json --seeds 0 1 2 --out results/e4 \\
        --baseline-dirs results/public results/public_otsu [--arm bse_low se_low bse_high]

Arm: an ordered view list starting with bse_low; its states are its prefixes. For one
held-out region the rule acquires bse_low and assesses the state with the fold's frozen
risk model for that state (ours.reliability.assess); it accepts if the predicted error is
at most 5 pp, otherwise acquires the arm's next view if the budget level allows it, and
abstains when the arm has no further view or the level forbids it.

Budget levels (section 8, as caps; a fold = the held-out regions of one specimen): B0 no
extra view; B1 low-dwell extra views for every region, no high-dwell view; B25, B50, B100
low-dwell extras for every region and a high-dwell view (name ending in _high) for at most
25, 50, 100 % of the fold's regions, rounded down (1, 2, 4 of 4), given in the starter
Dataset's region order to the regions that reach that stage until the cap is used up.

Access (section 11): each region is a starter Replay built from its index entry, as the
starter benchmark builds it; a policy obtains a view only by Replay.request, and the
view's cached map and meta.json entry are handed out only once the Replay has acquired
it. No policy receives a Dataset, a label or another region's data. Order of work,
enforced by the label guard: (1) every policy that makes decisions runs and
decision_log.csv is written; (2) only then are held-out labels opened and scored.
numpy, scipy, OpenCV and matplotlib only; this module never imports torch.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

from reliable_sem.benchmark import summarize
from reliable_sem.core import Replay

from . import fuse
from . import reliability as rel
from .common import SETTINGS, VIEWS, LeakageError, code_sha256, sha256_file
from .evaluate import (  # shared with E1-E3; kept in one place because names may still shift
    PREREG_PATH,
    check_e3_entries,
    fold_caches,
    load_baselines,
    load_checked_map,
    macro_mean,
    prereg_footer,
    set_cost,
    start_run,
    view_cost,
    write_csv,
    write_json,
)

TOLERANCE_PP = rel.TOLERANCE_PP  # section 6: accept if the predicted error is at most 5 pp
THRESHOLD = SETTINGS["threshold"]
DEFAULT_ARM = ("bse_low", "se_low", "bse_high")
LEVELS = ("B0", "B1", "B25", "B50", "B100")
HIGH_SHARE = {"B0": 0.0, "B1": 0.0, "B25": 0.25, "B50": 0.5, "B100": 1.0}  # of the fold's regions
CONVENTIONS = ("charged", "se_free")
CONVENTION_LABELS = {"charged": "charged", "se_free": "SE free"}
DRAW_SEEDS = tuple(range(20))
CONTROLS = ("always_low", "always_bse_se_low", "always_high", "always_all", "always_se_low", "training_mean")
CONTROL_STATES = {"always_low": ("bse_low",), "always_bse_se_low": ("bse_low", "se_low"),
                  "always_high": ("bse_low", "bse_high")}
HEADLINE = ("coverage", "mae_all_pp", "mae_accepted_pp", "wrong_stop_fraction_of_all",
            "wrong_stop_fraction_of_accepted", "cost_charged_low_units", "cost_se_free_low_units")
SPREAD_KEYS = ("coverage", "mae_all_pp", "mae_accepted_pp", "wrong_stop_fraction_of_all")
ISCLOSE = {"rtol": 1e-12, "atol": 1e-6}  # as the starter's budget_matched_random
MISMATCH_SENTENCE = ("Known mismatch (PREREGISTRATION.md section 7): inner models saw one specimen, outer models "
                     "two, so inner errors are probably larger and limits fitted on them are cautious.")
COST_UNITS = "dwell microseconds x registered crop pixels (the starter's Replay proxy; not time or dose)"
CONTROL_STYLE = {"always_low": ("o", "#f47230"), "always_bse_se_low": ("s", "#00b894"),
                 "always_high": ("^", "#f2a600"), "always_all": ("D", "#ee7fac"),
                 "always_se_low": ("v", "#8e6bd1"), "training_mean": ("P", "#666666")}
OURS_COLOUR, RANDOM_COLOUR = "#257de0", "#555555"

DECISION_FIELDS = (
    "seed", "level", "fold", "specimen", "roi", "position", "high_cap", "step", "state", "estimate", "mode",
    "model", "model_inputs", *rel.FEATURES, "predicted_error_pp", "decision", "reason",
    "cost_charged_so_far", "cost_se_free_so_far",
)
RESULT_FIELDS = (
    "seed", "policy", "level", "fold", "specimen", "roi", "position", "final_state", "stage", "estimate",
    "mode", "predicted_error_pp", "accepted", "views_acquired", "cost_bse_low", "cost_charged", "cost_se_free",
    "cost_charged_low_units", "cost_se_free_low_units", "cost_charged_view_alone", "cost_se_free_view_alone",
    "reference_fraction", "error_pp", "signed_error_pp", "within_tolerance",
)


def ours_name(level: str) -> str:
    return f"ours@{level}"


def random_name(level: str) -> str:
    return f"equal_cost_random@{level}"


def is_high(view: str) -> bool:
    return view.endswith("_high")


def arm_states(arm) -> list[tuple]:
    return [tuple(arm[:k]) for k in range(1, len(arm) + 1)]


def high_cap(level: str, n_regions: int) -> int:
    """Regions of a fold that may get a high-dwell view: 0 at B0 and B1, else the level's
    share of the fold's regions rounded down (1, 2, 4 of 4)."""
    return math.floor(HIGH_SHARE[level] * n_regions + 1e-9)


# ------------------------------------------------------------------- access


class RegionSource:
    """Cached outer maps and meta.json entries of one held-out region (one fold and seed).
    Its load() is the image loader of that region's Replays; a map is read and checked once
    (ours.evaluate.load_checked_map) and then kept for the seed."""

    def __init__(self, d, region: dict, entries: dict):
        self.roi = region["roi"]
        self._d, self._region = Path(d), region
        self._entries = {f"{self.roi}__{v}": entries[f"{self.roi}__{v}"] for v in VIEWS
                         if f"{self.roi}__{v}" in entries}
        self._maps = {}

    def load(self, roi: str, view: str) -> np.ndarray:
        if roi != self.roi:
            raise LeakageError(f"the source of {self.roi} was asked for {roi}")
        if view not in self._maps:
            self._maps[view] = load_checked_map(self._d, self._region, view, self._entries, THRESHOLD)[0]
        return self._maps[view]

    def entry(self, view: str) -> dict:
        return self._entries[f"{self.roi}__{view}"]


class Acquisition:
    """What a policy sees of one region: a view only through the starter's Replay
    (request), and its cached map and meta.json entry only once the Replay has acquired
    it; anything else raises LeakageError. Never a Dataset, a label or another region."""

    def __init__(self, region: dict, source: RegionSource):
        self.roi = region["roi"]
        self.__region = region  # cost metadata only (dwell, crop); an index entry holds no label
        self.__source = source
        self.__maps = {}
        self.replay = Replay(region, source.load)

    def request(self, view: str) -> None:
        self.__maps[view] = self.replay.request(view).image

    def _check(self, view: str) -> None:
        if view not in self.replay.requested:
            raise LeakageError(f"{self.roi}: {view} has not been requested through the Replay")

    def map(self, view: str) -> np.ndarray:
        self._check(view)
        return self.__maps[view]

    def entry(self, view: str) -> dict:
        self._check(view)
        return self.__source.entry(view)

    @property
    def views(self) -> tuple:
        return tuple(self.replay.requested)

    def costs(self) -> tuple[float, float]:
        """(charged = Replay.cost, SE free = E2's convention on the acquired views)."""
        return float(self.replay.cost), set_cost(self.__region, self.views, se_free=True)


class Labels:
    """The only way E4 reads labels; returns reference fractions. Before open_held_out:
    training labels of a fold only (training_mean), never a region of that fold's held-out
    specimen. Held-out labels only after open_held_out, which needs decision_log.csv
    written. Anything else raises LeakageError."""

    def __init__(self, dataset, folds):
        self._dataset = dataset
        self._region = {r["roi"]: r for r in dataset.regions}
        self._held_out = {fold: held for fold, held, _, _ in folds}
        self._held_rois = {r["roi"] for _, _, _, test in folds for r in test}
        self.phase = "decide"
        self.log: list[tuple] = []  # (phase, kind, fold, roi)

    def _fraction(self, roi: str) -> float:
        truth = self._dataset.label(roi)
        shape = tuple(self._region[roi]["crop_yxhw"][-2:])
        if truth.shape != shape:
            raise SystemExit(f"label of {roi}: shape {truth.shape} != crop {shape}")
        return float(truth.mean())

    def training(self, fold: str, roi: str) -> float:
        region = self._region.get(roi)
        if region is None or fold not in self._held_out or region["specimen"] == self._held_out[fold]:
            raise LeakageError(f"refused: the label of {roi} is not a training label of {fold}")
        self.log.append((self.phase, "training", fold, roi))
        return self._fraction(roi)

    def open_held_out(self, decision_log) -> None:
        if self.phase != "decide" or not Path(decision_log).is_file():
            raise LeakageError(f"held-out labels open once, and only after {decision_log} is written")
        self.phase = "score"

    def held_out(self, roi: str) -> float:
        if self.phase != "score" or roi not in self._held_rois:
            raise LeakageError(f"refused in the {self.phase} phase: held-out label of {roi}")
        self.log.append((self.phase, "held_out", None, roi))
        return self._fraction(roi)


# --------------------------------------------------------------------- rule


def assess(acq: Acquisition, models: dict, state, memo: dict):
    """ours.reliability.assess on the region's acquired maps and entries (only views the
    Replay acquired are reachable). memo (per seed): (roi, state) -> Assessment; the same
    inputs always give the same assessment, so it is computed once."""
    state = tuple(state)
    maps = {v: acq.map(v) for v in state}
    entries = {v: acq.entry(v) for v in state}
    key = (acq.roi, rel.state_name(state))
    if key not in memo:
        memo[key] = rel.assess(models, maps, entries, state, THRESHOLD, TOLERANCE_PP)
    return memo[key]


class FoldBudget:
    """A budget level applied to one fold: which next view a region may acquire, and the
    fold's high-dwell cap as it is used up in processing order."""

    def __init__(self, level: str, n_regions: int):
        if level not in LEVELS:
            raise ValueError(f"unknown budget level {level!r} (levels: {LEVELS})")
        self.level, self.n = level, n_regions
        self.cap = high_cap(level, n_regions)
        self.used = 0

    def refusal(self, view: str) -> str | None:
        """None if the view may be acquired, else the reason in plain words."""
        if self.level == "B0":
            return "budget level B0 allows no extra view"
        if not is_high(view):
            return None
        if self.level == "B1":
            return "budget level B1 allows no high-dwell view"
        if self.used >= self.cap:
            return f"the high-dwell cap of this fold ({self.cap} of {self.n} regions at {self.level}) is used up"
        return None

    def charge(self, view: str) -> None:
        if is_high(view):
            self.used += 1


def run_rule(acq: Acquisition, models: dict, arm, budget: FoldBudget, memo: dict) -> list[dict]:
    """Section 6 for one region: one step per assessed state, with its decision."""
    arm = tuple(arm)
    acq.request(arm[0])
    steps = []
    for k in range(1, len(arm) + 1):
        state = arm[:k]
        a = assess(acq, models, state, memo)
        charged, se_free = acq.costs()
        said = f"predicted error {a.predicted_error_pp:.2f} pp"
        nxt = arm[k] if k < len(arm) else None
        if a.accept:
            decision, reason = "accept", f"{said} is at most {TOLERANCE_PP:g} pp; accepted"
        else:
            why = "the arm has no further view" if nxt is None else budget.refusal(nxt)
            if why is None:
                decision, reason = f"request {nxt}", f"{said} is above {TOLERANCE_PP:g} pp; requested {nxt}"
            else:
                decision, reason = "abstain", f"{said} is above {TOLERANCE_PP:g} pp and {why}; abstained"
        steps.append({"step": k, "state": state, "assessment": a, "decision": decision, "reason": reason,
                      "cost_charged": charged, "cost_se_free": se_free})
        if not decision.startswith("request "):
            return steps
        budget.charge(nxt)
        acq.request(nxt)
    raise AssertionError("unreachable: the last state always accepts or abstains")


def run_fold(regions, sources: dict, models: dict, arm, level: str, memo: dict) -> list[dict]:
    """The rule on one fold's regions in the given processing order, one budget per fold."""
    budget = FoldBudget(level, len(regions))
    out = []
    for position, region in enumerate(regions, 1):
        acq = Acquisition(region, sources[region["roi"]])
        steps = run_rule(acq, models, arm, budget, memo)
        last = steps[-1]["assessment"]
        charged, se_free = acq.costs()
        out.append({"roi": region["roi"], "position": position, "high_cap": budget.cap, "steps": steps,
                    "stage": len(steps), "final_state": steps[-1]["state"], "views": acq.views,
                    "accepted": steps[-1]["decision"] == "accept", "estimate": last.fraction, "mode": last.mode,
                    "predicted_error_pp": last.predicted_error_pp, "cost_charged": charged, "cost_se_free": se_free})
    return out


def order_outcomes(regions, sources: dict, models: dict, arm, level: str, memo: dict) -> dict:
    """The rule over every processing order of one fold; distinct per-region outcomes
    (stage, accepted) in the Dataset's region order, with how many orders give each."""
    counts = {}
    for order in itertools.permutations(regions):
        got = {o["roi"]: (o["stage"], o["accepted"]) for o in run_fold(list(order), sources, models, arm, level, memo)}
        signature = tuple(got[r["roi"]] for r in regions)
        counts[signature] = counts.get(signature, 0) + 1
    return {"n_orders": math.factorial(len(regions)), "outcomes": list(counts.items())}


# ----------------------------------------------------------------- controls


def make_record(seed, policy, level, fold, region, position, final_state, stage, estimate, mode,
                predicted, accepted, views, charged, se_free, alone=None) -> dict:
    """One row of policy_results.csv; the truth columns are filled in step 2."""
    low = view_cost(region, fuse.REFERENCE)
    return {
        "seed": seed, "policy": policy, "level": level, "fold": fold, "specimen": region["specimen"],
        "roi": region["roi"], "position": position, "final_state": final_state, "stage": stage,
        "estimate": estimate, "mode": mode, "predicted_error_pp": predicted, "accepted": accepted,
        "views_acquired": ";".join(views), "cost_bse_low": low, "cost_charged": charged, "cost_se_free": se_free,
        "cost_charged_low_units": charged / low, "cost_se_free_low_units": se_free / low,
        "cost_charged_view_alone": None if alone is None else alone[0],
        "cost_se_free_view_alone": None if alone is None else alone[1],
        "reference_fraction": None, "error_pp": None, "signed_error_pp": None, "within_tolerance": None,
    }


def run_control(name: str, seed: int, fold: str, region: dict, position: int, source: RegionSource, arm,
                fusion_memo: dict, training_mean: float) -> dict:
    """One fixed control on one region (accepts everything), through a Replay."""
    acq = Acquisition(region, source)
    alone = None
    if name == "training_mean":
        acq.request(fuse.REFERENCE)  # the starter charges the low view
        final, fraction, mode = "none (training mean)", training_mean, "training_mean"
    elif name == "always_se_low":
        acq.request(fuse.REFERENCE)  # a Replay acquires bse_low first
        acq.request("se_low")
        final, mode = "se_low", "single"
        fraction = float(np.mean(np.asarray(acq.map("se_low"), dtype=np.float32) > THRESHOLD))
        alone = (view_cost(region, "se_low"), set_cost(region, ("se_low",), se_free=True))
    else:
        state = tuple(arm) if name == "always_all" else CONTROL_STATES[name]
        for v in state:
            acq.request(v)
        key = (region["roi"], rel.state_name(state))
        if key not in fusion_memo:
            f = fuse.fuse_views({v: acq.map(v) for v in state}, fuse.REFERENCE, THRESHOLD)
            fusion_memo[key] = (f.fraction, f.mode)
        fraction, mode = fusion_memo[key]
        final = rel.state_name(state)
    charged, se_free = acq.costs()
    return make_record(seed, name, None, fold, region, position, final, None, fraction, mode, None, True,
                       acq.views, charged, se_free, alone)


# ------------------------------------------------------------ step 1: decide


def decide(run, metas: dict, models: dict, arm, labels: Labels) -> dict:
    """Step 1, every seed: each region at every state of the arm (risk-coverage and forced
    answers), ours at every level in the Dataset's order and in every processing order,
    and the fixed controls. Reads no held-out label."""
    training_mean = {fold: float(np.mean([labels.training(fold, r["roi"]) for r in train]))
                     for fold, _, train, _ in run.folds}
    seeds = {}
    for seed in run.evaluated:
        memo, fusion_memo, sources = {}, {}, {}
        for fold, _, _, test in run.folds:
            d, meta = metas[seed][fold]
            for r in test:
                sources[r["roi"]] = RegionSource(d, r, meta.get("entries", {}))
        assessments = {}
        for fold, _, _, test in run.folds:
            for r in test:
                acq = Acquisition(r, sources[r["roi"]])
                states = []
                for state in arm_states(arm):
                    acq.request(state[-1])
                    states.append(assess(acq, models[fold], state, memo))
                assessments[r["roi"]] = states
        ours, orders = {}, {}
        for level in LEVELS:
            ours[level] = {fold: run_fold(test, sources, models[fold], arm, level, memo)
                           for fold, _, _, test in run.folds}
            orders[level] = {fold: order_outcomes(test, sources, models[fold], arm, level, memo)
                             for fold, _, _, test in run.folds}
        controls = []
        for fold, _, _, test in run.folds:
            for position, r in enumerate(test, 1):
                for name in CONTROLS:
                    controls.append(run_control(name, seed, fold, r, position, sources[r["roi"]], arm,
                                                fusion_memo, training_mean[fold]))
        seeds[seed] = {"assessments": assessments, "ours": ours, "orders": orders, "controls": controls}
    return {"training_mean": training_mean, "seeds": seeds}


def decision_log(run, decided: dict, models: dict) -> list[dict]:
    rows = []
    for seed in run.evaluated:
        for level in LEVELS:
            for fold, held, _, test in run.folds:
                for region, o in zip(test, decided["seeds"][seed]["ours"][level][fold]):
                    for s in o["steps"]:
                        a = s["assessment"]
                        model = models[fold][rel.state_name(s["state"])]
                        inputs = ("none (constant model)" if model.constant
                                  else "; ".join(f"{f}={a.features[f]:.6g}" for f in model.features))
                        rows.append({
                            "seed": seed, "level": level, "fold": fold, "specimen": region["specimen"],
                            "roi": region["roi"], "position": o["position"], "high_cap": o["high_cap"],
                            "step": s["step"], "state": rel.state_name(s["state"]), "estimate": a.fraction,
                            "mode": a.mode, "model": model.name, "model_inputs": inputs,
                            **{f: a.features.get(f) for f in rel.FEATURES},
                            "predicted_error_pp": a.predicted_error_pp, "decision": s["decision"],
                            "reason": s["reason"], "cost_charged_so_far": s["cost_charged"],
                            "cost_se_free_so_far": s["cost_se_free"],
                        })
    return rows


def policy_records(run, decided: dict) -> list[dict]:
    records = []
    for seed in run.evaluated:
        d = decided["seeds"][seed]
        for level in LEVELS:
            for fold, _, _, test in run.folds:
                for region, o in zip(test, d["ours"][level][fold]):
                    records.append(make_record(
                        seed, ours_name(level), level, fold, region, o["position"], rel.state_name(o["final_state"]),
                        o["stage"], o["estimate"], o["mode"], o["predicted_error_pp"], o["accepted"], o["views"],
                        o["cost_charged"], o["cost_se_free"]))
        records += d["controls"]
    return records


# ------------------------------------------------------------- step 2: score


def score_records(records: list[dict], reference: dict) -> None:
    for r in records:
        ref = reference[r["roi"]]
        r["reference_fraction"] = ref
        r["error_pp"] = abs(r["estimate"] - ref) * 100
        r["signed_error_pp"] = (r["estimate"] - ref) * 100
        r["within_tolerance"] = r["error_pp"] <= TOLERANCE_PP


def starter_rows(records: list[dict], accepted=None) -> list[dict]:
    """The starter's row format for summarize(), one policy; accepted=True forces answers."""
    return [{"policy": "p", "specimen": r["specimen"], "error_pp": r["error_pp"], "iou": None,
             "accepted": bool(r["accepted"]) if accepted is None else accepted, "cost_proxy": r["cost_charged"]}
            for r in records]


def gated_numbers(records: list[dict]) -> dict:
    g = summarize(starter_rows(records), TOLERANCE_PP)["p"]
    return {"coverage": g["coverage"], "mae_accepted_pp": g["mae_pp"],
            "wrong_stop_fraction_of_all": g["wrong_stop_fraction_of_all"],
            "wrong_stop_fraction_of_accepted": g["wrong_stop_fraction_of_accepted"]}


def policy_metrics(records: list[dict]) -> dict:
    """Metrics of one policy over its scored records, aggregated by the starter's
    summarize() (regions within a specimen, then specimens); costs with the same weights."""
    gated = summarize(starter_rows(records), TOLERANCE_PP)["p"]
    forced = summarize(starter_rows(records, accepted=True), TOLERANCE_PP)["p"]
    m = {
        "n_regions": len(records),
        "n_accepted": int(sum(bool(r["accepted"]) for r in records)),
        "coverage": gated["coverage"],
        "mae_all_pp": forced["mae_pp"],
        "mae_accepted_pp": gated["mae_pp"],
        "wrong_stop_fraction_of_all": gated["wrong_stop_fraction_of_all"],
        "wrong_stop_fraction_of_accepted": gated["wrong_stop_fraction_of_accepted"],
        "cost_charged": gated["cost_proxy"],
        "cost_se_free": macro_mean(records, "cost_se_free"),
        "cost_charged_low_units": macro_mean(records, "cost_charged_low_units"),
        "cost_se_free_low_units": macro_mean(records, "cost_se_free_low_units"),
        "per_specimen": [{"specimen": g["specimen"], "n_rois": g["n_rois"], "coverage": g["coverage"],
                          "mae_accepted_pp": g["mae_pp"], "mae_all_pp": f["mae_pp"],
                          "wrong_stop_fraction_of_all": g["wrong_stop_fraction_of_all"],
                          "wrong_stop_fraction_of_accepted": g["wrong_stop_fraction_of_accepted"]}
                         for g, f in zip(gated["per_specimen"], forced["per_specimen"])],
    }
    if records[0].get("cost_charged_view_alone") is not None:
        alone = [{"specimen": r["specimen"], "c": r["cost_charged_view_alone"], "s": r["cost_se_free_view_alone"],
                  "cl": r["cost_charged_view_alone"] / r["cost_bse_low"],
                  "sl": r["cost_se_free_view_alone"] / r["cost_bse_low"]} for r in records]
        m["view_alone"] = {"cost_charged": macro_mean(alone, "c"), "cost_se_free": macro_mean(alone, "s"),
                           "cost_charged_low_units": macro_mean(alone, "cl"),
                           "cost_se_free_low_units": macro_mean(alone, "sl")}
    return m


def count_table(outcomes: list[dict], reference: dict, arm) -> dict:
    """Counts over the regions of one seed and level (outcomes of every fold)."""
    stages = {str(k): 0 for k in range(1, len(arm) + 1)}
    abstained = wrong = unneeded = abstained_within = high = 0
    for o in outcomes:
        ref = reference[o["roi"]]
        errors = [abs(s["assessment"].fraction - ref) * 100 for s in o["steps"]]
        if o["accepted"]:
            stages[str(o["stage"])] += 1
            wrong += errors[-1] > TOLERANCE_PP
        else:
            abstained += 1
            abstained_within += errors[-1] <= TOLERANCE_PP
        unneeded += sum(s["decision"].startswith("request ") and e <= TOLERANCE_PP for s, e in zip(o["steps"], errors))
        high += sum(is_high(v) for v in o["views"])
    return {"n_regions": len(outcomes), "accepted_at_stage": stages, "abstained": abstained,
            "wrong_accepts": int(wrong), "unneeded_requests": int(unneeded),
            "abstained_within_tolerance": int(abstained_within), "high_dwell_views": int(high)}


def fold_tables(run, decided_seed: dict, reference: dict, arm, ours: dict) -> list[dict]:
    """Per fold (fixed order): each region's forced-answer error and cost at every prefix of
    the arm, and ours's prefix per region and actual total fold cost (one level)."""
    tables = []
    for fold, _, _, test in run.folds:
        t = {"fold": fold, "rois": [r["roi"] for r in test], "errors": [], "wrong": [],
             "costs": {c: [] for c in CONVENTIONS}, "costs_low": {c: [] for c in CONVENTIONS}}
        for r in test:
            errors = [abs(a.fraction - reference[r["roi"]]) * 100 for a in decided_seed["assessments"][r["roi"]]]
            t["errors"].append(errors)
            t["wrong"].append([float(e > TOLERANCE_PP) for e in errors])
            low = view_cost(r, fuse.REFERENCE)
            for c in CONVENTIONS:
                costs = [set_cost(r, state, se_free=c == "se_free") for state in arm_states(arm)]
                t["costs"][c].append(costs)
                t["costs_low"][c].append([x / low for x in costs])
        outcomes = ours[fold]
        t["ours"] = tuple(o["stage"] for o in outcomes)
        t["budget"] = {c: float(sum(o[f"cost_{c}"] for o in outcomes)) for c in CONVENTIONS}
        tables.append(t)
    return tables


def assignments(n_regions: int, n_prefixes: int) -> list[tuple]:
    """Every way to give each region one prefix length 1..n_prefixes."""
    return list(itertools.product(range(1, n_prefixes + 1), repeat=n_regions))


def assignment_value(table, a) -> float:
    return float(sum(table[i][k - 1] for i, k in enumerate(a)))


def fold_mean(table, a) -> float:
    return float(np.mean([table[i][k - 1] for i, k in enumerate(a)]))


def equal_cost_set(costs, budget: float) -> list[tuple]:
    """Assignments whose total fold cost equals the budget (np.isclose as the starter)."""
    return [a for a in assignments(len(costs), len(costs[0]))
            if np.isclose(assignment_value(costs, a), budget, **ISCLOSE)]


def _stats(values) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "min": None, "max": None}
    return {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values))}


def equal_cost_random(tables: list[dict], conv: str, draw_seeds=DRAW_SEEDS) -> dict:
    """Equal-cost random arm under one cost convention, matched per fold to ours's actual
    total fold cost: exact statistics over each fold's equal-cost set and seeded draws."""
    per_fold = []
    for t in tables:
        cands = equal_cost_set(t["costs"][conv], t["budget"][conv])
        if not cands:
            raise AssertionError(f"{t['fold']}: empty equal-cost set (ours's own assignment should be in it)")
        mae = [fold_mean(t["errors"], a) for a in cands]
        ours_mae = fold_mean(t["errors"], t["ours"])
        per_fold.append({
            "fold": t["fold"], "budget": t["budget"][conv], "set_size": len(cands),
            "assignments": [list(a) for a in cands], "ours_assignment": list(t["ours"]), "ours_mae_all_pp": ours_mae,
            "mae_all_pp": _stats(mae),
            "wrong_stop_fraction_of_all": float(np.mean([fold_mean(t["wrong"], a) for a in cands])),
            "fraction_with_mae_le_ours": float(np.mean([m <= ours_mae for m in mae])),
            **{f"cost_{c}": float(np.mean([fold_mean(t["costs"][c], a) for a in cands])) for c in CONVENTIONS},
            **{f"cost_{c}_low_units": float(np.mean([fold_mean(t["costs_low"][c], a) for a in cands]))
               for c in CONVENTIONS},
        })
    draws = []
    for s in draw_seeds:
        rng = np.random.default_rng(s)
        maes = []
        for t, pf in zip(tables, per_fold):  # folds in fixed order, one uniform pick each
            a = pf["assignments"][int(rng.integers(len(pf["assignments"])))]
            maes.append(fold_mean(t["errors"], a))
        draws.append(float(np.mean(maes)))
    mean_of = lambda key: float(np.mean([pf[key] for pf in per_fold]))  # noqa: E731
    exact = {"mae_all_pp": {k: float(np.mean([pf["mae_all_pp"][k] for pf in per_fold])) for k in ("mean", "min", "max")},
             "wrong_stop_fraction_of_all": mean_of("wrong_stop_fraction_of_all"),
             **{f"cost_{c}": mean_of(f"cost_{c}") for c in CONVENTIONS},
             **{f"cost_{c}_low_units": mean_of(f"cost_{c}_low_units") for c in CONVENTIONS}}
    return {"convention": conv, "per_fold": per_fold, "exact": exact,
            "set_sizes": [pf["set_size"] for pf in per_fold],
            "fraction_with_mae_le_ours": [pf["fraction_with_mae_le_ours"] for pf in per_fold],
            "draws": {"seeds": list(draw_seeds), "macro_mae_all_pp": draws, **_stats(draws)}}


def random_abstention(records: list[dict]) -> dict:
    """Ours's final states and estimates kept; every way to abstain the same number of
    regions per fold as ours did, enumerated exactly."""
    folds = list(dict.fromkeys(r["fold"] for r in records))
    groups = [[r for r in records if r["fold"] == f] for f in folds]
    abstain = [sum(not r["accepted"] for r in g) for g in groups]
    ours = gated_numbers(records)
    results = []
    for combo in itertools.product(*(itertools.combinations(range(len(g)), a) for g, a in zip(groups, abstain))):
        rows = [{**r, "accepted": i not in out} for g, out in zip(groups, combo) for i, r in enumerate(g)]
        results.append(gated_numbers(rows))
    keys = ("mae_accepted_pp", "wrong_stop_fraction_of_all", "wrong_stop_fraction_of_accepted")
    mine = ours["mae_accepted_pp"]
    return {
        "abstained_per_fold": dict(zip(folds, abstain)), "n_combinations": len(results),
        "degenerate": all(a in (0, len(g)) for g, a in zip(groups, abstain)),
        "ours": ours, **{k: _stats([x[k] for x in results]) for k in keys},
        "fraction_with_mae_le_ours": None if mine is None else float(np.mean(
            [x["mae_accepted_pp"] is not None and x["mae_accepted_pp"] <= mine for x in results])),
    }


def outcome_records(t: dict, regions, signature) -> list[dict]:
    """Scored records of ours's per-region outcomes (stage, accepted) on one fold."""
    out = []
    for i, (region, (k, accepted)) in enumerate(zip(regions, signature)):
        out.append({"fold": t["fold"], "specimen": region["specimen"], "roi": region["roi"], "accepted": accepted,
                    "error_pp": t["errors"][i][k - 1],
                    **{f"cost_{c}": t["costs"][c][i][k - 1] for c in CONVENTIONS},
                    **{f"cost_{c}_low_units": t["costs_low"][c][i][k - 1] for c in CONVENTIONS}})
    return out


def _weighted(values, weights) -> dict:
    pairs = [(v, w) for v, w in zip(values, weights) if v is not None]
    if not pairs:
        return {"mean": None, "min": None, "max": None}
    total = sum(w for _, w in pairs)
    return {"mean": float(sum(v * w for v, w in pairs) / total), "min": float(min(v for v, _ in pairs)),
            "max": float(max(v for v, _ in pairs))}


def order_sensitivity(run, tables: list[dict], orders: dict) -> dict:
    """Headline metrics over every combination of the folds' processing orders (each order
    equally likely): exact mean, min and max."""
    options, per_fold = [], []
    for t, (fold, _, _, test) in zip(tables, run.folds):
        block = orders[fold]
        options.append([(outcome_records(t, test, sig), n) for sig, n in block["outcomes"]])
        per_fold.append({"fold": fold, "n_orders": block["n_orders"], "n_distinct_outcomes": len(block["outcomes"]),
                         "outcomes": [{"stages": [k for k, _ in sig], "accepted": [a for _, a in sig], "n_orders": n}
                                      for sig, n in block["outcomes"]]})
    values, weights = {k: [] for k in HEADLINE}, []
    for combo in itertools.product(*options):
        m = policy_metrics([r for recs, _ in combo for r in recs])
        for k in HEADLINE:
            values[k].append(m[k])
        weights.append(math.prod(n for _, n in combo))
    return {"n_combinations": math.prod(pf["n_orders"] for pf in per_fold), "per_fold": per_fold,
            "metrics": {k: _weighted(values[k], weights) for k in HEADLINE}}


def risk_coverage(predicted, actual, tolerance_pp: float = TOLERANCE_PP) -> dict:
    """Regions sorted by predicted error (stable); for k = 1..n the plain mean error of the
    k lowest-risk regions, with the random line (overall mean), the oracle (sorted by
    actual error) and worst orderings. Area = mean of a curve over k = 1..n (its step area
    over coverage). Operating point: the regions with predicted error <= tolerance."""
    predicted = np.asarray(predicted, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    n = len(actual)
    k = np.arange(1, n + 1)
    order = np.argsort(predicted, kind="stable")
    curve = np.cumsum(actual[order]) / k
    oracle = np.cumsum(np.sort(actual)) / k
    worst = np.cumsum(np.sort(actual)[::-1]) / k
    accepted = int(np.sum(predicted <= tolerance_pp))
    return {
        "n": n, "coverage": (k / n).tolist(), "order": order.tolist(),
        "risk_pp": curve.tolist(), "oracle_pp": oracle.tolist(), "worst_pp": worst.tolist(),
        "random_pp": float(actual.mean()),
        "area": {"risk": float(curve.mean()), "random": float(actual.mean()), "oracle": float(oracle.mean()),
                 "worst": float(worst.mean())},
        "operating_point": {"accepted": accepted, "coverage": accepted / n,
                            "risk_pp": float(curve[accepted - 1]) if accepted else None},
    }


def risk_coverage_blocks(run, decided_seed: dict, reference: dict, arm, b100: list[dict]) -> dict:
    rois = [r["roi"] for _, _, _, test in run.folds for r in test]
    blocks = {}
    for k, state in enumerate(arm_states(arm)):
        a = [decided_seed["assessments"][roi][k] for roi in rois]
        blocks[rel.state_name(state)] = {**risk_coverage([x.predicted_error_pp for x in a],
                                                         [abs(x.fraction - reference[roi]) * 100 for x, roi in zip(a, rois)]),
                                         "rois": rois}
    by_roi = {r["roi"]: r for r in b100}
    blocks[ours_name("B100")] = {**risk_coverage([by_roi[roi]["predicted_error_pp"] for roi in rois],
                                                 [by_roi[roi]["error_pp"] for roi in rois]), "rois": rois}
    return blocks


def spread(by_seed: dict) -> dict:
    values = [v for v in by_seed.values() if v is not None]
    return {"by_seed": by_seed, "min": min(values) if values else None, "max": max(values) if values else None}


# ------------------------------------------------------------------- inputs


def parse_arm(arm) -> tuple:
    try:
        return rel.check_state(tuple(arm))
    except ValueError as err:
        raise SystemExit(f"--arm: {err}")


def load_risk_models(path, folds, arm) -> tuple[dict, str, dict]:
    """The frozen E3 models of every fold and state of the arm; refuses if any is missing."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"refusing to run: risk models {path} not found (written by python -m ours.evaluate e3)")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise SystemExit(f"refusing to run: {path} is not valid JSON ({err})")
    names = [rel.state_name(s) for s in arm_states(arm)]
    missing = []
    for fold in folds:
        states = ((doc.get("folds") or {}).get(fold) or {}).get("states")
        if not isinstance(states, dict):
            missing.append(f"fold {fold}")
            continue
        missing += [f"state {n} of fold {fold}" for n in names if n not in states]
    if missing:
        raise SystemExit(f"refusing to run: {path} lacks " + "; ".join(missing))
    try:
        models = {fold: {n: rel.chosen_models(doc, fold)[n] for n in names} for fold in folds}
    except (KeyError, TypeError, ValueError) as err:
        raise SystemExit(f"refusing to run: {path} has a malformed chosen model ({err!r})")
    return doc, sha256_file(path), models


def check_caches(run, cache_root, arm) -> dict:
    """seed -> fold -> (cache folder, meta.json): every outer meta.json checked as E1-E3
    check it, with the arm's member_fraction_p50 entries, before anything is computed."""
    metas = {}
    for seed in run.evaluated:
        metas[seed] = {}
        for fold, _, test, d, meta in fold_caches(run.folds, cache_root, seed, run.index_sha):
            check_e3_entries(meta, d, [r["roi"] for r in test], arm)
            metas[seed][fold] = (d, meta)
    return metas


def load_block_a(dirs, specimens, synthetic) -> list[dict]:
    """Block A: the starter's published controls, loaded and checked as E1 loads them."""
    rows = []
    for b in load_baselines(dirs, specimens, synthetic):
        policies = json.loads((Path(b["dir"]) / "summary.json").read_text(encoding="utf-8"))["policies"]
        for name, c in b["controls"].items():
            p = policies[name]
            rows.append({"name": f"starter {b['method']}: {name}", "dir": b["dir"], "method": b["method"],
                         "control": name, "coverage": p["coverage"], "mae_all_pp": c["macro_mae_pp"],
                         "mae_accepted_pp": p["mae_pp"], "wrong_stop_fraction_of_all": p["wrong_stop_fraction_of_all"],
                         "wrong_stop_fraction_of_accepted": p["wrong_stop_fraction_of_accepted"],
                         "cost_charged": c["cost_proxy"], "cost_se_free": c["cost_proxy"],
                         "expected_mae_pp_2dp": c["expected_mae_pp_2dp"],
                         "reproduces_expected": c["reproduces_expected"]})
    return rows


# ---------------------------------------------------------------- reports


def describe_model(model: rel.RiskModel) -> str:
    if model.constant:
        return f"predicted error = {model.coefficients[0]:.4g} pp (M0, the mean calibration error)"
    terms = "".join(f" {'+' if c >= 0 else '-'} {abs(c):.4g} x ({f} - {m:.4g}) / {s:.4g}"
                    for f, m, s, c in zip(model.features, model.center, model.scale, model.coefficients[1:]))
    return f"predicted error = max(0, {model.coefficients[0]:.4g}{terms}) pp"


def rule_block(run, models: dict, arm) -> dict:
    out = {}
    for fold, held, _, _ in run.folds:
        lines, docs = [], {}
        for k, state in enumerate(arm_states(arm), 1):
            name = rel.state_name(state)
            model = models[fold][name]
            then = (f"otherwise request {arm[k]} if the budget level allows it, else abstain" if k < len(arm)
                    else "otherwise abstain")
            lines.append(f"stage {k}, {name}: {describe_model(model)}; accept if at most {TOLERANCE_PP:g} pp, {then}")
            docs[name] = model.to_dict()
        out[fold] = {"held_out_specimen": held, "lines": lines, "models": docs}
    return out


def fmt(x, digits=2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def cost_cell(units, raw) -> str:
    return f"{fmt(units)} ({raw:,.0f})"


def mmm(s: dict, digits=2) -> str:
    return "n/a" if s["mean"] is None else f"{s['mean']:.{digits}f} ({s['min']:.{digits}f}-{s['max']:.{digits}f})"


def block_b_names() -> list[str]:
    return [*CONTROLS, *(ours_name(level) for level in LEVELS)]


def footnotes(s: dict) -> list[str]:
    rm = s["risk_models"]
    return [
        "Budget levels are caps per fold (the held-out regions of one specimen): B0 no extra view; B1 low-dwell "
        "extra views for every region, no high-dwell view; B25, B50, B100 low-dwell extras for every region and a "
        "high-dwell view (name ending in _high) for at most 25, 50, 100 % of the fold's regions, rounded down (1, 2, "
        "4 of 4). Regions are processed in the starter Dataset's region order; a region that reaches the high-dwell "
        "stage gets the view while the fold's cap is not used up, otherwise it abstains.",
        "Access: each region is a starter Replay built from its index entry, as the starter benchmark builds it. A "
        "policy obtains a view only through Replay.request; the view's cached probability map and meta.json entry "
        "are handed to it only after that (cache through Replay). Charged cost is Replay.cost. No policy receives a "
        "Dataset, a label or another region's data; training_mean reads its fold's training labels only. Every "
        "decision was made and decision_log.csv written before any held-out label was opened.",
        "Block A: the starter's published controls (its threshold predictor, from its own summary.json files). Its "
        "policies acquire only bse_low and bse_high, so both cost conventions coincide; low-view units are not "
        "available from its summary. Block B: every policy on our segmenter (outer models). Claims about the stop "
        "rule come only from block B.",
        f"Risk models: the frozen per-fold, per-state models of E3 ({rm['path']}, sha256 {rm['sha256']}), fitted on "
        f"inner seed {rm['inner_seed']}; outer seeds other than {s['primary_seed']} reuse them ({s['seed_note']}).",
        MISMATCH_SENTENCE,
        f"Costs, two conventions: charged = every view pays its own Replay charge; SE free = an SE view costs "
        f"nothing when the BSE view of the same dwell was acquired (as if recorded in the same scan). Low-view units "
        f"= cost / the region's bse_low cost; costs are means over the regions of a specimen, then over specimens; "
        f"raw cost in parentheses, in {COST_UNITS}.",
        "Metrics: the starter's summarize() (regions within a specimen, then specimens). MAE all regions uses the "
        "estimate at the final acquired state of every region, abstained regions included (forced answer); MAE "
        f"accepted uses accepted regions only. Wrong stop: accepted with error > {TOLERANCE_PP:g} pp, as a share of "
        "all regions and of accepted regions. Estimates: the preregistered fusion (section 5) of the state's views, "
        f"p > {THRESHOLD}. always_se_low: the se_low map alone; the Replay acquires bse_low first, so its cost "
        "includes bse_low, and the view alone is given beside it. training_mean: the mean reference fraction of the "
        "fold's training regions, at the cost of bse_low.",
        "Equal-cost random: each region of a fold gets one prefix of the arm, answer forced there; the equal-cost set "
        "holds the assignments whose total fold cost equals that of ours@ at the level under the named convention "
        "(np.isclose, rtol 1e-12, atol 1e-6, as the starter's budget_matched_random). Exact: mean (min-max) over "
        "each fold's equal-cost set, then the mean over folds. Draws: seeds 0-19, numpy default_rng, folds in fixed "
        "order, one uniform pick per fold.",
        "Random abstention: ours@'s final states and estimates are kept and every way to abstain the same number "
        "of regions per fold as ours did is enumerated. Unneeded request: an upgrade requested although the "
        f"previous state's error was already at most {TOLERANCE_PP:g} pp (counted per request).",
    ]


def format_table3(s: dict) -> str:
    seed = str(s["primary_seed"])
    per = s["per_seed"][seed]
    n = s["n_regions"]
    arm = s["arm"]
    head = ["Policy", "Coverage", "MAE all regions, forced answer (pp)", "MAE accepted (pp)", "Wrong stops of all",
            "Wrong stops of accepted", "Cost charged, low-view units (raw)", "Cost SE free, low-view units (raw)"]
    lines = ["# Table 3 (E4): accept / request / abstain, leave one specimen out", ""]
    if s["synthetic_demo"]:
        lines += ["**SYNTHETIC DATA: software check, not evidence.**", ""]
    lines += [f"Outer seed {seed}; arm {' -> '.join(arm)}; {n} held-out regions; tolerance {TOLERANCE_PP:g} pp.", "",
              "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def row(cells):
        lines.append("| " + " | ".join(cells) + " |")

    for b in s["block_a"]:
        row([f"A. {b['name']}", f"{b['coverage']:.2f}", fmt(b["mae_all_pp"]), fmt(b["mae_accepted_pp"]),
             fmt(b["wrong_stop_fraction_of_all"]), fmt(b["wrong_stop_fraction_of_accepted"]),
             f"n/a ({b['cost_charged']:,.0f})", f"n/a ({b['cost_se_free']:,.0f})"])
    for name in block_b_names():
        v = per[name]
        charged = cost_cell(v["cost_charged_low_units"], v["cost_charged"])
        se_free = cost_cell(v["cost_se_free_low_units"], v["cost_se_free"])
        if "view_alone" in v:
            a = v["view_alone"]
            charged += f"; view alone {cost_cell(a['cost_charged_low_units'], a['cost_charged'])}"
            se_free += f"; view alone {cost_cell(a['cost_se_free_low_units'], a['cost_se_free'])}"
        row([f"B. {name}", f"{v['coverage']:.2f} ({v['n_accepted']}/{v['n_regions']})", fmt(v["mae_all_pp"]),
             fmt(v["mae_accepted_pp"]), fmt(v["wrong_stop_fraction_of_all"]),
             fmt(v["wrong_stop_fraction_of_accepted"]), charged, se_free])
    for level in LEVELS:
        for conv in CONVENTIONS:
            r = s["equal_cost_random"][seed][level][conv]["exact"]
            mae = mmm(r["mae_all_pp"])
            row([f"B. {random_name(level)}, {CONVENTION_LABELS[conv]} cost matched", "1.00 (forced)", mae, mae,
                 fmt(r["wrong_stop_fraction_of_all"]), fmt(r["wrong_stop_fraction_of_all"]),
                 cost_cell(r["cost_charged_low_units"], r["cost_charged"]),
                 cost_cell(r["cost_se_free_low_units"], r["cost_se_free"])])
    lines += ["", "Equal-cost random rows: exact mean (min-max) over the equal-cost assignments; coverage 1 (forced "
                  "answer), so MAE accepted = MAE all and both wrong-stop shares are equal."]
    for b in s["block_a"]:
        if b["reproduces_expected"] is False:
            lines.append(f"Warning: {b['name']} ({b['dir']}) does not reproduce the published "
                         f"{b['expected_mae_pp_2dp']} pp.")
    lines.append("")

    stages = [str(k) for k in range(1, len(arm) + 1)]
    lines += [f"## Decisions of ours@, outer seed {seed}, {n} regions", "",
              "| Level | " + " | ".join(f"Accepted at stage {k}" for k in stages)
              + " | Abstained | Wrong accepts | Unneeded requests | Abstained although within 5 pp | High-dwell views |",
              "|" + "---|" * (len(stages) + 6)]
    for level in LEVELS:
        c = s["counts"][seed][level]
        row([ours_name(level), *(str(c["accepted_at_stage"][k]) for k in stages), str(c["abstained"]),
             str(c["wrong_accepts"]), str(c["unneeded_requests"]), str(c["abstained_within_tolerance"]),
             str(c["high_dwell_views"])])

    lines += ["", f"## Random abstention at equal coverage, outer seed {seed}", ""]
    for level in LEVELS:
        r = s["random_abstention"][seed][level]
        o = r["ours"]
        flag = " Degenerate: ours abstains none or all regions in every fold, so ours is the only combination." \
            if r["degenerate"] else ""
        lines.append(
            f"- {ours_name(level)}: abstains {sum(r['abstained_per_fold'].values())} of {n} (per fold "
            f"{', '.join(map(str, r['abstained_per_fold'].values()))}); {r['n_combinations']} combinations. Accepted MAE "
            f"ours {fmt(o['mae_accepted_pp'])} pp, random {mmm(r['mae_accepted_pp'])} pp; wrong stops of all ours "
            f"{fmt(o['wrong_stop_fraction_of_all'])}, random {mmm(r['wrong_stop_fraction_of_all'])}; of accepted ours "
            f"{fmt(o['wrong_stop_fraction_of_accepted'])}, random {mmm(r['wrong_stop_fraction_of_accepted'])}; share of "
            f"combinations with accepted MAE <= ours {fmt(r['fraction_with_mae_le_ours'])}.{flag}")

    lines += ["", f"## Equal-cost random arm, outer seed {seed}", ""]
    for level in LEVELS:
        for conv in CONVENTIONS:
            r = s["equal_cost_random"][seed][level][conv]
            d = r["draws"]
            lines.append(
                f"- {random_name(level)}, {CONVENTION_LABELS[conv]} cost matched: {len(d['seeds'])} draws (seeds "
                f"{d['seeds'][0]}-{d['seeds'][-1]}) MAE all {mmm(d)} pp; exact {mmm(r['exact']['mae_all_pp'])} pp; "
                f"equal-cost set size per fold {', '.join(map(str, r['set_sizes']))}; share with fold MAE <= ours per "
                f"fold {', '.join(fmt(x) for x in r['fraction_with_mae_le_ours'])}.")

    seeds = s["seeds_evaluated"]
    lines += ["", f"## Spread over outer seeds {seeds}", "",
              f"The same frozen risk models (fitted on inner seed {s['risk_models']['inner_seed']}) for every outer "
              "seed; min-max over the outer seeds.", ""]
    if len(seeds) < 2:
        lines.append(f"Only outer seed {seed} was evaluated.")
    else:
        lines += ["| Policy | MAE all (min-max) | MAE accepted (min-max) | Coverage (min-max) | Wrong stops of all (min-max) |",
                  "|---|---|---|---|---|"]
        for name in block_b_names():
            o = s["over_seeds"][name]
            row([name, *(f"{fmt(o[k]['min'])}-{fmt(o[k]['max'])}" for k in SPREAD_KEYS[1:3]),
                 f"{fmt(o['coverage']['min'])}-{fmt(o['coverage']['max'])}",
                 f"{fmt(o['wrong_stop_fraction_of_all']['min'])}-{fmt(o['wrong_stop_fraction_of_all']['max'])}"])

    lines += ["", f"## Order sensitivity, outer seed {seed}", ""]
    for level in LEVELS:
        o = s["order_sensitivity"][seed][level]
        m = o["metrics"]
        orders = " x ".join(str(pf["n_orders"]) for pf in o["per_fold"])
        lines.append(
            f"- {ours_name(level)}, over all processing orders of each fold ({orders} = {o['n_combinations']} "
            f"combinations), exact mean (min-max): coverage {mmm(m['coverage'])}; MAE all {mmm(m['mae_all_pp'])} pp; "
            f"MAE accepted {mmm(m['mae_accepted_pp'])} pp; wrong stops of all {mmm(m['wrong_stop_fraction_of_all'])}, "
            f"of accepted {mmm(m['wrong_stop_fraction_of_accepted'])}; cost charged {mmm(m['cost_charged_low_units'])}, "
            f"SE free {mmm(m['cost_se_free_low_units'])} low-view units.")

    lines += ["", "## The rule per fold", ""]
    for fold, r in s["rules"].items():
        lines.append(f"{fold} (held-out {r['held_out_specimen']}):")
        lines += [f"- {x}" for x in r["lines"]]
        lines.append("")
    lines += footnotes(s)
    lines.append(prereg_footer(s))
    return "\n".join(lines) + "\n"


def figure2(s: dict, out: Path) -> Path:
    """Error-cost-coverage, primary seed: one panel per cost convention."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import NullFormatter

    seed = str(s["primary_seed"])
    per = s["per_seed"][seed]
    fig = Figure(figsize=(13, 5.8), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, conv in zip(axes, CONVENTIONS):
        key = f"cost_{conv}_low_units"
        xs_all = []
        for name in CONTROLS:  # drawn over ours@ (always_low and ours@B0 coincide by construction)
            marker, colour = CONTROL_STYLE[name]
            v = per[name]
            ax.scatter([v[key]], [v["mae_all_pp"]], marker=marker, s=46, color=colour, edgecolors="white",
                       linewidths=0.6, zorder=5, label=name + (" (incl. bse_low)" if "view_alone" in v else ""))
            xs_all.append(v[key])
            if "view_alone" in v:
                x = v["view_alone"][key]
                ax.scatter([x], [v["mae_all_pp"]], marker=marker, s=46, facecolors="none", edgecolors=colour,
                           linewidths=1.2, zorder=5, label=f"{name} (view alone)")
                xs_all.append(x)
        xs = [per[ours_name(level)][key] for level in LEVELS]
        ys = [per[ours_name(level)]["mae_all_pp"] for level in LEVELS]
        ax.plot(xs, ys, "-o", color=OURS_COLOUR, lw=1.6, ms=11, zorder=4, label="ours@B0 ... B100")
        points = {}  # levels at the same point share one label
        for level, x, y in zip(LEVELS, xs, ys):
            points.setdefault((round(x, 9), round(y, 9)), []).append(level)
        for (x, y), levels in points.items():
            text = "\n".join(f"{level}, coverage {per[ours_name(level)]['coverage']:.2f}" for level in levels)
            ax.annotate(text, (x, y), textcoords="offset points", xytext=(7, 7), fontsize=8, color=OURS_COLOUR)
        xs_all += xs
        for i, level in enumerate(LEVELS):
            r = s["equal_cost_random"][seed][level][conv]["exact"]
            m = r["mae_all_pp"]
            ax.errorbar([r[key]], [m["mean"]], yerr=[[m["mean"] - m["min"]], [m["max"] - m["mean"]]], fmt="s", ms=5,
                        color=RANDOM_COLOUR, mfc="white", capsize=3, lw=1, zorder=2,
                        label="equal-cost random: exact mean (min-max)" if i == 0 else None)
            xs_all.append(r[key])
        lo, hi = min(xs_all) / 1.25, max(xs_all) * 1.6
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ticks = [t for t in (1, 2, 3, 5, 10, 20, 30, 50, 100, 200) if lo <= t <= hi]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(f"cost, {CONVENTION_LABELS[conv]} (low-view units, log scale)")
        ax.set_title("SE charged as its own image" if conv == "charged"
                     else "SE free with the BSE view of the same dwell", fontsize=10)
        ax.grid(color="#eeeeee", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("MAE over all regions, forced answer (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False, fontsize=9)
    fig.suptitle(f"Error, cost and coverage of the block-B policies, outer seed {seed}", fontsize=11)
    path = out / "figure2.png"
    fig.savefig(path, dpi=150)
    return path


def figure_risk_coverage(s: dict, out: Path) -> Path:
    """One panel per state of the arm and one for ours@B100: primary seed thick, others thin."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    primary = s["primary_seed"]
    seeds = [x for x in s["seeds_evaluated"] if x != primary] + [primary]
    panels = [*s["state_names"], ours_name("B100")]
    fig = Figure(figsize=(4.2 * len(panels), 4.8), layout="constrained")
    axes = fig.subplots(1, len(panels), squeeze=False, sharey=True)[0]
    for ax, name in zip(axes, panels):
        for seed in seeds:
            rc = s["risk_coverage"][str(seed)][name]
            main = seed == primary
            lw = 2.0 if main else 0.8
            alpha = 1.0 if main else 0.6
            cov = rc["coverage"]
            ax.plot(cov, rc["risk_pp"], color=OURS_COLOUR, lw=lw, alpha=alpha, zorder=4)
            ax.plot(cov, rc["oracle_pp"], color="#00b894", lw=lw * 0.7, alpha=alpha, zorder=3)
            ax.plot(cov, rc["worst_pp"], color="#e05050", lw=lw * 0.7, alpha=alpha, zorder=3)
            ax.axhline(rc["random_pp"], color=RANDOM_COLOUR, ls="--", lw=lw * 0.7, alpha=alpha, zorder=2)
            op = rc["operating_point"]
            if op["risk_pp"] is not None:
                ax.plot([op["coverage"]], [op["risk_pp"]], "o", color="black", ms=7 if main else 4,
                        mfc="black" if main else "none", zorder=5)
        ax.axhline(TOLERANCE_PP, color="#bbbbbb", ls=":", lw=1, zorder=1)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("coverage (lowest predicted error first)")
        ax.set_title(name if name != ours_name("B100") else f"{name}: final states", fontsize=10)
        ax.grid(color="#eeeeee", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("mean error of the accepted regions (pp)")
    others = [x for x in seeds if x != primary]
    handles = [Line2D([], [], color=OURS_COLOUR, lw=2, label="ordered by predicted error"),
               Line2D([], [], color=RANDOM_COLOUR, ls="--", label="random (overall mean)"),
               Line2D([], [], color="#00b894", label="oracle ordering"),
               Line2D([], [], color="#e05050", label="worst ordering"),
               Line2D([], [], marker="o", color="black", ls="", label=f"operating point: predicted <= {TOLERANCE_PP:g} pp"),
               Line2D([], [], color="#bbbbbb", ls=":", label=f"{TOLERANCE_PP:g} pp")]
    if others:
        handles += [Line2D([], [], color="#333333", lw=2, label=f"outer seed {primary}"),
                    Line2D([], [], color="#333333", lw=0.8, label="outer seed " + ", ".join(map(str, others)))]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    fig.suptitle(f"Risk-coverage of the held-out regions ({s['n_regions']} per curve)", fontsize=11)
    path = out / "figure_risk_coverage.png"
    fig.savefig(path, dpi=150)
    return path


def format_console(s: dict) -> str:
    seed = str(s["primary_seed"])
    per = s["per_seed"][seed]
    out = []
    if s["synthetic_demo"]:
        out.append("SYNTHETIC DATA: software check, not evidence")
    out.append(f"=== E4: accept / request / abstain; arm {' -> '.join(s['arm'])}; outer seeds {s['seeds_evaluated']}; "
               f"risk models sha256 {s['risk_models']['sha256'][:12]} ===")
    out.append(f"seed {seed}: {'policy':34s} {'cov':>5s} {'MAE all':>7s} {'MAE acc':>7s} {'charged':>8s} {'SE free':>8s}")
    for name in block_b_names():
        v = per[name]
        out.append(f"        {name:34s} {v['coverage']:5.2f} {fmt(v['mae_all_pp']):>7s} {fmt(v['mae_accepted_pp']):>7s} "
                   f"{v['cost_charged_low_units']:8.2f} {v['cost_se_free_low_units']:8.2f}")
    for level in LEVELS:
        for conv in CONVENTIONS:
            r = s["equal_cost_random"][seed][level][conv]
            out.append(f"        {random_name(level) + ' ' + CONVENTION_LABELS[conv]:34s} exact MAE all "
                       f"{mmm(r['exact']['mae_all_pp'])}; set sizes {r['set_sizes']}")
    out.append(f"ours@ decisions, seed {seed} (accepted per stage / abstained / wrong accepts / unneeded requests / "
               "abstained within / high views):")
    for level in LEVELS:
        c = s["counts"][seed][level]
        out.append(f"        {ours_name(level):10s} {'/'.join(str(x) for x in c['accepted_at_stage'].values())}  "
                   f"{c['abstained']}  {c['wrong_accepts']}  {c['unneeded_requests']}  "
                   f"{c['abstained_within_tolerance']}  {c['high_dwell_views']}")
    out.append(f"risk-coverage areas, seed {seed} (ordered / random / oracle / worst; operating point):")
    for name, rc in s["risk_coverage"][seed].items():
        a, op = rc["area"], rc["operating_point"]
        out.append(f"        {name:30s} {a['risk']:.2f} / {a['random']:.2f} / {a['oracle']:.2f} / {a['worst']:.2f}; "
                   f"{op['accepted']}/{rc['n']} accepted, mean error {fmt(op['risk_pp'])} pp")
    return "\n".join(out)


# --------------------------------------------------------------------- run


def run_e4(data, cache_root, risk_models, seeds, out, baseline_dirs=(), arm=DEFAULT_ARM, prereg=PREREG_PATH) -> dict:
    """E4 in the enforced order: (1) every decision, then decision_log.csv; (2) only then
    the held-out labels, the scores and every other output."""
    arm = parse_arm(arm)
    run = start_run(data, cache_root, seeds, False, prereg)  # preregistration first, complete cache
    folds = [fold for fold, _, _, _ in run.folds]
    doc, models_sha, models = load_risk_models(risk_models, folds, arm)
    metas = check_caches(run, cache_root, arm)
    block_a = load_block_a(baseline_dirs, run.specimens, run.dataset.synthetic)
    labels = Labels(run.dataset, run.folds)

    # 1. every policy that makes decisions; no held-out label
    decided = decide(run, metas, models, arm, labels)
    records = policy_records(run, decided)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "decision_log.csv", DECISION_FIELDS, decision_log(run, decided, models))
    write_csv(out / "policy_results.csv", RESULT_FIELDS, records)  # truth columns still empty

    # 2. only now the held-out labels
    labels.open_held_out(out / "decision_log.csv")
    reference = {r["roi"]: labels.held_out(r["roi"]) for _, _, _, test in run.folds for r in test}
    score_records(records, reference)
    write_csv(out / "policy_results.csv", RESULT_FIELDS, records)

    per_seed, counts, ecr, abstention, order, rc = {}, {}, {}, {}, {}, {}
    for seed in run.evaluated:
        key, d = str(seed), decided["seeds"][seed]
        mine = [r for r in records if r["seed"] == seed]
        per_seed[key] = {name: policy_metrics([r for r in mine if r["policy"] == name]) for name in block_b_names()}
        counts[key], ecr[key], abstention[key], order[key] = {}, {}, {}, {}
        for level in LEVELS:
            outcomes = [o for fold in folds for o in d["ours"][level][fold]]
            counts[key][level] = count_table(outcomes, reference, arm)
            tables = fold_tables(run, d, reference, arm, d["ours"][level])
            ecr[key][level] = {conv: equal_cost_random(tables, conv) for conv in CONVENTIONS}
            abstention[key][level] = random_abstention([r for r in mine if r["policy"] == ours_name(level)])
            order[key][level] = order_sensitivity(run, tables, d["orders"][level])
        rc[key] = risk_coverage_blocks(run, d, reference, arm, [r for r in mine if r["policy"] == ours_name("B100")])
    over_seeds = {}
    if len(run.evaluated) > 1:
        over_seeds = {name: {k: spread({str(x): per_seed[str(x)][name][k] for x in run.evaluated}) for k in SPREAD_KEYS}
                      for name in block_b_names()}
    primary = 0 if 0 in run.evaluated else run.evaluated[0]
    inner_seed = doc.get("inner_seed")
    summary = {
        "experiment": "E4",
        "description": "Sequential accept / request / abstain rule (PREREGISTRATION.md sections 6 and 8) with the "
                       "frozen E3 risk models, budget levels as caps, and its block-A and block-B controls",
        "synthetic_demo": run.dataset.synthetic,
        "preregistration": run.prereg,
        "run_time": run.run_time,
        "data": str(data),
        "data_index_sha256": run.index_sha,
        "cache_root": str(cache_root),
        "risk_models": {"path": str(risk_models), "sha256": models_sha, "inner_seed": inner_seed},
        "arm": list(arm),
        "state_names": [rel.state_name(x) for x in arm_states(arm)],
        "levels": {level: {"low_dwell_extras": level != "B0", "high_dwell_share": HIGH_SHARE[level],
                           "high_cap_per_fold": {fold: high_cap(level, len(test)) for fold, _, _, test in run.folds}}
                   for level in LEVELS},
        "tolerance_pp": TOLERANCE_PP,
        "threshold": THRESHOLD,
        "specimens": run.specimens,
        "folds": folds,
        "n_regions": sum(len(test) for _, _, _, test in run.folds),
        "seeds_requested": run.seeds,
        "seeds_evaluated": run.evaluated,
        "primary_seed": primary,
        "seed_note": f"spread over outer seeds, risk models fitted on inner seed {inner_seed}",
        "block_b_policies": block_b_names(),
        "training_mean_fraction": decided["training_mean"],
        "definitions": {
            "coverage, mae_accepted_pp, wrong_stop_*": "the starter's summarize() of the policy's rows",
            "mae_all_pp": "summarize() with every region accepted, at its final estimate (forced answer)",
            "cost_*_low_units": "cost / the region's bse_low cost, regions within a specimen then specimens",
            "unneeded_requests": "requests made although the previous state's error was already <= tolerance (per request)",
            "risk_coverage": "regions sorted by predicted error (stable, region order); for k = 1..n the plain mean "
                             "error of the k lowest; area = mean of the curve over k; operating point = regions with "
                             "predicted error <= tolerance",
            "order_sensitivity": "every processing order of every fold, each equally likely; exact weighted mean, min, max",
        },
        "per_seed": per_seed,
        "counts": counts,
        "equal_cost_random": ecr,
        "random_abstention": abstention,
        "order_sensitivity": order,
        "risk_coverage": rc,
        "over_seeds": over_seeds,
        "rules": rule_block(run, models, arm),
        "block_a": block_a,
        "label_reads": [list(x) for x in labels.log],
        "cache_provenance": {str(seed): {fold: {k: meta.get(k) for k in ("checkpoint", "checkpoint_sha256", "created")}
                                         for fold, (_, meta) in metas[seed].items()} for seed in run.evaluated},
        "code_sha256": code_sha256(),
    }
    summary["notes"] = footnotes(summary)
    write_json(out / "summary.json", summary)
    (out / "table3.md").write_text(format_table3(summary), encoding="utf-8")
    figures = [figure2(summary, out), figure_risk_coverage(summary, out)]
    print(format_console(summary))
    print("wrote " + ", ".join(str(out / x) for x in ("decision_log.csv", "policy_results.csv", "summary.json",
                                                      "table3.md")) + ", " + ", ".join(map(str, figures)))
    return summary


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/processed", help="standard 1024 crops (index.json, labels)")
    ap.add_argument("--cache-root", default="cache/probs")
    ap.add_argument("--risk-models", default="results/e3/risk_models.json", help="written by ours.evaluate e3")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="outer seeds (0 is primary)")
    ap.add_argument("--out", default="results/e4")
    ap.add_argument("--baseline-dirs", nargs="*", default=[],
                    help="starter benchmark outputs (summary.json) for the block-A rows")
    ap.add_argument("--arm", nargs="+", default=list(DEFAULT_ARM), help="ordered views, bse_low first")
    ap.add_argument("--prereg", default=str(PREREG_PATH),
                    help="preregistration file that must exist (default: the repository's; for tests)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    run_e4(a.data, a.cache_root, a.risk_models, a.seeds, a.out, a.baseline_dirs, a.arm, a.prereg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
