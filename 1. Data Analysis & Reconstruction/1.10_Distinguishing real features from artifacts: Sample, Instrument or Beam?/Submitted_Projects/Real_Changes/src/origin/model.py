"""The model as Python classes: its parameters, its rules, checked in order, tuning, saving and loading.

    from origin.model import OriginModel
    model = OriginModel.load("config/config.toml")          # parameters into memory
    table = model.predict(evidence, cases)            # one row per recording, as a pandas DataFrame
    model.save("my-parameters.toml")

The rules are an ordered list of rule names (``[decision] order`` in the parameter file). The rules are asked in
that order and the first whose ratio reaches 1 decides; if none does, the answer is "sample". To change the logic:

- reorder or leave out rules:   ``model.with_order([...])``, ``model.without("drift")``
- add a rule:                    decorate a function with ``@rule(name, origin, kind)`` and put its name in the order
- change a threshold:            ``model.set("decision.beam_change", 0.06)``

Every rule reads the same ``Measures`` of one recording (computed once) and the parameters, and returns
``(ratio, onset)``: ratio = measured value / threshold, so 1 is the decision line; onset is the frame (from 0) where
the change starts, or "" when it builds up from the first frame.
"""
from __future__ import annotations

import copy
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from origin.decide import frame_count, gradual, similarity, step
from origin.evidence import pairs

DEFAULT_ORDER = ["defect", "fringe_step", "fringe_offset", "drift", "step", "beam"]
NOTHING = ("sample", "nothing left to explain", "")
SURE_SHARE = 0.7    # a majority vote is sure at 3.5 of 5 (sure model = 1, not-sure model = 1/2)
FACTORS = 2.0 ** np.linspace(-2, 2, 41)       # tuning tries each threshold from 1/4 to 4 times its value

# Thresholds that tuning may move: (section, key); dose limits are ("dose.tolerated_e_per_A2", specimen)
TUNABLE = [("decision", k) for k in ("defect_sigmas", "drift_gain", "drift_explained", "step_gap", "step_t",
                                     "fringe_misfit", "fringe_contrast", "fringe_offset", "beam_change")] + \
          [("dose", "faint_change")] + \
          [("dose.tolerated_e_per_A2", s) for s in ("bio", "mof")]


# ---------------------------------------------------------------- what every rule can read about one recording
@dataclass
class Measures:
    """The numbers the rules read, worked out once per recording from its evidence and its row in cases.csv."""

    evidence: dict
    case: dict
    free_similarity: np.ndarray      # every pair of frames, after the pair's one fitted transformation
    smear_similarity: np.ndarray     # the same list with compare = "parametric" (kept apart for the earlier method)
    free: np.ndarray                 # 1 - free_similarity: what the transformation cannot explain
    smear: np.ndarray                # 1 - smear_similarity
    step: tuple                      # (gap, t, onset) of the best single step in `smear`
    change: float                    # steady build-up of `free` with the time between frames (beam damage)
    crystal: bool                    # Au, Si or SrTiO3: never damaged by this beam, read through their fringes
    lattice: bool                    # specimens whose drift is read from the fringe positions
    received_dose: float             # e/A2 over the whole series

    @classmethod
    def of(cls, evidence: dict, case: dict, params: dict) -> Measures:
        use_specimen = params["decision"].get("use_specimen", True)
        free_similarity, smear_similarity = similarity(evidence["free"]), similarity(evidence["smear"])
        free, smear = 1 - free_similarity, 1 - smear_similarity
        return cls(evidence=evidence, case=case, free_similarity=free_similarity, smear_similarity=smear_similarity,
                   free=free, smear=smear, step=step(smear), change=gradual(free),
                   crystal=use_specimen and case["specimen"] in params["dose"]["immune"],
                   lattice=use_specimen and case["specimen"] in params["decision"]["lattice"],
                   received_dose=float(case["dose_e_per_A2_per_s"]) * float(case["frame_interval_s"])
                   * frame_count(free))


# ---------------------------------------------------------------- the rules: checked in order, one function each
@dataclass(frozen=True)
class Rule:
    name: str
    origin: str          # the answer when this rule fires: "instrument" or "beam" (or anything you add)
    kind: str            # the reason given with it
    test: Callable[[Measures, dict], tuple[float, object]]
    doc: str = ""


RULES: dict[str, Rule] = {}


def rule(name: str, origin: str, kind: str):
    """Register a rule. The function gets (Measures, parameters) and returns (ratio, onset); it fires at ratio >= 1."""
    def register(test):
        RULES[name] = Rule(name, origin, kind, test, (test.__doc__ or "").strip())
        return test
    return register


@rule("defect", "instrument", "detector defect")
def _defect(m, p):
    """A hot pixel or odd column that stays on the detector while the specimen moves."""
    d = m.evidence["defects"]
    return max(d["column"], d["pixel"]) / p["decision"]["defect_sigmas"], int(d["onset"])


@rule("fringe_step", "instrument", "focus or astigmatism step")
def _fringe_step(m, p):
    """Crystals only: the strength of the fringes jumps, beyond what holder smear can do."""
    f, c = m.evidence["fringe_step"], p["decision"]
    return m.crystal * min(f["misfit"] / c["fringe_misfit"], f["contrast"] / c["fringe_contrast"]), f["onset"]


@rule("fringe_offset", "instrument", "drift missing from the stage log")
def _fringe_offset(m, p):
    """Crystals and graphene: the fringes sit away from where the stage log puts them."""
    f = m.evidence["fringe_offset"]
    return m.lattice * f["errors"] / p["decision"]["fringe_offset"], f["onset"]


@rule("drift", "instrument", "drift missing from the stage log")
def _drift(m, p):
    """The image moves at a constant extra speed that the stage log does not show (not used for crystals)."""
    d, c = m.evidence["drift"], p["decision"]
    return min(d["gain"] / c["drift_gain"], d["explained"] / c["drift_explained"]) * (not m.crystal), d["onset"]


@rule("step", "instrument", "focus or astigmatism step")
def _step(m, p):
    """One sudden change the transformation cannot explain: pairs across it differ more than pairs beside it."""
    gap, t, onset = m.step
    return min(gap / p["decision"]["step_gap"], t / p["decision"]["step_t"]), onset


@rule("beam", "beam", "gradual change of the specimen")
def _beam(m, p):
    """Change that the transformation cannot explain and that builds up with time (dose). When it is unclear, the dose
    received is compared with what the material tolerates; crystals are never damaged by this beam."""
    c, dose = p["decision"], p["dose"]
    ratio = m.change / c["beam_change"]
    if c.get("use_dose", True):
        if m.crystal:
            ratio = 0.0
        elif dose["faint_change"] <= m.change < c["beam_change"]:
            ratio = m.received_dose / dose["tolerated_e_per_A2"].get(m.case["specimen"], np.inf)
    return ratio, ""


# ---------------------------------------------------------------- the model
@dataclass
class OriginModel:
    """Parameters (a nested dict, as in config.toml) plus the order in which the rules are checked."""

    params: dict
    order: list[str] = field(default=None)

    def __post_init__(self):
        self.params = copy.deepcopy(self.params)
        self.order = list(self.order or self.params["decision"].get("order", DEFAULT_ORDER))
        unknown = [name for name in self.order if name not in RULES]
        if unknown:
            raise ValueError(f"no rule called {unknown}; known rules: {list(RULES)}")
        self.params["decision"]["order"] = self.order

    # ---- parameters in and out
    @classmethod
    def load(cls, path: str | Path) -> OriginModel:
        return cls(tomllib.loads(Path(path).read_text()))

    def save(self, path: str | Path) -> Path:
        import tomli_w

        Path(path).write_text(tomli_w.dumps(self.params))
        return Path(path)

    def get(self, where: str):
        """A parameter by its dotted name, e.g. "decision.beam_change" or "dose.tolerated_e_per_A2.bio"."""
        value = self.params
        for key in where.split("."):
            value = value[key]
        return value

    def set(self, where: str, value) -> OriginModel:
        """A copy with one parameter changed."""
        new = self.copy()
        *path, last = where.split(".")
        target = new.params
        for key in path:
            target = target[key]
        target[last] = value
        return new

    def thresholds(self):
        import pandas as pd

        return pd.Series({f"{s}.{k}": self.get(f"{s}.{k}") for s, k in TUNABLE}, name="threshold")

    def copy(self) -> OriginModel:
        return OriginModel(self.params, self.order)

    # ---- the rules, checked in order
    def with_order(self, order: list[str]) -> OriginModel:
        return OriginModel(self.params, order)

    def without(self, *names: str) -> OriginModel:
        return self.with_order([n for n in self.order if n not in names])

    def rules(self):
        import pandas as pd

        return pd.DataFrame([dict(step=n + 1, rule=r.name, answer=r.origin, reason=r.kind, what_it_checks=r.doc)
                             for n, r in enumerate(RULES[name] for name in self.order)])

    # ---- from raw frames to evidence
    def measure(self, data, names: list[str] | None = None, frames: int = 5, workers: int = 1) -> list[dict]:
        """Measure the evidence of recordings in a Dataset (about 3 s each): every pair of frames is lined up by
        the stage log, and each pair's one named transformation is fitted; plus defects, drift and fringes.
        frames < 5 uses only the first frames. workers > 1 measures in parallel processes."""
        names = names or [e["case"] for e in data.evidence]
        jobs = [(str(data.folder), data.cases[n], frames, self.params) for n in names]
        if workers == 1:
            return [_measure_one(job) for job in jobs]
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as pool:
            return list(pool.map(_measure_one, jobs))

    # ---- one recording
    def decide(self, evidence: dict, case: dict) -> dict:
        """Ask the rules in order; the first that reaches 1 decides. Report how sure, and every rule's ratio."""
        c = self.params["decision"]
        m = Measures.of(evidence, case, self.params)
        tested, fired = {}, None
        for name in self.order:
            tested[name] = RULES[name].test(m, self.params)
            if fired is None and tested[name][0] >= 1:
                fired = name
        origin, kind, onset = (RULES[fired].origin, RULES[fired].kind, tested[fired][1]) if fired else NOTHING
        asked = self.order[:self.order.index(fired) + 1] if fired else self.order
        unsure = any(1 / c["unsure_factor"] < tested[name][0] < c["unsure_factor"] for name in asked)
        unsure |= origin == "sample" and float(np.median(m.free)) > c["blind_above"]
        unsure |= f"{case['specimen']} {origin}" in c["never_sure"]
        to_first = [round(float(v), 3) for (i, _), v in zip(pairs(frame_count(m.free)), m.smear_similarity) if i == 0]
        return dict(case=case["case"], origin=origin, kind=kind, onset=onset, sure="not sure" if unsure else "sure",
                    decided_by=fired or "", similarity_to_frame_1=" ".join(map(str, [1.0, *to_first])),
                    **{name: round(float(r), 2) for name, (r, _) in tested.items()})

    # ---- many recordings
    def predict(self, evidence: list[dict], cases: dict):
        """One row per recording: the answer, the reason, the start frame, how sure, and every rule's ratio."""
        import pandas as pd

        return pd.DataFrame([self.decide(e, cases[e["case"]]) for e in evidence]).set_index("case")

    def correct(self, evidence: list[dict], cases: dict, labels: dict) -> int:
        return sum(self.decide(e, cases[e["case"]])["origin"] == labels[e["case"]]["origin"] for e in evidence)

    def tune(self, evidence: list[dict], cases: dict, labels: dict, factors=None,
             score: Callable | None = None, say=print, passes: int = 20) -> OriginModel:
        """Coordinate search: each tunable threshold in turn is tried from a quarter to four times its value, and
        moved only where more recordings come out right (or `score(model, evidence, cases, labels)` is higher);
        among tied best values, the middle one. Passes repeat until nothing changes. Returns a new model."""
        score = score or (lambda model, *data: model.correct(*data))
        factors = FACTORS if factors is None else factors
        model = self.copy()
        best = score(model, evidence, cases, labels)
        say(f"start: {best}")
        for sweep in range(passes):
            changed = False
            for section, key in TUNABLE:
                where = f"{section}.{key}"
                base = model.get(where)
                scores = [score(model.set(where, float(base * f)), evidence, cases, labels) for f in factors]
                top = np.flatnonzero(np.array(scores) == max(scores))
                if max(scores) > best:
                    model = model.set(where, round(float(base * factors[top[len(top) // 2]]), 4))
                    best, changed = max(scores), True
                say(f"pass {sweep + 1} {where}: {base:.4g} -> {model.get(where):.4g}  ({best})")
            if not changed:
                break
        return model


def _measure_one(job) -> dict:
    from origin.evidence import measure
    from origin.frames import load

    folder, case, frames, params = job
    return measure(load(Path(folder), case, frames), params)



# ---------------------------------------------------------------- five models from cross-validation
@dataclass
class Ensemble:
    """The models of a k-fold cross-validation. A recording that was in the pool is answered by the one model that
    did not see it (out of fold); any other recording by a majority vote of all the models."""

    models: list[OriginModel]
    fold: dict[str, int]          # recording -> the index of the model that held it out

    @classmethod
    def load(cls, folder: str | Path) -> Ensemble:
        import json

        folder = Path(folder)
        models = [OriginModel.load(p) for p in sorted(folder.glob("model-*.toml"))]
        return cls(models, json.loads((folder / "folds.json").read_text()))

    def save(self, folder: str | Path) -> Path:
        import json

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for n, model in enumerate(self.models, 1):
            model.save(folder / f"model-{n}.toml")
        (folder / "folds.json").write_text(json.dumps(self.fold, indent=0, sort_keys=True) + "\n")
        return folder

    @property
    def order(self) -> list[str]:
        return self.models[0].order

    def without(self, *names: str) -> Ensemble:
        return Ensemble([m.without(*names) for m in self.models], self.fold)

    def set(self, where: str, value) -> Ensemble:
        return Ensemble([m.set(where, value) for m in self.models], self.fold)

    def decide(self, evidence: dict, case: dict) -> dict:
        name = case["case"]
        if name in self.fold:                                   # out of fold: the model tuned without it
            k = self.fold[name]
            return self.models[k].decide(evidence, case) | dict(model=f"model {k + 1}", votes="")
        answers = [m.decide(evidence, case) for m in self.models]
        return vote(answers)

    def predict(self, evidence: list[dict], cases: dict):
        import pandas as pd

        return pd.DataFrame([self.decide(e, cases[e["case"]]) for e in evidence]).set_index("case")

    def correct(self, evidence: list[dict], cases: dict, labels: dict) -> int:
        return sum(self.decide(e, cases[e["case"]])["origin"] == labels[e["case"]]["origin"] for e in evidence)


def vote(answers: list[dict]) -> dict:
    """Majority vote of several models' answers for one recording. Ties (e.g. 2-2-1) go to the answer with more
    "sure" votes, then to the earlier model. The vote is sure when the models that chose it score at least 70% of
    the models (3.5 of 5), counting a sure model as 1 and a not-sure model as 1/2."""
    from collections import Counter

    count = Counter(a["origin"] for a in answers)
    sure = Counter(a["origin"] for a in answers if a["sure"] == "sure")
    top = max(count.values())
    tied = [o for o in count if count[o] == top]
    winner = max(tied, key=lambda o: (sure[o], -next(i for i, a in enumerate(answers) if a["origin"] == o)))
    first = next(a for a in answers if a["origin"] == winner)
    agree = [a for a in answers if a["origin"] == winner]
    weight = sum(1.0 if a["sure"] == "sure" else 0.5 for a in agree)
    is_sure = len(tied) == 1 and weight >= SURE_SHARE * len(answers)
    return first | dict(sure="sure" if is_sure else "not sure", model="vote",
                        votes=" ".join(f"{o}:{count[o]}" for o in ("sample", "instrument", "beam") if count[o]))
