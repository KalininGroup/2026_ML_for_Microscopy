"""Build named, fully specified estimators from a compact configuration spec."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from src.phase3b.models import (
    AdmissibilityPrior,
    DecisionOffsetClassifier,
    HierarchicalClassifier,
    SoftVoteEnsemble,
    TunedClassifier,
    make_pipeline,
)


@dataclass(frozen=True)
class Spec:
    model: str                      # base model name, or "ensemble:<a>+<b>"
    feature_set: str
    specimen_mode: str = "none"     # none | onehot | prior
    scaler: str = "standard"        # standard | power | robust
    select_k: tuple = ("all",)      # SelectKBest candidates tuned in the inner loop
    hierarchical: bool = False
    offsets: bool = False           # learn decision offsets inside the training fold

    @property
    def name(self) -> str:
        parts = [self.model, self.feature_set, self.specimen_mode, self.scaler,
                 "k=" + "/".join(map(str, self.select_k))]
        if self.hierarchical:
            parts.append("hier")
        if self.offsets:
            parts.append("offsets")
        return "|".join(parts)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["select_k"] = "/".join(map(str, self.select_k))
        d["name"] = self.name
        return d


def _tuned(model: str, features: list[str], spec: Spec):
    pipe, grid = make_pipeline(model, features, spec.scaler, spec.specimen_mode == "onehot",
                               list(spec.select_k))
    return TunedClassifier(pipe, grid)


def build(spec: Spec, features: list[str]):
    if spec.model.startswith("ensemble:"):
        members = spec.model.split(":", 1)[1].split("+")
        core = SoftVoteEnsemble([_tuned(m, features, spec) for m in members])
    elif spec.hierarchical:
        core = HierarchicalClassifier(_tuned(spec.model, features, spec), _tuned(spec.model, features, spec))
    else:
        core = _tuned(spec.model, features, spec)
    if spec.specimen_mode == "prior":
        core = AdmissibilityPrior(core)
    if spec.offsets:
        core = DecisionOffsetClassifier(core)
    return core
