"""B2 refinement grid: scaling, hierarchy, in-fold decision offsets and fixed ensembles.

The grid is declared a priori (not chosen from sweep outcomes) and spans the feature
sets that contain the supplementary diagnostics plus the frozen F26 reference.
"""

from __future__ import annotations

from src.phase3b.estimators import Spec

REFINE_FEATURE_SETS = ("F26", "S", "P2_20_S", "F26_S")
REFINE_MODELS = ("logistic_l2", "shrinkage_lda", "linear_svm", "rbf_svm", "gaussian_nb")
ENSEMBLES = ("ensemble:logistic_l2+shrinkage_lda", "ensemble:logistic_l2+rbf_svm",
             "ensemble:logistic_l2+extra_trees", "ensemble:logistic_l2+gaussian_nb")


def refine_specs(cfg: dict) -> list[Spec]:
    k = tuple(cfg["select_k"])
    specs: list[Spec] = []
    for fs in REFINE_FEATURE_SETS:
        for model in REFINE_MODELS:
            specs.append(Spec(model, fs, "prior", "power", k))                         # heavy-tail scaling
            specs.append(Spec(model, fs, "prior", "standard", k, hierarchical=True))   # two-stage
            specs.append(Spec(model, fs, "prior", "standard", k, offsets=True))        # in-fold thresholds
        for ens in ENSEMBLES:
            specs.append(Spec(ens, fs, "prior", "standard", k))
    return specs
