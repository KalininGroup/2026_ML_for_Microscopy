"""Five-fold cross-validation: the 600 synthetic tuning recordings and the 30 labelled challenge recordings are
pooled and split into 5 folds; each of 5 models is tuned (from config/config-start.toml) on 4 folds and holds out
the 5th. Every labelled recording is then answered by the model tuned without it; anything else (the 120 synthetic
validation recordings, the 60 unlabelled ones) by a majority vote of the 5 models (origin.model.Ensemble).

    uv run python -m scripts.cv        writes config/cv/model-1.toml ... model-5.toml and config/cv/folds.json

The folds are stratified: each holds 2 + 2 + 2 of the 30 labelled (sample, instrument, beam) and 120 of the 600.
The 5 tunings run in parallel processes (about 5 minutes).
"""
import subprocess
import sys

import numpy as np

from origin.data import ROOT, challenge, synthetic
from origin.model import Ensemble, OriginModel

K, SEED = 5, 0
OUT = ROOT / "config" / "cv"
START = ROOT / "config" / "config-start.toml"


def pool():
    """The pooled recordings: evidence, cases and labels of the 600 synthetic tuning and the 30 labelled ones."""
    synth, labelled = synthetic(range(1, 21)), challenge().labelled()
    evidence = synth.evidence + labelled.evidence
    cases = {e["case"]: (synth.cases | labelled.cases)[e["case"]] for e in evidence}
    labels = {e["case"]: (synth.labels | labelled.labels)[e["case"]] for e in evidence}
    return evidence, cases, labels


def folds(evidence, labels) -> dict[str, int]:
    """Each recording's fold, stratified by where it comes from (synthetic or challenge) and by its true cause."""
    rng, fold = np.random.default_rng(SEED), {}
    groups = {}
    for e in evidence:
        name = e["case"]
        groups.setdefault((name.startswith("practice"), labels[name]["origin"]), []).append(name)
    offset = 0
    for key in sorted(groups):
        names = sorted(groups[key])
        for i, n in enumerate(rng.permutation(names)):
            fold[str(n)] = (i + offset) % K
        offset += len(names)          # carry on round-robin, so that folds stay the same size
    return fold


def tune_one(k: int):
    evidence, cases, labels = pool()
    fold = folds(evidence, labels)
    train = [e for e in evidence if fold[e["case"]] != k]
    model = OriginModel.load(START).tune(train, cases, labels, say=lambda line: None)
    model.save(OUT / f"model-{k + 1}.toml")


def main():
    evidence, cases, labels = pool()
    fold = folds(evidence, labels)
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [subprocess.Popen([sys.executable, "-m", "scripts.cv", str(k)]) for k in range(K)]
    if any(r.wait() for r in runs):
        sys.exit("a fold failed")
    ensemble = Ensemble([OriginModel.load(OUT / f"model-{k + 1}.toml") for k in range(K)], fold)
    ensemble.save(OUT)
    for k in range(K):
        held = [e for e in evidence if fold[e["case"]] == k]
        print(f"model {k + 1}: out of fold {ensemble.models[k].correct(held, cases, labels)}/{len(held)}")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        tune_one(int(sys.argv[1]))
    else:
        main()
