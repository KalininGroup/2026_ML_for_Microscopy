"""How the result depends on the number of tuning recordings: tune one model on growing random subsets of the tuning
(600) (synthetic seeds 1-20), and score each tuned model on the test (30) and the validation (120).

    uv run python -m scripts.experiments.learning              start from the hand-set values: reports/learning-from-hand-set.json
    uv run python -m scripts.experiments.learning --scramble   start from random values:      reports/learning-from-random.json

Subsets are whole synthetic seeds (30 recordings each): 0, 1, 2, 4, 8, 16 and 20 seeds, five random draws each
(one for 0 and all 20 from the hand-set start). Every run starts from config/config-start.toml (scrambled with
--scramble: each threshold a quarter to four times its value, scripts/tune.scrambled).
"""
import json
import sys

import numpy as np

from origin.model import OriginModel
from scripts.experiments.common import RESULTS, START, TEST, TUNING, VALIDATION, datasets, parallel, score
from scripts.tune import scrambled

SEEDS_PER_RUN = (0, 1, 2, 4, 8, 16, 20)
DRAWS = 5
SETS = datasets()


def job(args):
    seeds, draw, scramble = args
    model = OriginModel(scrambled(START.params, draw)) if scramble else START
    tuning = SETS[TUNING].subset(lambda k: int(k.split("-")[1]) in seeds)
    if seeds:
        model = model.tune(tuning.evidence, tuning.cases, tuning.labels, say=lambda *_: None)
    out = dict(seeds=sorted(seeds), tuning=len(tuning),
               tuning_correct=model.correct(tuning.evidence, tuning.cases, tuning.labels) if seeds else None)
    for name in (TEST, VALIDATION):
        data = SETS[name]
        out[name] = score({e["case"]: model.decide(e, data.cases[e["case"]])["origin"] for e in data.evidence},
                          data, name)
    return out


def main():
    scramble = "--scramble" in sys.argv      # start from random values instead of the hand-set ones
    rng = np.random.default_rng(0)
    jobs = []
    for n in SEEDS_PER_RUN:
        draws = DRAWS if scramble or n not in (0, 20) else 1
        jobs += [([int(s) for s in rng.choice(np.arange(1, 21), n, replace=False)], d, scramble) for d in range(draws)]
    results = parallel("scripts.experiments.learning", jobs)
    name = "learning-from-random.json" if scramble else "learning-from-hand-set.json"
    (RESULTS / name).write_text(json.dumps(dict(
        start="random, a quarter to four times the hand-set values" if scramble else "the hand-set values",
        model="one model (not the ensemble)", runs=results), indent=1) + "\n")
    for n in sorted({r["tuning"] for r in results}):
        group = [r for r in results if r["tuning"] == n]
        print(n, TEST, [r[TEST]["correct"] for r in group], VALIDATION, [r[VALIDATION]["correct"] for r in group])


if __name__ == "__main__":
    main()
