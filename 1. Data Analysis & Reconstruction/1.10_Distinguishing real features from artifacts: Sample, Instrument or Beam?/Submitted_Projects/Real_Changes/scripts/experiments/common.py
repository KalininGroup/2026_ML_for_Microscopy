"""What every experiment shares: the three labelled sets, the models, the two scores, and parallel jobs.

The names, used the same way in every report:
- test (30):        the 30 labelled challenge recordings. Only here is the CHALLENGE SCORE reported (mean of the
                    macro-F1 over all and over graphene + frozen protein, as the organisers score it).
- validation (120): synthetic seeds 21-24, never used for tuning. Plain macro-F1.
- tuning (600):     synthetic seeds 1-20, the thresholds are tuned on them. Plain macro-F1.

The models:
- SUBMITTED: the 5-model cross-validated ensemble in config/cv (origin.model.Ensemble). A recording in its pool
  (the 600 tuning and the 30 test recordings) is answered out of fold; any other by a majority vote.
- SINGLE:    the one model in config/config.toml, tuned on the 600 tuning recordings (scripts/tune.py).
- START:     the hand-set starting values in config/config-start.toml, from which every tuning starts.
"""
import importlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from origin.data import CONTESTED, RESULTS, ROOT, challenge, macro_f1, synthetic
from origin.model import Ensemble, OriginModel

TEST = "test (30)"
VALIDATION = "validation (120)"
TUNING = "tuning (600)"
SUBMITTED = Ensemble.load(ROOT / "config" / "cv")
SINGLE = OriginModel.load(ROOT / "config" / "config.toml")
START = OriginModel.load(ROOT / "config" / "config-start.toml")
ONE_THREAD = {k: "1" for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")}


def datasets(frames: int = 5) -> dict:
    """The three labelled sets (origin.data.Dataset), by name. frames < 5: the evidence of the first frames only."""
    suffix = "" if frames == 5 else f"-{frames}-frames"
    return {TEST: challenge(RESULTS / f"evidence{suffix}.json").labelled(),
            VALIDATION: synthetic(range(21, 25), RESULTS / "practice" / f"evidence{suffix}.json"),
            TUNING: synthetic(range(1, 21), RESULTS / "practice" / f"evidence{suffix}.json")}


def score(answers: dict[str, str], data, name: str) -> dict:
    """Correct answers and macro-F1 x 100; for the test (30) also the challenge score."""
    pairs = [(data.labels[k]["origin"], a) for k, a in answers.items()]
    out = dict(cases=len(pairs), correct=sum(t == a for t, a in pairs), macro_f1=round(macro_f1(pairs), 1))
    if name == TEST:
        hard = [(data.labels[k]["origin"], a) for k, a in answers.items() if data.cases[k]["specimen"] in CONTESTED]
        out["challenge_score"] = round((macro_f1(pairs) + macro_f1(hard)) / 2, 1)
    return out


def answers(model, data) -> dict[str, str]:
    """The cause a model (OriginModel or Ensemble) names for every recording of a set."""
    return {e["case"]: model.decide(e, data.cases[e["case"]])["origin"] for e in data.evidence}


def scores(model, sets: dict) -> dict:
    """score() of one model on every set."""
    return {name: score(answers(model, data), data, name) for name, data in sets.items()}


def parallel(module: str, jobs: list, workers: int = 10) -> list:
    """job(arg) of `module` for every arg in jobs, in `workers` child processes; the results in the order of jobs.
    Jobs and results must be JSON. (Child processes are started with subprocess, as in scripts/measure.py: the
    sandbox these experiments ran in blocks multiprocessing.)"""
    workers = min(workers, len(jobs))
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "jobs.json").write_text(json.dumps(jobs))
        runs = [subprocess.Popen([sys.executable, "-m", "scripts.experiments.common", module, folder, str(i),
                                  str(workers)], env=os.environ | ONE_THREAD) for i in range(workers)]
        if any(r.wait() for r in runs):
            sys.exit("a parallel job failed")
        done = {}
        for i in range(workers):
            done |= {int(k): v for k, v in json.loads(Path(folder, f"{i}.json").read_text()).items()}
    return [done[n] for n in range(len(jobs))]


def _child(module: str, folder: str, i: int, workers: int):
    jobs = json.loads(Path(folder, "jobs.json").read_text())
    job = importlib.import_module(module).job
    done = {n: job(jobs[n]) for n in range(i, len(jobs), workers)}
    Path(folder, f"{i}.json").write_text(json.dumps(done))


if __name__ == "__main__":
    _child(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
