"""Claude operates a virtual AFM: it looks at each scan, then picks the next speed and gain.

The instrument is a toy model (experiments.virtual_scan), not a real microscope. Claude, Bayesian
optimisation and random search get the same surfaces, the same score and the same number of scans.
The toy follows textbook rules (slower is quieter, too much gain rings) that Claude knows beforehand and the
optimiser does not. Claude picks any value; the optimiser and the ceiling use a 14 x 14 grid.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from afm_trust import score
from experiments import fidelity, reward_ceiling, tune, virtual_scan
from simulate import surface

SPEED, GAIN = (0.3, 20.0), (0.3, 5.0)
BRIEF = """You operate an atomic force microscope on a flat, silicon-like sample. Choose the scan speed
({s0} to {s1}, arbitrary units) and the feedback gain ({g0} to {g1}, arbitrary units) that give the most faithful image.
You have {left} scan(s) left out of {budget}. At the end, the setting with the highest trust score is kept.

The trust score runs from 0 to 100 and is the product of parts between 0 and 1: agreement of trace and retrace,
continuity between lines, resolution, absence of line jumps, absence of ripple, absence of scars.

Scans so far, oldest first:
{history}

The image shows the latest scan: trace, retrace and their difference. Decide what limits the image now, then choose
the next setting. Use the history: do not repeat a setting unless you want to check the noise of the score."""


class NextScan(BaseModel):
    diagnosis: str = Field(description="One sentence: what limits the latest image")
    reason: str = Field(description="One sentence: why the next setting should help")
    speed: float
    gain: float


class Bench:
    """One sample under the virtual microscope."""
    def __init__(self, seed, n=192):
        self.z, self.rng = surface(n, rng=seed + 50), np.random.default_rng(seed)

    def scan(self, speed, gain):
        return score(*virtual_scan(self.z, speed, gain, rng=self.rng))

    def true_fidelity(self, speed, gain):
        return fidelity(virtual_scan(self.z, speed, gain, rng=7)[0], self.z)

    def start(self, speed=SPEED, gain=GAIN):
        lo, hi = np.log([speed[0], gain[0]]), np.log([speed[1], gain[1]])
        return tuple(np.exp(self.rng.uniform(lo, hi)))


def run_claude(judge, seed, budget):
    bench, log = Bench(seed), []
    speed, gain = bench.start()
    why = {"diagnosis": "", "reason": "random starting point"}
    for i in range(budget):
        r = bench.scan(speed, gain)
        log.append({"seed": seed, "scan": i + 1, "speed": round(float(speed), 3), "gain": round(float(gain), 3),
                    "score": r["score"], "fidelity": bench.true_fidelity(speed, gain), **why})
        if i == budget - 1:
            break
        history = "\n".join(f"{h['scan']}. speed {h['speed']}, gain {h['gain']} -> score {h['score']:.1f}" for h in log)
        history += "\nParts of the latest score: " + json.dumps({k: round(v, 2) for k, v in r["parts"].items()})
        text = BRIEF.format(s0=SPEED[0], s1=SPEED[1], g0=GAIN[0], g1=GAIN[1], left=budget - i - 1, budget=budget,
                            history=history)
        a = judge.ask(r, text, NextScan)
        speed, gain = float(np.clip(a["speed"], *SPEED)), float(np.clip(a["gain"], *GAIN))
        why = {"diagnosis": a["diagnosis"], "reason": a["reason"]}
    return log


def run_random(seed, budget, **limits):
    bench = Bench(seed)
    tried = [bench.start(**limits) for _ in range(budget)]
    best = max(tried, key=lambda p: bench.scan(*p)["score"])
    return bench.true_fidelity(*best)


def compare(judge, seeds=range(20), budget=8, workers=6):
    """Same budget for everyone. Returns a summary per sample and Claude's full logbook."""
    seeds, errors = list(seeds), []

    def one(s):
        try:
            return run_claude(judge, s, budget)
        except Exception as e:
            errors.append(f"sample {s}: {type(e).__name__}: {e}"[:300])
            return None
    with ThreadPoolExecutor(workers) as ex:
        logs = [x for x in ex.map(one, seeds) if x]
    judge.save()
    rows = []
    for log in logs:
        s, best = log[0]["seed"], max(log, key=lambda h: h["score"])
        bo = tune(budget=budget, seed=s, start=2)
        rows.append({"seed": s, "start": log[0]["fidelity"], "Claude": best["fidelity"],
                     "Bayesian optimisation": bo["fidelity_chosen"], "random search": run_random(s, budget),
                     "random in a sensible range": run_random(s, budget, speed=(0.5, 5.0), gain=(0.5, 2.5)),
                     "ceiling of the score": reward_ceiling(s)["ceiling"], "best possible": bo["fidelity_best_possible"]})
    return pd.DataFrame(rows), pd.DataFrame([h for log in logs for h in log]), errors
