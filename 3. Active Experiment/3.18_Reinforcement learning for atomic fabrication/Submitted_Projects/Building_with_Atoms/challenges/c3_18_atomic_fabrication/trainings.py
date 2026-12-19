"""How much does the result depend on the training? Kit's three-atom pattern, many trainings per agent, every agent judged on the same 2000 starts.
python trainings.py [TRAININGS] -> results/trainings.json (one row per training) and a summary on the screen. Two processes.
The kit has two shaped rewards, and the Q learner is trained with each:
  env       what FabricationEnv pays when no reward is given (used by learner.py)
  notebook  the seven terms of the starter notebook: env plus a term for adjacent target pairs and a cost per command (used by rewards.py)"""
import json, pathlib, sys
from multiprocessing import Pool
import numpy as np
from atomfab_gym import FabricationEnv
from atomfab_gym.agents.tabular_agent import Agent
from exact import Exact, published
from learner import draw, learn
from rewards import KEYS, score, shaped
from small import T
OUT = pathlib.Path(__file__).resolve().parent / "results"


def one(seed):
    d, s = T["trimer"]; P = Exact(d, s, published(s)); rows = []
    with FabricationEnv(d, s, backend="hybrid") as env: C = learn(env, P, 1536, seed, (48, 1536))
    for m in (48, 1536): rows.append(("ours", m, seed, *score(P.solve(draw(C[m])), d, s)))
    for name, f in (("kit Q learner, env reward", None), ("kit Q learner, notebook reward", shaped)):
        for m in (1536, 30000):
            with FabricationEnv(d, s, reward_fn=f, backend="hybrid" if m < 2000 else "fast") as env: rows.append((name, m, seed, *score(Agent.train(env, steps=m, seed=seed), d, s)))
    print("training", seed, *("%.4f" % r[3] for r in rows), flush=True); return rows


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    with Pool(2) as p: R = [tuple(r) for rows in p.imap(one, range(n), chunksize=1) for r in rows]
    OUT.mkdir(exist_ok=True); (OUT / "trainings.json").write_text("[\n" + ",\n".join(json.dumps(dict(zip(("agent", "shots", "training", *KEYS), r))) for r in R) + "\n]\n")
    for k in dict.fromkeys(r[:2] for r in R):
        x = np.array([r[3:] for r in R if r[:2] == k]); e = x[:, 0]
        print(f"{k[0]:31s}{k[1]:6d} shots, {len(e)} trainings: exact builds mean {e.mean():.3f}, sd {e.std(ddof=1):.3f}, median {np.median(e):.3f}, {e.min():.3f} to {e.max():.3f} | damaged {x[:, 1].mean():.3f}  exposure {x[:, 2].mean():.2f}")
