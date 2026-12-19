"""Exact finite-budget planning on the starter trimer, using public observations only."""
from itertools import combinations
from pathlib import Path
import json
import time
import matplotlib
import numpy as np
from atomfab_gym import encode_action, silicon_sites
from atomfab_gym.evaluation.policy import evaluate

matplotlib.use("Agg")


class TrimerDP:
    def solve(self, obs):
        target = tuple(np.flatnonzero(obs["target_si"][0]))
        allowed = np.flatnonzero(obs["protected"] == 0)
        self.index = {s:i for i,s in enumerate(combinations(allowed, len(target)))}
        actions, exposure = map(int, obs["budget"])
        # One row per legal origin/direction pair, independent of the exposure level.
        moves = []
        for state,i in self.index.items():
            for site in state:
                destinations = [(d,j) for d,j in enumerate(obs["neighbors"][site])
                                if j >= 0 and not obs["protected"][j] and j not in state]
                after = [self.index[tuple(sorted((set(state)-{site}) | {j}))] for _,j in destinations]
                for k,(d,j) in enumerate(destinations):
                    other = after[:k]+after[k+1:] or [i]
                    moves.append((i,site,d,j,after[k],other[0],other[-1]))
        self.moves = np.array(moves)
        src, _, _, dest, hit, alt1, alt2 = self.moves.T
        rates = obs["site_rates"][dest].astype(float)
        # Damage terminates with zero. A slip goes uniformly to another legal neighbour.
        value = np.zeros((actions+1, exposure+1, len(self.index)))
        value[:, :, self.index[target]] = 1.
        for t in range(1, actions+1):
            for dose in (1,2,3):
                ph, ps, _, pm = rates[:, dose-1].T
                prev = value[t-1, :exposure+1-dose]
                q = (ph*prev[:,hit] + 0.5*ps*(prev[:,alt1]+prev[:,alt2]) + pm*prev[:,src])
                best = np.maximum.reduceat(q, np.flatnonzero(np.r_[True, np.diff(src)!=0]), axis=1)
                np.maximum(value[t,dose:], best, out=value[t,dose:])
        self.value = value

    def __call__(self, obs):
        if not hasattr(self,"value"):
            self.solve(obs)
        sites = silicon_sites(obs)
        i = self.index[tuple(sorted(sites))]
        t,e = obs["budget"]
        choices = []
        for _,origin,d,j,hit,a,b in self.moves[self.moves[:,0]==i]:
            for dose in range(1,min(3,e)+1):
                act = encode_action(sites.index(origin),d,dose)
                assert obs["action_mask"][act]
                ph,ps,_,pm = obs["site_rates"][j,dose-1].astype(float)
                v = self.value[t-1,e-dose]
                q = ph*v[hit]+0.5*ps*(v[a]+v[b])+pm*v[i]
                choices.append((q,-dose,-act))
        best,_,neg = max(choices)
        assert np.isclose(best,self.value[t,e,i])
        return -neg


def show(report):
    for name,s in report["summaries"].items():
        print(name, "completion damage occupancy_pct exposure actions", s["completion_rate"],
              s["damage_rate"], *(s[k]["mean"] for k in ("accuracy_pct","exposure","actions")))


if __name__ == "__main__":
    tic = time.perf_counter()
    # Use the upstream training and evaluation cells verbatim. Skip export and optional labs.
    starter = Path(__file__).parent / "atomfab-gym/hackathon/starter.ipynb"
    cells = json.loads(starter.read_text())["cells"]
    ns = {"__name__":"__main__"}
    for i in (2,3,5,6,10,12,13,15):
        exec(compile("".join(cells[i]["source"]), f"starter.ipynb cell {i}", "exec"), ns)
    show(ns["results"])
    print("starter seconds", time.perf_counter()-tic)
    tic = time.perf_counter()
    show(evaluate(ns["plan"], TrimerDP(), seed=ns["EVAL_SEED"], baselines=("planner","greedy")))
    print("DP and public planners seconds", time.perf_counter()-tic)
