"""Exact trade-off between completion and beam exposure on small targets (trimer, periodic_trimer, islands)."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from fablib import PRESETS, FabricationEnv, decode_action, heuristic, silicon_sites

PRICES = (0., .002, .005, .01, .015, .02, .03, .04, .05, .06, .08, .1, .125, .15, .2, .3, .5, 1.)
CONTROLLERS = ("greedy", "dose_aware", "planner", "risk_planner")
COMPONENTS = ("completion", "exposure", "actions", "damage")


class Model:
    """Every Si configuration of a design and every move between them, with the rates of each dose."""

    def __init__(self, design, settings, starts=400):
        with FabricationEnv(design=design, settings=settings, backend="fast") as env:
            first = []
            for seed in range(starts if isinstance(starts, int) else 1):
                obs, _ = env.reset(seed=seed)
                first.append(tuple(sorted(silicon_sites(obs))))
        if not isinstance(starts, int):
            first = [tuple(sorted(int(i) for i in s)) for s in starts]
        self.design, self.settings, self.obs = design, settings, obs
        nbr, prot = obs["neighbors"], obs["protected"].astype(bool)
        n, k_si = len(nbr), design.dopant_count
        self.states = list(itertools.combinations([i for i in range(n) if not prot[i]], k_si))
        self.index = {s: i for i, s in enumerate(self.states)}
        self.goal = self.index[tuple(sorted(design.target))]
        self.first = np.array([self.index[s] for s in first])
        src, dst, alt1, alt2, n_alt, dest_site, self.move_of = [], [], [], [], [], [], {}
        for i, s in enumerate(self.states):
            occupied = set(s)
            for origin in s:
                open_ = [int(j) for j in nbr[origin] if j >= 0 and not prot[j] and j not in occupied]
                for j in open_:
                    to = lambda site: self.index[tuple(sorted((occupied - {origin}) | {site}))]
                    alts = [to(t) for t in open_ if t != j]
                    self.move_of[i, origin, list(nbr[origin]).index(j)] = len(src)
                    src.append(i), dst.append(to(j)), n_alt.append(len(alts)), dest_site.append(j)
                    alts += [i] * (2 - len(alts))
                    alt1.append(alts[0]), alt2.append(alts[1])
        self.src, self.dst, self.alt1, self.alt2, self.n_alt = (np.array(a) for a in (src, dst, alt1, alt2, n_alt))
        law = obs["site_rates"].astype(float)[np.array(dest_site)]
        self.p_ex, self.p_un, self.p_dmg, self.p_miss = (law[:, :, c].copy() for c in range(4))
        self.p_miss[self.n_alt == 0] += self.p_un[self.n_alt == 0]
        self.p_un[self.n_alt == 0] = 0.
        self.share = np.where(self.n_alt > 0, 1. / np.maximum(self.n_alt, 1), 0.)[:, None]
        self.has_moves, self.block = np.unique(self.src, return_index=True)
        self.n_act, self.n_dose = settings.actions, settings.exposure

    def q_values(self, V, cost):
        """Q[move, dose, exposure left] of one component, given its V[state, exposure left] with one command
        fewer."""
        Q = np.full((len(self.src), 3, self.n_dose + 1), np.nan)
        for level in range(3):
            v = V[:, :self.n_dose - level]
            stray = (v[self.alt1] + v[self.alt2] * (self.n_alt == 2)[:, None]) * self.share
            Q[:, level, level + 1:] = (cost[:, level, None] + self.p_ex[:, level, None] * v[self.dst]
                                       + self.p_un[:, level, None] * stray + self.p_miss[:, level, None] * v[self.src])
        return Q

    def costs(self):
        dose = np.broadcast_to(np.arange(1., 4.), self.p_ex.shape)
        return dict(completion=np.zeros_like(self.p_ex), exposure=dose, actions=np.ones_like(self.p_ex),
                    damage=self.p_dmg)

    def solve(self, choose):
        """Run the finite-horizon recursion."""
        costs = self.costs()
        V = {c: np.zeros((len(self.states), self.n_dose + 1)) for c in COMPONENTS}
        V["completion"][self.goal] = 1.
        cols = np.arange(self.n_dose + 1)[None]
        for _ in range(self.n_act):
            Q = {c: self.q_values(V[c], costs[c]) for c in COMPONENTS}
            move, level = choose(Q)
            new = {}
            for c in COMPONENTS:
                picked = np.where(move >= 0, Q[c][np.maximum(move, 0), level, cols], 0.)
                new[c] = np.zeros_like(V[c])
                new[c][self.has_moves] = picked
                new[c][self.goal] = float(c == "completion")
            V = new
        return {c: float(V[c][self.first, self.n_dose].mean()) for c in COMPONENTS}

    def optimal(self, price=0., action_price=0.):
        """The policy maximising completion - price * exposure - action_price * commands."""
        def choose(Q):
            J = Q["completion"] - price * Q["exposure"] - action_price * Q["actions"]
            J = np.where(np.isnan(J), -np.inf, J)
            level = J.argmax(axis=1)
            J = J.max(axis=1)
            best = np.maximum.reduceat(J, self.block, axis=0)
            group = np.searchsorted(self.has_moves, self.src)
            ids = np.where(J >= best[group], np.arange(len(self.src))[:, None], len(self.src))
            move = np.minimum.reduceat(ids, self.block, axis=0)
            move = np.where(np.isfinite(best), move, -1)
            return move, level[np.maximum(move, 0), np.arange(J.shape[1])[None]]
        return self.solve(choose)

    def controller(self, policy):
        """Exact value of a controller (a name for fablib.heuristic or a callable obs -> action)."""
        if isinstance(policy, str):
            name = policy
            policy = lambda o: heuristic(o, name)
        obs, design = self.obs, self.design
        nbr, prot, n, k_si = obs["neighbors"], obs["protected"].astype(bool), len(obs["neighbors"]), design.dopant_count
        target_row = np.isin(np.arange(n), design.target)[None].astype(np.int8)
        move, level = np.full((len(self.states), 4), -1), np.zeros((len(self.states), 4), int)
        for i, s in enumerate(self.states):
            legal = np.array([[j >= 0 and not prot[j] and j not in s for j in nbr[origin]] for origin in s])
            if i == self.goal or not legal.any():
                continue
            occupied = np.zeros(n, np.int8)
            occupied[list(s)] = 1
            atom = np.zeros(n, np.int32)
            atom[list(s)] = np.arange(k_si)
            atom[occupied == 0] = np.arange(k_si, n)
            for cap in (1, 2, 3):
                mask = (legal[:, :, None] & (np.arange(1, 4) <= cap)).ravel().astype(np.int8)
                state = dict(si_at_site=occupied, target_si=target_row, protected=prot.astype(np.int8),
                             atom_at_site=atom, neighbors=nbr, site_rates=obs["site_rates"], action_mask=mask,
                             budget=np.array([self.n_act, self.n_dose], np.int32))
                slot, direction, dose = decode_action(int(policy(state)))
                move[i, cap], level[i, cap] = self.move_of[i, s[slot], direction], dose - 1
        cap_of = np.minimum(np.arange(self.n_dose + 1), 3)
        chosen = move[self.has_moves][:, cap_of], level[self.has_moves][:, cap_of]
        return self.solve(lambda Q: chosen)


def with_cost_per_build(point):
    """exposure_per_build: expected exposure spent until one exact build exists, restarting after a failure."""
    done = point["completion"]
    return dict(point, exposure_per_build=point["exposure"] / done if done > 0 else float("inf"),
                actions_per_build=point["actions"] / done if done > 0 else float("inf"))


def frontier(model, prices=PRICES):
    return [with_cost_per_build(dict(price=p, **model.optimal(price=p))) for p in prices]


def controller_points(model, controllers=CONTROLLERS):
    return {c: with_cost_per_build(model.controller(c)) for c in controllers}


def report_starts(report_json):
    """The starting configurations of a saved evaluation (report.json), one per paired trial."""
    report = json.loads(Path(report_json).read_text())
    return [episode["initial"] for episode in next(iter(report["runs"].values()))]


def run(target, starts=400, out="runs/pareto"):
    """starts: how many starts to sample, or a list of starting configurations (see report_starts)."""
    design, settings = PRESETS[target]
    model = Model(design, settings, starts)
    result = dict(target=target, design=design.name, configurations=len(model.states), starts=len(model.first),
                  budgets=dict(actions=settings.actions, exposure=settings.exposure, scenario=settings.scenario),
                  frontier=frontier(model), action_frontier=[
                      with_cost_per_build(dict(action_price=p, **model.optimal(action_price=p))) for p in PRICES],
                  controllers=controller_points(model))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{target}.json").write_text(json.dumps(result, indent=1))
    return result


def show(result):
    row = lambda label, p: (f"  {label:<22} completion {p['completion']:.4f}  exposure {p['exposure']:6.3f}  "
                            f"commands {p['actions']:6.3f}  damage {p['damage']:.4f}  "
                            f"exposure/build {p['exposure_per_build']:6.3f}")
    print(f"\n{result['design']} · {result['configurations']} configurations · {result['budgets']}")
    for p in result["frontier"]:
        print(row(f"optimal, price {p['price']:g}", p))
    for p in result["action_frontier"][1:]:
        print(row(f"optimal, act.price {p['action_price']:g}", p))
    for name, p in result["controllers"].items():
        print(row(name, p))


def plot(result, measured=None, path=None):
    """Completion against mean exposure: the exact frontier, the exact value of each rule-based controller
    and, optionally, measured controllers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grid, blue, orange = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
    front = sorted({(round(p["exposure"], 6), round(p["completion"], 6)) for p in result["frontier"]})
    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=160)
    xs, ys = zip(*front)
    right = max(xs) + .55
    ax.fill_between([*xs, right], [*ys, ys[-1]], 1., color=blue, alpha=.07, lw=0)
    ax.plot(xs, ys, color=blue, lw=2, marker="o", ms=3.5, label="best achievable (exact)")
    ax.plot([xs[-1], right], [ys[-1], ys[-1]], color=blue, lw=2, ls=(0, (4, 3)),
            label=f"ceiling: {ys[-1]:.1%}, more exposure does not help")
    ax.annotate("no controller can be here", (xs[0], 1.), xytext=(6, -14), textcoords="offset points",
                color=blue, fontsize=8.5)
    for name, p in result["controllers"].items():
        if not (min(xs) - .5 < p["exposure"] < max(xs) + .5):
            continue
        left = p["exposure"] <= max(xs)
        ax.plot(p["exposure"], p["completion"], "s", color=soft, ms=7, mec="white", mew=1.5, zorder=3)
        ax.annotate(name, (p["exposure"], p["completion"]), xytext=(-2, -15) if left else (8, -4),
                    textcoords="offset points", ha="center" if left else "left", color=ink, fontsize=9)
    for name, (x, y, se, se_x) in (measured or {}).items():
        ax.errorbar(x, y, yerr=se, xerr=se_x, fmt="D", color=orange, ms=7, mec="white", mew=1.5, ecolor=orange, elinewidth=1.2,
                    capsize=3, zorder=4)
        ax.annotate(name, (x, y), xytext=(-8, 8), textcoords="offset points", ha="right", color=ink, fontsize=9)
    ax.plot([], [], "s", color=soft, ms=7, label="rule-based controller (exact)")
    if measured:
        ax.plot([], [], "D", color=orange, ms=7, label="trained GNN (measured, ±1 s.e.)")
    ax.set_xlim(min(xs) - .35, right)
    ax.set_xlabel("mean beam exposure per episode (synthetic units)", color=soft)
    ax.set_ylabel("exact completion probability", color=soft)
    ax.set_title(f"{result['design']}: completion against exposure", loc="left", color=ink, fontsize=11)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1., decimals=1))
    ax.grid(color=grid, lw=.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=soft, length=0)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=ink)
    fig.tight_layout()
    path = Path(path or f"runs/pareto/{result['target']}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targets", nargs="+", default=["trimer", "periodic_trimer"])
    parser.add_argument("--starts", type=int, default=400, help="sampled starting configurations")
    parser.add_argument("--out", default="runs/pareto")
    args = parser.parse_args()
    for name in args.targets:
        show(run(name, args.starts, args.out))
