"""AtomFab library: targets, rewards, features, agents, training/evaluation and submission helpers."""

# ─── setup ─────────────────────────────────────────────────────────────────
import heapq
import itertools
import json
import shutil
import sys
import zipfile
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

def _stub_pallas_triton():
    """Windows jaxlib ships no Triton extension, so `jax.experimental.pallas.triton` cannot be imported."""
    try:
        import jax.experimental.pallas.triton  # noqa: F401
    except ImportError as err:
        import types
        import jax.experimental.pallas as pallas

        stub = types.ModuleType("jax.experimental.pallas.triton")

        def missing(name, _err=err):
            if name.startswith("__"):
                raise AttributeError(name)
            raise ImportError(f"Pallas Triton is unavailable on this platform ({_err}); "
                              f"jax.experimental.pallas.triton.{name} cannot be used") from _err

        stub.__getattr__ = missing
        sys.modules[stub.__name__] = pallas.triton = stub


_stub_pallas_triton()

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from atomfab_gym import (FabricationEnv, RewardTransition, RunSettings, StructureDesign, decode_action,
                         legal_actions, silicon_sites)
from atomfab_gym.agents.controllers import public_action
from atomfab_gym.agents.reference import ExposureAgent as _ExposureAgent, baseline as _baseline
from atomfab_gym.agents.tabular_agent import Agent as _Agent
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate, export_report, state_coverage
from atomfab_gym.evaluation.policy import _compare, _episode, summarize

BACKEND = "hybrid"

PRESETS = {
    "trimer": (StructureDesign("Bent trimer", 3, 2, target=(2, 3, 12), protected=(6,), sensitive=(4, 11)),
               RunSettings(2, 18, 32)),
    "hexagon": (StructureDesign("Six-site hexagon", 5, 4, target=(22, 23, 37, 38, 39, 40),
                                protected=(2, 3), sensitive=(16, 21)), RunSettings(4, 32, 55)),
    "islands": (StructureDesign("Two silicon islands", 3, 3, target=(4, 5, 24, 25),
                                protected=(8, 9), sensitive=(20, 21)), RunSettings(3, 20, 35, "stochastic")),
    "double_ring": (StructureDesign("Joined rings", 5, 4, target=(22, 23, 37, 38, 39, 40, 53, 54, 55, 56)),
                    RunSettings(5, 45, 80)),
    "periodic_trimer": (StructureDesign("Periodic trimer", 3, 2, target=(0, 1, 7),
                                        protected=(6,), sensitive=(3, 4)), RunSettings(2, 18, 32)),
    "four_dimers": (StructureDesign("Four separated dimers", 6, 6, target=(6, 18, 29, 41, 101, 102, 113, 114),
                                    protected=(31, 111), sensitive=(5, 78)), RunSettings(4, 40, 70, "stochastic")),
    "zigzag_wire": (StructureDesign("Periodic zigzag wire", 6, 3,
                                    target=(5, 6, 17, 18, 29, 30, 41, 42, 53, 54, 65, 66),
                                    protected=(20, 56), sensitive=(4, 40)), RunSettings(4, 50, 90)),
    "triple_ring": (StructureDesign("Three fused rings (phenalene)", 6, 5,
                                    target=(47, 48, 49, 50, 51, 67, 68, 69, 70, 71, 72, 88, 89),
                                    protected=(31, 91), sensitive=(27, 66)), RunSettings(5, 55, 100)),
    "ring_chain": (StructureDesign("Three rings in a row (anthracene)", 7, 4,
                                   target=(39, 40, 41, 42, 55, 56, 57, 58, 71, 72, 73, 74, 88, 89),
                                   protected=(37, 91), sensitive=(23, 59)), RunSettings(5, 60, 105)),
    "coronene_halo": (StructureDesign("Coronene halo (18-site loop)", 7, 6,
                                      target=(34, 35, 55, 56, 57, 60, 61, 62, 79, 80, 85, 86,
                                              104, 105, 106, 107, 108, 109),
                                      protected=(37, 112), sensitive=(31, 81)), RunSettings(6, 80, 140)),
}


def parse_task(token, default_settings):
    """'hexagon' -> preset; 'x.json' or 'x.json:3,24,40' -> saved drawing with default or explicit budgets."""
    if token in PRESETS:
        return PRESETS[token]
    path, _, budgets = token.partition(":")
    design = StructureDesign.load(Path(path))
    if not budgets:
        return design, default_settings
    d, a, e = (int(x) for x in budgets.split(","))
    return design, replace(default_settings, displacement=d, actions=a, exposure=e)


def make_env(design, settings, reward_fn=None, manual=None):
    """The only environment to train in: hybrid JAX MD with your reward callback."""
    if manual is None:
        manual = design.initial is not None
    return FabricationEnv(design=design, settings=settings, manual=manual, reward_fn=reward_fn, backend=BACKEND)

# ─── rewards ───────────────────────────────────────────────────────────────
WEIGHT = dict(distance=1., occupancy=.5, completion=6., geometry=.2, exposure=.08, action=.02, damage=4.)


def filled_edges(state):
    """Number of adjacent pairs of occupied target sites."""
    filled = state["si_at_site"].astype(bool) & state["target_si"][0].astype(bool)
    return int(filled[state["neighbors"][filled]].sum()) // 2


def sparse(t: RewardTransition):
    """+1 only on verified completion."""
    return float(t.info["success"])


def shaped(t: RewardTransition, w=WEIGHT):
    """distance_delta is after - before, so -delta rewards progress."""
    i = t.info
    return dict(distance=-w["distance"] * i["distance_delta"],
                occupancy=w["occupancy"] * i["occupancy_delta"],
                geometry=w["geometry"] * (filled_edges(t.current) - filled_edges(t.previous)),
                completion=w["completion"] * i["success"],
                exposure=-w["exposure"] * i["step_exposure"],
                action=-w["action"], damage=-w["damage"] * (i["event"] == "damage"))


def strain_aware(t: RewardTransition, w=WEIGHT, strain=.05):
    """Uses the MD observations: penalise the peak force on Si after a relaxed swap."""
    terms = shaped(t, w)
    if t.info["relaxation_fs"] > 0:
        si_atoms = t.current["atom_at_site"][t.current["si_at_site"].astype(bool)]
        terms["strain"] = -strain * float(np.linalg.norm(t.current["forces"][si_atoms], axis=1).max())
    return terms


def survival(t: RewardTransition):
    """Sparse completion plus potential-based shaping with the planner's success estimate."""
    def potential(obs):
        return config_value(survival_table(obs), silicon_sites(obs))

    after = 0. if t.terminated or t.truncated else potential(t.current)
    return dict(completion=float(t.info["success"]), potential=after - potential(t.previous))


EXPOSURE_PRICE = .08


def survival_exposure(t: RewardTransition, price=EXPOSURE_PRICE):
    """survival plus a price per exposure unit: the return is completion - price * exposure."""
    return dict(survival(t), exposure=-price * t.info["step_exposure"])


REWARDS = {"shaped": shaped, "sparse": sparse, "strain_aware": strain_aware, "survival": survival,
           "survival_exposure": survival_exposure}

# ─── features ──────────────────────────────────────────────────────────────
FEATURES = (
    "bias", "progress", "p_exchange", "p_unintended", "p_damage", "p_miss", "expected_progress",
    "dose", "dose_share", "dest_is_target", "origin_is_target", "edge_gain", "action_slack",
    "dose_slack", "risky_progress", "progress_per_unit", "completes", "origin_force",
    "risk_gain", "risk_score",
)
N_FEATURES = len(FEATURES)


@lru_cache(maxsize=32)
def _hops(neighbor_bytes, protected_bytes, n):
    """All-pairs hop counts on the editable graph (edges touching protected carbon removed)."""
    neighbors = np.frombuffer(neighbor_bytes, np.int32).reshape(n, 3)
    protected = np.frombuffer(protected_bytes, bool)
    origin, slot = np.where(neighbors >= 0)
    dest = neighbors[origin, slot]
    keep = ~(protected[origin] | protected[dest])
    graph = csr_matrix((np.ones(keep.sum()), (origin[keep], dest[keep])), shape=(n, n))
    hops = shortest_path(graph, directed=False, unweighted=True)
    hops[~np.isfinite(hops)] = n
    return hops


def hop_table(obs):
    neighbors = np.ascontiguousarray(obs["neighbors"], dtype=np.int32)
    protected = np.ascontiguousarray(obs["protected"].astype(bool))
    return _hops(neighbors.tobytes(), protected.tobytes(), len(neighbors))


def matching_distance(hops, sites, targets):
    cost = hops[np.ix_(sites, targets)]
    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].sum())


# ─── risk planner ──────────────────────────────────────────────────────────
@lru_cache(maxsize=32)
def _survival(neighbor_bytes, protected_bytes, rate_bytes, targets, n):
    """U[site, k]: highest probability that a lone Si at `site` reaches target k undamaged (no budgets)."""
    neighbors = np.frombuffer(neighbor_bytes, np.int32).reshape(n, 3)
    protected = np.frombuffer(protected_bytes, bool)
    rates = np.frombuffer(rate_bytes, np.float64).reshape(n, 3, 4)
    nb = np.maximum(neighbors, 0)
    valid = (neighbors >= 0) & ~protected[nb] & ~protected[:, None]
    alts = (valid.sum(axis=1, keepdims=True) - valid)[..., None]
    p_ex, p_un, p_miss = (rates[nb][..., c] for c in (0, 1, 3))
    stay = np.where(alts > 0, p_miss, p_miss + p_un)
    p_un = np.where(alts > 0, p_un, 0.)
    goal = (np.asarray(targets), np.arange(len(targets)))
    U = np.zeros((n, len(targets)))
    U[goal] = 1.
    for _ in range(5000):
        at = U[nb] * valid[..., None]
        stray = (at.sum(axis=1, keepdims=True) - at) / np.maximum(alts, 1)
        q = (p_ex[..., None] * at[:, :, None] + p_un[..., None] * stray[:, :, None]) / (1. - stay)[..., None]
        new = np.where(valid[:, :, None, None], q, 0.).max(axis=(1, 2))
        new[goal] = 1.
        change = np.abs(new - U).max()
        U = new
        if change < 1e-13:
            break
    return U


def survival_table(obs):
    neighbors = np.ascontiguousarray(obs["neighbors"], dtype=np.int32)
    protected = np.ascontiguousarray(obs["protected"].astype(bool))
    rates = np.ascontiguousarray(obs["site_rates"], dtype=np.float64)
    targets = tuple(int(t) for t in np.flatnonzero(obs["target_si"][0]))
    return _survival(neighbors.tobytes(), protected.tobytes(), rates.tobytes(), targets, len(neighbors))


def config_value(U, sites):
    """Estimated completion probability of a configuration: the best one-to-one assignment of Si to
    targets, each atom valued as if it were alone (blocking and budgets are ignored)."""
    cost = -np.log(np.maximum(U[np.asarray(sites, dtype=int)], 1e-12))
    rows, cols = linear_sum_assignment(cost)
    return float(np.exp(-cost[rows, cols].sum()))


_RISK_CACHE = [None, None]


def risk_scores(obs):
    """(legal, q, gain, v_now) from an exact one-step lookahead over the four outcomes of each command."""
    key = tuple(obs[k].tobytes() for k in ("si_at_site", "atom_at_site", "action_mask", "target_si", "site_rates"))
    if _RISK_CACHE[0] == key:
        return _RISK_CACHE[1]
    legal = np.flatnonzero(obs["action_mask"])
    U = survival_table(obs)
    sites = np.asarray(silicon_sites(obs), dtype=int)
    neighbors, rates = obs["neighbors"], obs["site_rates"]
    blocked = obs["si_at_site"].astype(bool) | obs["protected"].astype(bool)
    v_now = config_value(U, sites)
    moved = {}

    def value(slot, dest):
        if (slot, dest) not in moved:
            after = sites.copy()
            after[slot] = dest
            moved[slot, dest] = config_value(U, after)
        return moved[slot, dest]

    slot, direction, dose = legal // 9, legal % 9 // 3, legal % 3 + 1
    dest = neighbors[sites[slot], direction].astype(np.intp)
    v_dest, stray, has_other = np.zeros(len(legal)), np.zeros(len(legal)), np.zeros(len(legal), bool)
    pair = {}
    for i in range(len(legal)):
        s, d = int(slot[i]), int(dest[i])
        if (s, d) not in pair:
            others = [int(n) for n in neighbors[sites[s]] if n >= 0 and n != d and not blocked[n]]
            pair[s, d] = (value(s, d), float(np.mean([value(s, n) for n in others])) if others else 0.,
                          bool(others))
        v_dest[i], stray[i], has_other[i] = pair[s, d]
    p_ex, p_un, _, p_miss = rates[dest, dose - 1].astype(np.float64).T
    p_miss = np.where(has_other, p_miss, p_miss + p_un)
    p_un = np.where(has_other, p_un, 0.)
    q = (p_ex * v_dest + p_un * stray) / (1. - p_miss)
    gain = v_dest - v_now
    _RISK_CACHE[:] = key, (legal, q, gain, v_now)
    return _RISK_CACHE[1]


def risk_action(obs):
    """The command with the highest planned completion probability (ties: lower dose, lower id)."""
    legal, q, _, _ = risk_scores(obs)
    sites = np.asarray(silicon_sites(obs))
    d0 = matching_distance(hop_table(obs), sites, np.flatnonzero(obs["target_si"][0]))
    actions_left, dose_left = (float(x) for x in obs["budget"])
    if actions_left < 1.5 * d0 + 1 or dose_left < 2.5 * d0 + 1:
        return int(public_action("custom", obs, obs["action_mask"], None, "dose_aware"))
    return int(legal[np.lexsort((legal, legal % 3, -np.round(q, 9)))[0]])


def command_features(obs):
    """Return (legal command indices, array of shape (len(legal), N_FEATURES))."""
    legal = np.flatnonzero(obs["action_mask"])
    if not len(legal):
        return legal, np.zeros((0, N_FEATURES))
    neighbors, rates = obs["neighbors"], obs["site_rates"]
    target = obs["target_si"][0].astype(bool)
    occupied = obs["si_at_site"].astype(bool)
    filled = occupied & target
    targets = np.flatnonzero(target)
    sites = np.asarray(silicon_sites(obs))
    hops = hop_table(obs)
    d0 = matching_distance(hops, sites, targets)
    actions_left, dose_left = (float(x) for x in obs["budget"])
    to_go = max(d0, 1.)
    force = obs.get("forces")

    def gain(slot, dest):
        moved = sites.copy()
        moved[slot] = dest
        return d0 - matching_distance(hops, moved, targets)

    _, risk_q, risk_gain, v_now = risk_scores(obs)
    slot, direction, dose = legal // 9, legal % 9 // 3, legal % 3 + 1
    origin = sites[slot]
    dest = neighbors[origin, direction].astype(np.intp)
    progress, stray = np.zeros(len(legal)), np.zeros(len(legal))
    per_dest, pair = {}, {}
    for i in range(len(legal)):
        s, d = int(slot[i]), int(dest[i])
        if s not in per_dest:
            per_dest[s] = {int(n): gain(s, n) for n in neighbors[sites[s]]
                           if n >= 0 and not occupied[n] and not obs["protected"][n]}
        if (s, d) not in pair:
            others = [v for n, v in per_dest[s].items() if n != d]
            pair[s, d] = per_dest[s].get(d, 0.), (np.mean(others) if others else 0.)
        progress[i], stray[i] = pair[s, d]
    p_ex, p_un, p_dmg, p_miss = rates[dest, dose - 1].astype(np.float64).T
    expected = p_ex * progress + p_un * stray
    valid = neighbors >= 0
    filled_nb = filled[np.maximum(neighbors, 0)] & valid
    filled_dest = (filled_nb[dest] & (neighbors[dest] != origin[:, None])).sum(axis=1)
    filled_origin = filled_nb[origin].sum(axis=1)
    edge_gain = target[dest] * filled_dest - target[origin] * filled_origin
    f_origin = np.zeros(len(legal))
    if force is not None:
        per_slot = [min(float(np.linalg.norm(force[obs["atom_at_site"][o]])) / 50., 1.) for o in sites]
        f_origin = np.asarray(per_slot, dtype=np.float64)[slot]
    rows = np.empty((len(legal), N_FEATURES))
    for column, values in enumerate((
            1., progress, p_ex, p_un, p_dmg, p_miss, expected, dose / 3., dose / max(dose_left, 1.),
            target[dest].astype(np.float64), target[origin].astype(np.float64), edge_gain / 3.,
            min(actions_left / to_go, 4.) / 4., min(dose_left / to_go, 12.) / 12.,
            progress * p_dmg, expected / dose, (d0 - progress == 0).astype(np.float64), f_origin,
            risk_gain, risk_q - v_now)):
        rows[:, column] = values
    return legal, rows

# ─── agents ────────────────────────────────────────────────────────────────
def heuristic(obs, controller="dose_aware"):
    """A controller's choice: 'greedy', 'dose_aware', 'planner' (reference) or 'risk_planner' (risk_action)."""
    if controller == "risk_planner":
        return risk_action(obs)
    return public_action("custom", obs, obs["action_mask"], None, controller)


def planner_prior():
    """Linear weights on the command features that make Q equal the risk planner's score."""
    w = np.zeros(N_FEATURES)
    w[FEATURES.index("risk_score")] = 1.
    return w


class RiskPlanner:
    """The risk planner as a controller."""
    CHECKPOINT = ".json"

    def __call__(self, obs):
        return risk_action(obs)

    @classmethod
    def train(cls, env, **_):
        return cls()

    def save(self, path):
        Path(path).write_text(json.dumps(dict(format="risk-planner-v1")) + "\n")

    @classmethod
    def load(cls, path):
        if json.loads(Path(path).read_text())["format"] != "risk-planner-v1":
            raise ValueError("Expected a risk-planner-v1 checkpoint")
        return cls()


class QTable(_Agent):
    CHECKPOINT = ".json"

    @classmethod
    def train(cls, env, *, seed, steps, epsilon=.25, alpha=.2, gamma=.95, **_):
        agent = super().train(env, steps=steps, seed=seed, epsilon=epsilon, alpha=alpha, gamma=gamma)
        return cls(agent.q)


class ExposureOnly(_ExposureAgent):
    CHECKPOINT = ".json"

    @classmethod
    def train(cls, env, *, seed, steps, **_):
        agent = super().train(env, steps=steps, seed=seed)
        return cls(agent.reward_sum, agent.visits)


class GuidedQ:
    """Q-learning that starts from the heuristic and leaves it only on well-sampled evidence."""
    CHECKPOINT = ".json"
    VERSION = 2

    def __init__(self, q=None, n=None, prior=.5, controller="dose_aware", buckets=3, min_visits=3):
        self.q = {} if q is None else q
        self.n = {} if n is None else n
        self.prior, self.controller, self.buckets, self.min_visits = prior, controller, buckets, min_visits

    def state(self, obs):
        sites = ",".join(map(str, silicon_sites(obs)))
        return f"{sites}|{min(int(obs['budget'][1]) // 8, self.buckets - 1)}"

    def _row(self, obs, n_actions, teacher):
        key = self.state(obs)
        if key not in self.q:
            row = np.zeros(n_actions)
            row[teacher] = self.prior
            self.q[key], self.n[key] = row, np.zeros(n_actions, dtype=int)
        return key

    def _choose(self, key, legal, teacher):
        """The heuristic's command unless a command with enough visits has a higher value."""
        row, visits = self.q[key], self.n[key]
        if visits[teacher] < self.min_visits:
            return teacher
        trusted = legal[visits[legal] >= self.min_visits]
        return int(trusted[np.argmax(row[trusted])])

    def __call__(self, obs):
        teacher = int(heuristic(obs, self.controller))
        key = self.state(obs)
        if key not in self.q:
            return teacher
        return self._choose(key, np.flatnonzero(obs["action_mask"]), teacher)

    @classmethod
    def train(cls, env, *, seed, steps, epsilon=.3, guide=.3, alpha=.2, gamma=.95,
              prior=.5, controller="dose_aware", min_visits=3, **_):
        agent = cls(prior=prior, controller=controller, min_visits=min_visits)
        rng = np.random.default_rng(seed)
        n = env.action_space.n
        obs, _ = env.reset(seed=seed)
        teacher = int(heuristic(obs, controller))
        for _ in range(steps):
            key = agent._row(obs, n, teacher)
            row, legal = agent.q[key], np.flatnonzero(obs["action_mask"])
            roll = rng.random()
            if roll < epsilon:
                action = int(rng.choice(legal))
            elif roll < epsilon + guide:
                action = teacher
            else:
                action = agent._choose(key, legal, teacher)
            nxt, reward, terminated, truncated, _ = env.step(action)
            target = reward
            alive = not (terminated or truncated) and nxt["action_mask"].any()
            if alive:
                next_teacher = int(heuristic(nxt, controller))
                next_key = agent._row(nxt, n, next_teacher)
                target += gamma * agent.q[next_key][agent._choose(next_key, np.flatnonzero(nxt["action_mask"]),
                                                                  next_teacher)]
            row[action] += alpha * (target - row[action])
            agent.n[key][action] += 1
            if alive:
                obs, teacher = nxt, next_teacher
            else:
                obs = env.reset()[0]
                teacher = int(heuristic(obs, controller))
        return agent

    def save(self, path):
        data = dict(format="guided-q-v2", prior=self.prior, controller=self.controller, buckets=self.buckets,
                    min_visits=self.min_visits, q={k: v.tolist() for k, v in self.q.items()},
                    n={k: v.tolist() for k, v in self.n.items()})
        Path(path).write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data.pop("format") != "guided-q-v2":
            raise ValueError("Expected a guided-q-v2 checkpoint")
        return cls({k: np.asarray(v) for k, v in data.pop("q").items()},
                   {k: np.asarray(v, dtype=int) for k, v in data.pop("n").items()}, **data)


class FeatureQ:
    """Linear Q(s, a) = w · φ(s, a)."""
    CHECKPOINT = ".json"
    MULTI_TASK = True
    VERSION = 2
    PRIOR = {"expected_progress": 1., "progress_per_unit": 1., "p_damage": -3., "completes": .5}

    def __init__(self, weights=None):
        if weights is None:
            weights = np.zeros(N_FEATURES)
            for name, value in self.PRIOR.items():
                weights[FEATURES.index(name)] = value
        self.w = np.asarray(weights, dtype=float)

    def __call__(self, obs):
        legal, X = command_features(obs)
        return int(legal[np.argmax(X @ self.w)])

    @classmethod
    def train(cls, env, *, seed, steps, epsilon=.2, guide=.1, alpha=.02, gamma=.95,
              epsilon_final=.05, clip=10., controller="dose_aware", init=None, **_):
        """init: a trained FeatureQ to continue from (e.g. the checkpoint of the previous target)."""
        envs = list(env) if isinstance(env, (list, tuple)) else [env]
        agent, rng = cls(None if init is None else np.array(init.w)), np.random.default_rng(seed)
        obs = [e.reset(seed=seed + 1009 * i)[0] for i, e in enumerate(envs)]
        k = int(rng.integers(len(envs)))
        legal, X = command_features(obs[k])
        for step in range(steps):
            eps = epsilon + (epsilon_final - epsilon) * step / max(steps - 1, 1)
            q = X @ agent.w
            roll = rng.random()
            if roll < eps:
                i = int(rng.integers(len(legal)))
            elif roll < eps + guide:
                i = int(np.flatnonzero(legal == heuristic(obs[k], controller))[0])
            else:
                i = int(np.argmax(q))
            nxt, reward, terminated, truncated, _ = envs[k].step(int(legal[i]))
            done = terminated or truncated
            target = reward
            if not done:
                next_legal, next_X = command_features(nxt)
                if len(next_legal):
                    target += gamma * float((next_X @ agent.w).max())
            agent.w += alpha * float(np.clip(target - q[i], -clip, clip)) * X[i]
            if done:
                obs[k] = envs[k].reset()[0]
                k = int(rng.integers(len(envs)))
                legal, X = command_features(obs[k])
            else:
                obs[k], legal, X = nxt, next_legal, next_X
            if not len(legal):
                obs[k] = envs[k].reset()[0]
                legal, X = command_features(obs[k])
        return agent

    def describe(self):
        return dict(zip(FEATURES, np.round(self.w, 4).tolist()))

    def save(self, path):
        Path(path).write_text(json.dumps(dict(format="feature-q-v1", features=list(FEATURES),
                                              weights=self.w.tolist()), allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data["format"] != "feature-q-v1" or tuple(data["features"]) != FEATURES:
            raise ValueError("Expected a feature-q-v1 checkpoint with matching features")
        return cls(data["weights"])


class Bandit:
    """Simplest RL: a stateless ε-greedy multi-armed bandit."""
    CHECKPOINT = ".json"

    def __init__(self, value=None, count=None):
        self.value = None if value is None else np.asarray(value, dtype=float)
        self.count = None if count is None else np.asarray(count, dtype=int)

    def __call__(self, obs):
        legal = np.flatnonzero(obs["action_mask"])
        return int(legal[np.argmax(self.value[legal])])

    @classmethod
    def train(cls, env, *, seed, steps, epsilon=.2, **_):
        n = env.action_space.n
        agent, rng = cls(np.zeros(n), np.zeros(n, dtype=int)), np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed)
        for _ in range(steps):
            legal = np.flatnonzero(obs["action_mask"])
            action = int(rng.choice(legal)) if rng.random() < epsilon else agent(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            agent.count[action] += 1
            agent.value[action] += (reward - agent.value[action]) / agent.count[action]
            if terminated or truncated or not obs["action_mask"].any():
                obs, _ = env.reset()
        return agent

    def save(self, path):
        Path(path).write_text(json.dumps(dict(format="bandit-v1", value=self.value.tolist(),
                                              count=self.count.tolist()), allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data["format"] != "bandit-v1":
            raise ValueError("Expected a bandit-v1 checkpoint")
        return cls(data["value"], data["count"])


from gnn_agent import GraphQ  # noqa: E402  (GNN Double DQN; lives in gnn_agent.py, uses the features above)

AGENTS = {"qtable": QTable, "guided_q": GuidedQ, "feature_q": FeatureQ, "exposure": ExposureOnly,
          "bandit": Bandit, "graph_q": GraphQ, "risk_planner": RiskPlanner}

# ─── exact oracle (small targets) ───────────────────────────────────────────
def optimal_table(design, settings, controllers=("greedy", "dose_aware", "planner", "risk_planner"), starts=400):
    """Exact completion probabilities on the synthetic rate table, averaged over `starts` sampled starts."""
    with FabricationEnv(design=design, settings=settings, backend="fast") as env:
        first = []
        for seed in range(starts):
            obs, _ = env.reset(seed=seed)
            first.append(tuple(sorted(silicon_sites(obs))))
    nbr, prot, rates = obs["neighbors"], obs["protected"].astype(bool), obs["site_rates"].astype(float)
    n, k_si, n_act, n_dose = len(nbr), design.dopant_count, settings.actions, settings.exposure
    states = list(itertools.combinations([i for i in range(n) if not prot[i]], k_si))
    index = {s: i for i, s in enumerate(states)}
    goal = index[tuple(sorted(design.target))]
    src, dst, alt1, alt2, n_alt, dest_site, move_of = [], [], [], [], [], [], {}
    for i, s in enumerate(states):
        occupied = set(s)
        for origin in s:
            open_ = [int(j) for j in nbr[origin] if j >= 0 and not prot[j] and j not in occupied]
            for j in open_:
                to = lambda site: index[tuple(sorted((occupied - {origin}) | {site}))]
                alts = [to(t) for t in open_ if t != j]
                move_of[i, origin, list(nbr[origin]).index(j)] = len(src)
                src.append(i), dst.append(to(j)), n_alt.append(len(alts)), dest_site.append(j)
                alts += [i] * (2 - len(alts))
                alt1.append(alts[0]), alt2.append(alts[1])
    src, dst, alt1, alt2, n_alt = (np.array(a) for a in (src, dst, alt1, alt2, n_alt))
    law = rates[np.array(dest_site)]
    p_ex, p_un, p_miss = law[:, :, 0], law[:, :, 1].copy(), law[:, :, 3].copy()
    p_miss[n_alt == 0] += p_un[n_alt == 0]
    p_un[n_alt == 0] = 0.
    share = np.where(n_alt > 0, 1. / np.maximum(n_alt, 1), 0.)[:, None]

    def q_values(V):
        """Q[move, dose, exposure left] given V[state, exposure left] with one command fewer."""
        Q = np.zeros((len(src), 3, n_dose + 1))
        for level in range(3):
            v = V[:, :n_dose - level]
            stray = (v[alt1] + v[alt2] * (n_alt == 2)[:, None]) * share
            Q[:, level, level + 1:] = (p_ex[:, level, None] * v[dst] + p_un[:, level, None] * stray
                                       + p_miss[:, level, None] * v[src])
        return Q

    def solve(pick):
        V = np.zeros((len(states), n_dose + 1))
        V[goal] = 1.
        for _ in range(n_act):
            V = pick(q_values(V))
            V[goal] = 1.
        return float(V[[index[s] for s in first], n_dose].mean())

    def best(Q):
        V = np.zeros((len(states), n_dose + 1))
        np.maximum.at(V, src, Q.max(axis=1))
        return V

    result = {"optimal": solve(best)}
    target_row = np.isin(np.arange(n), design.target)[None].astype(np.int8)
    cap_of = np.minimum(np.arange(n_dose + 1), 3)
    for controller in controllers:
        policy = controller if callable(controller) else (lambda o, c=controller: heuristic(o, c))
        move, level = np.full((len(states), 4), -1), np.zeros((len(states), 4), int)
        for i, s in enumerate(states):
            legal = np.array([[j >= 0 and not prot[j] and j not in s for j in nbr[origin]] for origin in s])
            if i == goal or not legal.any():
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
                             budget=np.array([n_act, n_dose], np.int32))
                slot, direction, dose = decode_action(int(policy(state)))
                move[i, cap], level[i, cap] = move_of[i, s[slot], direction], dose - 1

        def follow(Q):
            V = np.zeros((len(states), n_dose + 1))
            for cap in (1, 2, 3):
                rows, cols = np.flatnonzero(move[:, cap] >= 0), np.flatnonzero(cap_of == cap)
                V[np.ix_(rows, cols)] = Q[move[rows, cap], level[rows, cap]][:, cols]
            return V

        result[controller if isinstance(controller, str) else getattr(controller, "__name__", "controller")] = solve(follow)
    return result


# ─── experiment ────────────────────────────────────────────────────────────
BASELINES = ("random", "greedy", "dose_aware")
PACKAGES = ("atomfab-gym", "numpy", "gymnasium", "scipy", "ase", "jax", "jax-md")


@dataclass
class Experiment:
    design: object
    settings: object
    fits: dict
    train_steps: int = 1536
    episodes: int = 16
    eval_seed: int = 845319
    learning: dict = field(default_factory=dict)
    baselines: tuple = BASELINES
    train_tasks: tuple = ()

    @property
    def manual(self):
        return self.design.initial is not None

    @property
    def primary(self):
        """Name of the submitted model: the first fit (see our_name)."""
        return next(iter(self.fits))

    def plan(self):
        return EvaluationPlan(self.design, self.settings, episodes=self.episodes, manual=False, backend=BACKEND)


def legal_policy(agent):
    def policy(obs):
        action = int(agent(obs))
        if action not in legal_actions(obs):
            raise ValueError("Select a joint command from the current action mask.")
        return action
    return policy


SURVIVAL_LEARNING = dict(controller="risk_planner", gamma=1., imitation_floor=.5, imitation_until=1., lr=3e-4)


def fit_learning(exp, reward_name):
    """The Agent.train options of one fit: the reward's defaults, then Experiment.learning."""
    return {**(SURVIVAL_LEARNING if reward_name == "survival" else {}), **exp.learning}


def train_one(exp, kind, reward_name, seed, init=None):
    objective, seen, stats = REWARDS[reward_name], set(), {"relaxed": 0}

    def record(t):
        if t.info["backend"] != "hybrid":
            raise ValueError("Train in the supplied hybrid JAX MD environment.")
        seen.add(silicon_sites(t.previous))
        stats["relaxed"] += int(t.info["relaxation_fs"] > 0)
        return objective(t)

    cls = AGENTS[kind]
    with ExitStack() as stack:
        env = stack.enter_context(make_env(exp.design, exp.settings, reward_fn=record, manual=exp.manual))
        if getattr(cls, "MULTI_TASK", False) and exp.train_tasks:
            env = [env] + [stack.enter_context(make_env(d, s, reward_fn=record)) for d, s in exp.train_tasks]
        extra = {} if init is None else {"init": init}
        if getattr(cls, "SELECTS_CHECKPOINT", False):
            tasks = [(exp.design, exp.settings, exp.manual)]
            if exp.train_tasks:
                tasks += [(d, s, None) for d, s in exp.train_tasks]
            extra["eval_envs"] = [stack.enter_context(make_env(d, s, reward_fn=sparse, manual=m))
                                  for d, s, m in tasks]
        agent = cls.train(env, seed=seed, steps=exp.train_steps, **fit_learning(exp, reward_name), **extra)
    return agent, seen, stats["relaxed"]


def fit_fingerprint(exp, kind, reward_name, seed, init_from=None):
    """Everything that determines a trained checkpoint; a cached one is reused only if this matches."""
    code = getattr(AGENTS[kind], "VERSION", None)
    return json.loads(json.dumps(dict(
        kind=kind, reward=reward_name, seed=seed, steps=exp.train_steps, learning=fit_learning(exp, reward_name),
        weights=WEIGHT, design=asdict(exp.design), settings=asdict(exp.settings), init_from=init_from,
        train_tasks=[dict(design=asdict(d), settings=asdict(s)) for d, s in exp.train_tasks],
        **({} if code is None else {"version": code})), default=str))


def train_or_load(exp, name, seed, ckpt_dir, init=None, init_from=None):
    """Train one fit and save it to ckpt_dir, or reload it if an identical fit was saved before."""
    kind, reward_name = exp.fits[name]
    ckpt_dir = Path(ckpt_dir)
    path, meta_path = ckpt_dir / checkpoint_name(name, kind), ckpt_dir / f"{name}-meta.json"
    fingerprint = fit_fingerprint(exp, kind, reward_name, seed, init_from)
    old = ckpt_dir / checkpoint_name("policy", kind), ckpt_dir / "policy-meta.json"
    if name == exp.primary and not path.exists() and all(f.exists() for f in old):
        shutil.copy(old[0], path), shutil.copy(old[1], meta_path)
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["fingerprint"] == fingerprint:
            return (AGENTS[kind].load(path), {tuple(v) for v in meta["visited"]}, meta["relaxed"], True)
    agent, visited, relaxed = train_one(exp, kind, reward_name, seed, init=init)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    agent.save(path)
    meta_path.write_text(json.dumps(dict(fingerprint=fingerprint, relaxed=relaxed,
                                         visited=sorted(map(list, visited))), indent=1))
    return agent, visited, relaxed, False


def _train_fit(exp, name, seed, ckpt_dir, init, init_from):
    """Train (or reload) one fit."""
    _close_envs()
    started = perf_counter()
    if ckpt_dir is None:
        kind, reward_name = exp.fits[name]
        agent, visited, relaxed = train_one(exp, kind, reward_name, seed, init=init)
        loaded = False
    else:
        agent, visited, relaxed, loaded = train_or_load(exp, name, seed, ckpt_dir, init, init_from)
    return agent, visited, relaxed, loaded, perf_counter() - started


def _limit_threads():
    """Worker start-up: one job per core, so keep XLA/BLAS from starting a thread pool per process."""
    import os
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")


def available_cpus():
    """CPUs this process may use: the cgroup quota of a JupyterHub/Docker container, else the affinity mask."""
    import os
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cpus = min(cpus, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return cpus


def available_memory_gb():
    """Memory this process may use: the container's cgroup limit, else the machine's total (None if unknown)."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            limit = Path(path).read_text().strip()
            if limit != "max" and int(limit) < 2 ** 60:
                return int(limit) / 2 ** 30
        except (OSError, ValueError):
            pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 2 ** 20
    except (OSError, ValueError):
        pass
    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("available", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                        ("page_available", ctypes.c_ulonglong), ("virtual_total", ctypes.c_ulonglong),
                        ("virtual_available", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]

        status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available / 2 ** 30
    return None


WORKER_GB = 1.2


def default_workers(reserve_gb=2.):
    """One worker per CPU, but no more than fit in memory (WORKER_GB each, reserve_gb left for the kernel)."""
    cpus, memory = available_cpus(), available_memory_gb()
    if memory is None:
        return cpus
    return max(1, min(cpus, int((memory - reserve_gb) / WORKER_GB)))


class _Pool:
    """Process pool fed from a priority queue; a job's callback may add more jobs."""

    def __init__(self, workers):
        self.workers, self.ready, self.count, self.errors = workers, [], 0, {}

    def add(self, priority, fn, args, done, label):
        heapq.heappush(self.ready, (priority, self.count, fn, args, done, label))
        self.count += 1

    def _finish(self, label, done, get):
        try:
            done(get())
        except Exception as err:  # noqa: BLE001
            self.errors[label] = err
            print(f"  FAILED  {label}: {type(err).__name__}: {err}", flush=True)

    def run(self):
        if self.workers == 1:
            while self.ready:
                _, _, fn, args, done, label = heapq.heappop(self.ready)
                self._finish(label, done, lambda: fn(*args))
        else:
            import multiprocessing
            from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

            with ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_limit_threads, max_tasks_per_child=40) as pool:
                running = {}
                while self.ready or running:
                    while self.ready and len(running) < self.workers:
                        _, _, fn, args, done, label = heapq.heappop(self.ready)
                        running[pool.submit(fn, *args)] = (label, done)
                    finished, _ = wait(running, return_when=FIRST_COMPLETED)
                    for future in finished:
                        label, done = running.pop(future)
                        self._finish(label, done, future.result)
        if self.errors:
            label, err = next(iter(self.errors.items()))
            raise RuntimeError(f"{len(self.errors)} job(s) failed ({', '.join(self.errors)}); first: {label}") from err


# ─── sharded evaluation (bit-identical to atomfab_gym's evaluate) ────────────
EVAL_CHUNK = 32
_ENVS = {}


def _close_envs(keep=0):
    while len(_ENVS) > keep:
        _ENVS.pop(next(iter(_ENVS))).close()


def _plan_env(plan):
    env = _ENVS.get(plan.digest)
    if env is None:
        _close_envs(keep=1)
        env = _ENVS[plan.digest] = FabricationEnv(plan.structure, plan.settings, si_slots=plan.si_slots,
                                                  manual=plan.manual, backend=plan.backend)
    return env


def episode_seeds(plan, seed):
    """The per-episode seeds evaluate() derives from the evaluation seed."""
    return [int(s.generate_state(1, dtype=np.uint64)[0])
            for s in np.random.SeedSequence(seed).spawn(plan.episodes)]


def _eval_chunk(plan, seed, name, agent, start, stop):
    """Episodes start..stop-1 of one controller, played exactly as evaluate() plays them."""
    env, seeds = _plan_env(plan), episode_seeds(plan, seed)
    return [_episode(env, plan, _baseline(name, seed=i) if agent is None else legal_policy(agent), seeds[i])
            for i in range(start, stop)]


def _report(plan, runs, seed, agent_description, training):
    """The report dict evaluate() returns, from runs gathered by _eval_chunk."""
    from scipy.sparse.csgraph import connected_components
    from atomfab_gym.simulation.training_transitions import FABRICATION_RATES, SENSITIVE_RATES, STOCHASTIC

    primary = next(iter(runs))
    first = runs[primary]
    for name, episodes in runs.items():
        if [e["initial"] for e in episodes] != [e["initial"] for e in first]:
            raise RuntimeError("Controllers received different starting configurations")
    with FabricationEnv(plan.structure, plan.settings, si_slots=plan.si_slots, manual=plan.manual,
                        backend="fast") as env:
        sites = list(plan.structure.target)
        graph = env.lattice.topology[sites][:, sites]
    groups, labels = connected_components(graph, directed=False)
    try:
        package_version = version("atomfab-gym")
    except Exception:  # noqa: BLE001
        package_version = None
    return dict(format="atomfab-evaluation-v1", package_version=package_version, numpy_version=np.__version__,
                declaration=plan.document(), declaration_sha256=plan.digest,
                target_geometry=dict(silicon_count=len(sites), adjacent_si_pairs=graph.nnz // 2,
                                     connected_si_groups=groups, largest_si_group=int(np.bincount(labels).max())),
                evaluation_seed=seed, agent_description=agent_description,
                training=json.loads(json.dumps(training, allow_nan=False)),
                simulator=("synthetic exchanges with JAX MD relaxation" if plan.backend == "hybrid"
                           else "fast synthetic site exchanges"), timing_model=None,
                exposure_unit="synthetic exposure unit", distance_unit="editable graph hop",
                ordinary_rates=asdict(FABRICATION_RATES if plan.settings.scenario == "fabrication" else STOCHASTIC),
                sensitive_rates=asdict(SENSITIVE_RATES), baseline_policy_seeds=list(range(plan.episodes)), runs=runs,
                summaries={name: summarize(rows) for name, rows in runs.items()},
                comparisons={name: _compare(first, runs[name]) for name in runs if name != primary})


# ─── scheduler: train and evaluate many (seed, target) items on one pool ─────
@dataclass(eq=False)
class Item:
    """One training seed on one target: train every fit of exp, then (optionally) evaluate them."""
    exp: object
    seed: int
    name: str
    ckpt_dir: object = None
    init: dict = field(default_factory=dict)
    init_from: str = None
    carry: object = None
    evaluate: bool = True
    order: tuple = ()
    label: str = ""
    extra: dict = field(default_factory=dict)


def _multi(exp, name):
    return getattr(AGENTS[exp.fits[name][0]], "MULTI_TASK", False)


def run_items(items, workers=None, on_done=None):
    """Train and evaluate every item on one process pool, as soon as each job's inputs are ready."""
    workers = workers or default_workers()
    pool, results = _Pool(workers), {}
    state = {it: dict(fits={}, runs={}, chunks=0) for it in items}
    dependents, shared = {}, {}
    spans = lambda n: [(a, min(a + EVAL_CHUNK, n)) for a in range(0, n, EVAL_CHUNK)]

    def add_fit(it, name, init, init_from):
        rank = 0 if it.exp.fits[name][0] == "graph_q" else 1 if _multi(it.exp, name) else 2
        pool.add((rank, *it.order), _train_fit, (it.exp, name, it.seed, it.ckpt_dir, init, init_from),
                 lambda result: fit_done(it, name, result), f"{it.label}fit {name}")

    def fit_done(it, name, result):
        st = state[it]
        st["fits"][name] = result
        agent, _, relaxed, loaded, seconds = result
        kind, reward_name = it.exp.fits[name]
        source = it.carry.name if it.carry is not None and _multi(it.exp, name) else (
            it.init_from if it.init.get(name) is not None else None)
        print(f"  {it.label}{'loaded ' if loaded else 'trained'} {name:<18} {kind + '/' + reward_name:<20} "
              f"JAX MD swaps {relaxed:>5} · {seconds:.1f} s" + (f"  (continued from {source})" if source else ""),
              flush=True)
        for dep in dependents.pop((it, name), []):
            add_fit(dep, name, agent, it.name)
        if len(st["fits"]) < len(it.exp.fits):
            return
        if not it.evaluate:
            return finish(it)
        plan = it.exp.plan()
        for fit in it.exp.fits:
            for a, b in spans(plan.episodes):
                st["chunks"] += 1
                pool.add((3, *it.order), _eval_chunk, (plan, it.exp.eval_seed, fit, st["fits"][fit][0], a, b),
                         lambda rows, fit=fit, a=a: chunk_done(it, fit, a, rows), f"{it.label}evaluate {fit} {a}")

    def chunk_done(it, name, start, rows):
        state[it]["runs"].setdefault(name, {})[start] = rows
        state[it]["chunks"] -= 1
        maybe_finish(it)

    def shared_done(key, start, rows):
        group = shared[key]
        group["runs"][start] = rows
        if len(group["runs"]) == group["total"]:
            for it in group["items"]:
                maybe_finish(it)

    def maybe_finish(it):
        st = state[it]
        if it in results or len(st["fits"]) < len(it.exp.fits) or st["chunks"]:
            return
        if any(len(shared[k]["runs"]) < shared[k]["total"] for k in st["shared"]):
            return
        finish(it)

    def finish(it):
        st = state[it]
        fits = {n: st["fits"][n] for n in it.exp.fits}
        agents = {n: r[0] for n, r in fits.items()}
        visited = {n: r[1] for n, r in fits.items()}
        relaxed = {n: r[2] for n, r in fits.items()}
        report = None
        if it.evaluate:
            join = lambda parts: [row for _, rows in sorted(parts.items()) for row in rows]
            runs = {n: join(st["runs"][n]) for n in it.exp.fits}
            for key in st["shared"]:
                runs[key[2]] = join(shared[key]["runs"])
            report = _report(it.exp.plan(), runs, it.exp.eval_seed,
                             "{} trained on {}".format(*it.exp.fits[it.exp.primary]),
                             training_record(it.exp, it.seed, relaxed))
            report["coverage"] = {n: state_coverage(report["runs"][n], seen) for n, seen in visited.items()}
        results[it] = dict(agents=agents, visited=visited, relaxed=relaxed, report=report)
        st["runs"].clear()
        if on_done:
            on_done(it, results[it])

    for it in items:
        state[it]["shared"] = []
        if not it.evaluate:
            continue
        plan = it.exp.plan()
        for name in it.exp.baselines:
            key = (plan.digest, it.exp.eval_seed, name)
            if key not in shared:
                shared[key] = dict(runs={}, items=[], total=len(spans(plan.episodes)))
                for a, b in spans(plan.episodes):
                    pool.add((4, *it.order), _eval_chunk, (plan, it.exp.eval_seed, name, None, a, b),
                             lambda rows, key=key, a=a: shared_done(key, a, rows), f"{it.label}evaluate {name} {a}")
            shared[key]["items"].append(it)
            state[it]["shared"].append(key)
    for it in items:
        for name in it.exp.fits:
            if _multi(it.exp, name) and it.carry is not None:
                dependents.setdefault((it.carry, name), []).append(it)
            else:
                init = it.init.get(name) if _multi(it.exp, name) else None
                add_fit(it, name, init, it.init_from if init is not None else None)

    print(f"  {len(items)} item(s) on {workers} worker processes ...", flush=True)
    started = perf_counter()
    pool.run()
    print(f"  all {pool.count} jobs done in {perf_counter() - started:.1f} s", flush=True)
    return results


def train_all(exp, seed, ckpt_dir=None, init=None, init_from=None, workers=None):
    """Train every fit (no evaluation) in parallel and return (agents, visited, relaxed) in fits order."""
    item = Item(exp, seed, exp.design.name, ckpt_dir, init=dict(init or {}), init_from=init_from, evaluate=False)
    r = run_items([item], min(len(exp.fits), workers or default_workers()))[item]
    return ({n: r["agents"][n] for n in exp.fits}, {n: r["visited"][n] for n in exp.fits},
            {n: r["relaxed"][n] for n in exp.fits})


def training_record(exp, seed, relaxed=None):
    return dict(backend=BACKEND, seed=seed, steps=exp.train_steps, learning=exp.learning, weights=WEIGHT,
                fit_learning={k: fit_learning(exp, r) for k, (_, r) in exp.fits.items()},
                fits={k: list(v) for k, v in exp.fits.items()}, manual_start=exp.manual,
                initial=exp.design.initial, relaxed_swaps=relaxed or {},
                train_tasks=[dict(design=asdict(d), settings=asdict(s)) for d, s in exp.train_tasks])


def named(report, name):
    """atomfab-gym's evaluate() files the controller under test as "policy"; file it under its own name."""
    for part in ("runs", "summaries"):
        report[part] = {name if k == "policy" else k: v for k, v in report[part].items()}
    return report


def run_evaluation(exp, agents, seed, baselines=None, relaxed=None):
    policies = {name: legal_policy(agent) for name, agent in agents.items()}
    primary = policies.pop(exp.primary)
    return named(evaluate(exp.plan(), primary, comparators=policies, seed=exp.eval_seed,
                          baselines=exp.baselines if baselines is None else baselines,
                          agent_description="{} trained on {}".format(*exp.fits[exp.primary]),
                          training=training_record(exp, seed, relaxed)), exp.primary)


def evaluate_generalization(exp, agents, tasks, baselines=("greedy", "dose_aware")):
    """Evaluate multi-task agents on other targets (zero-shot unless in train_tasks)."""
    general = {n: legal_policy(a) for n, a in agents.items() if getattr(type(a), "MULTI_TASK", False)}
    if not general:
        return {}
    trained_on = {exp.design.name} | {d.name for d, _ in exp.train_tasks}
    reports = {}
    for design, settings in tasks:
        names = list(general)
        plan = EvaluationPlan(design, settings, episodes=exp.episodes, backend=BACKEND)
        rep = named(evaluate(plan, general[names[0]], comparators={n: general[n] for n in names[1:]},
                             seed=exp.eval_seed, baselines=baselines, agent_description=names[0],
                             training=training_record(exp, None)), names[0])
        rep["primary_name"], rep["held_out"] = names[0], design.name not in trained_on
        reports[design.name] = rep
    return reports


def our_name(primary):
    """Name of the submitted model in every report, table, CSV and checkpoint file: "ours_<agent>_<reward>",
    e.g. ours_graph_q_survival for primary = ("graph_q", "survival")."""
    return "ours_{}_{}".format(*primary)


def summary_rows(report):
    """One row per controller, the submitted model first."""
    rows = []
    for name, s in report["summaries"].items():
        mean = lambda key: (s.get(key) or {}).get("mean")
        rows.append({"controller": name, "exact": s.get("completion_rate"), "accuracy_pct": mean("accuracy_pct"),
                     "damage_rate": s.get("damage_rate"), "exposure": mean("exposure"), "actions": mean("actions")})
    return rows


def checkpoint_name(name, kind):
    return f"{name}-agent{AGENTS[kind].CHECKPOINT}"


def load_agents(directory):
    config = json.loads((Path(directory) / "training.json").read_text())
    return {name: AGENTS[kind].load(Path(directory) / checkpoint_name(name, kind))
            for name, (kind, _) in config["fits"].items()}


def verify(directory):
    """Reload the checkpoints and replay the saved plan; every frame must match the report."""
    directory = Path(directory)
    saved = json.loads((directory / "report.json").read_text())
    plan = EvaluationPlan.load(directory / "evaluation-plan.json")
    if plan.backend != "hybrid" or saved["training"]["backend"] != plan.backend:
        raise ValueError("Hackathon training and evaluation require hybrid JAX MD")
    assert plan.digest == saved["declaration_sha256"]
    policies = {name: legal_policy(agent) for name, agent in load_agents(directory).items()}
    first = next(iter(saved["training"]["fits"]))
    replay = named(evaluate(plan, policies.pop(first), comparators=policies, seed=saved["evaluation_seed"]), first)
    for name, episodes in replay["runs"].items():
        for actual, expected in zip(episodes, saved["runs"][name], strict=True):
            assert actual["metrics"]["valid"] == expected["metrics"]["valid"], name
            assert actual["episode_seed"] == expected["episode_seed"] and actual["frames"] == expected["frames"], name
    print("Verified", len(replay["runs"]) * plan.episodes, "learned trajectories in", directory)

# ─── pipeline (what the notebook calls) ───────────────────────────────────
def slug(name):
    return name.replace(" ", "_").lower()


def setup_experiment(preset="trimer", target_json=None, budgets=None, primary=("guided_q", "shaped"),
                     compare=(), steps=1536, episodes=16, eval_seed=845319, planner=False, learning=None,
                     train_targets=(), eval_targets=(), run_name=None, runs_dir="runs", quiet=False):
    """Build the Experiment, the held-out tasks and the output folder from the notebook config."""
    from datetime import datetime

    design, settings = PRESETS[preset]
    if target_json:
        design = StructureDesign.load(Path(target_json))
    settings = replace(settings, **(budgets or {}))
    fits = {our_name(primary): tuple(primary), **{f"{k}_{r}": (k, r) for k, r in compare}}
    exp = Experiment(design, settings, fits=fits, train_steps=steps, episodes=episodes, eval_seed=eval_seed,
                     learning=dict(learning or {}), baselines=BASELINES + (("planner",) if planner else ()),
                     train_tasks=tuple(parse_task(t, settings) for t in train_targets))
    eval_tasks = [parse_task(t, settings) for t in eval_targets]
    out = Path(runs_dir) / (run_name or f"{datetime.now():%Y%m%d-%H%M%S}-{slug(design.name)}")
    out.mkdir(parents=True, exist_ok=True)
    if not quiet:
        print(f"{design.name} · {design.dopant_count} Si · {design.nx}x{design.ny} cells · {settings}")
        print("fits:", fits)
        print("output ->", out.resolve())
    return exp, eval_tasks, out


def train_and_evaluate(exp, seed, ckpt_dir=None, init=None, init_from=None, workers=None):
    """Train (or reload from ckpt_dir) every fit, run the paired evaluation and attach state coverage."""
    started = perf_counter()
    item = Item(exp, seed, exp.design.name, ckpt_dir, init=dict(init or {}), init_from=init_from)
    result = run_items([item], workers)[item]
    print(f"done in {perf_counter() - started:.1f} s")
    return {n: result["agents"][n] for n in exp.fits}, result["report"]


TABLE_FORMAT = {"exact": "{:.0%}", "accuracy_pct": "{:.1f}", "damage_rate": "{:.2f}", "exposure": "{:.2f}",
                "actions": "{:.2f}", "unseen_states": "{:.1%}"}


def results_table(report, out, seed):
    """Write summary.json and return a styled per-controller DataFrame."""
    import pandas as pd

    rows = summary_rows(report)
    (Path(out) / "summary.json").write_text(json.dumps({seed: rows}, indent=2))
    df = pd.DataFrame(rows).set_index("controller")
    df["unseen_states"] = pd.Series({k: v["unseen_fraction"] for k, v in report["coverage"].items()})
    print(f"{report['simulator']} · {len(next(iter(report['runs'].values())))} paired trials"
          f" · eval seed {report['evaluation_seed']}")
    return df.style.format(TABLE_FORMAT, na_rep="—")


def show_replay(report, out, height=800):
    """Export report.html and return an inline IFrame of it."""
    import os
    from IPython.display import IFrame

    export_report(report, out)
    print("Offline replay:", (Path(out) / "report.html").resolve())
    return IFrame(src=os.path.relpath(Path(out) / "report.html"), width="100%", height=height)


def run_generalization(exp, agents, eval_tasks, out, planner=False):
    """Evaluate multi-task agents on held-out targets, export a replay and table per target."""
    if not eval_tasks:
        print("No EVAL_TARGETS set; skipping.")
        return {}
    import pandas as pd
    from IPython.display import display

    general = evaluate_generalization(exp, agents, eval_tasks,
                                      baselines=("greedy", "dose_aware") + (("planner",) if planner else ()))
    for name, rep in general.items():
        folder = Path(out) / "generalization" / slug(name)
        export_report(rep, folder)
        print(f"\n=== {name} ({'held out' if rep['held_out'] else 'seen'}) · first row: '{rep['primary_name']}'"
              f" -> {(folder / 'report.html').resolve()}")
        display(pd.DataFrame(summary_rows(rep)).set_index("controller"))
    (Path(out) / "generalization.json").write_text(json.dumps(
        {n: dict(held_out=r["held_out"], rows=summary_rows(r)) for n, r in general.items()}, indent=2))
    return general


def seed_summary(overall, episodes=None):
    """Exact-completion rate per (target, controller) across training seeds: mean, std, min, max."""
    stats = overall.groupby(level=["target", "controller"])["exact"].agg(["mean", "std", "min", "max"])
    if episodes:
        stats["se_eval"] = np.sqrt(stats["mean"] * (1 - stats["mean"]) / episodes)
    return stats


STEPS_REFERENCE_SI = 6


def scaled_steps(steps, design):
    """Training commands for a target, proportional to its silicon count above STEPS_REFERENCE_SI."""
    return int(round(steps * max(1., design.dopant_count / STEPS_REFERENCE_SI)))


def run_all_targets(targets=None, *, primary=("guided_q", "shaped"), compare=(), budgets=None, steps=1536,
                    episodes=16, eval_seed=845319, planner=False, learning=None, train_targets=(), seed=17,
                    carry_over=True, run_name="all_targets", make_zip=False, runs_dir="runs", workers=None,
                    scale_steps=False):
    """Train and evaluate every target for every training seed on one process pool."""
    import pandas as pd
    from IPython.display import display

    seeds = [seed] if isinstance(seed, (int, np.integer)) else list(seed)
    targets = list(PRESETS) if targets is None else list(targets)
    root = Path(runs_dir) / run_name
    items = []
    for s_i, s in enumerate(seeds):
        folder = run_name if len(seeds) == 1 else f"{run_name}/seed{s}"
        last = {}
        for t_i, target in enumerate(targets):
            n_steps = scaled_steps(steps, PRESETS[target][0]) if scale_steps else steps
            exp, _, out = setup_experiment(target, None, budgets, primary, compare, steps=n_steps, episodes=episodes,
                                           eval_seed=eval_seed, planner=planner, learning=learning,
                                           train_targets=train_targets, run_name=f"{folder}/{target}",
                                           runs_dir=runs_dir, quiet=True)
            prev = last.get(exp.settings.scenario) if carry_over else None
            stamp = dict(fits={n: fit_fingerprint(exp, k, r, s, prev.name if prev and _multi(exp, n) else None)
                               for n, (k, r) in exp.fits.items()},
                         episodes=episodes, eval_seed=eval_seed, baselines=list(exp.baselines))
            stamp = json.loads(json.dumps(stamp, default=str))
            summary_path = out / "summary.json"
            done = summary_path.exists() and json.loads(summary_path.read_text()).get("stamp") == stamp
            item = Item(exp, s, target, out / "checkpoints", carry=prev, evaluate=not done, order=(s_i, t_i),
                        label=(f"[{target}] " if len(seeds) == 1 else f"[seed {s} · {target}] "),
                        extra=dict(out=out, stamp=stamp, summary=summary_path))
            items.append(item)
            last[exp.settings.scenario] = item
    print(f"{len(targets)} targets x {len(seeds)} seed(s) · fits: {list(items[0].exp.fits)} -> {root.resolve()}")
    for it in items:
        if not it.evaluate:
            print(f"  {it.label}already done; reusing {it.extra['summary'].resolve()}")

    tables = {}

    def on_done(it, result):
        out, report = it.extra["out"], result["report"]
        if report is None:
            rows = json.loads(it.extra["summary"].read_text())["rows"]
        else:
            export_report(report, out)
            rows = summary_rows(report)
            for row in rows:
                row["unseen_states"] = (report["coverage"].get(row["controller"]) or {}).get("unseen_fraction")
            if make_zip:
                build_submission(it.exp, report, result["agents"], out)
            it.extra["summary"].write_text(json.dumps(dict(stamp=it.extra["stamp"], rows=rows), indent=2))
        table = pd.DataFrame(rows).set_index("controller")
        tables[it] = table
        if report is not None:
            print(f"\n══ {it.label}{it.exp.design.name} · replay: {(out / 'report.html').resolve()}")
            display(table.style.format(TABLE_FORMAT, na_rep="—"))

    run_items(items, workers, on_done)

    frames = {}
    for s in seeds:
        mine = [it for it in items if it.seed == s]
        frames[s] = pd.concat([tables[it].assign(target=it.name).reset_index().set_index(["target", "controller"])
                               for it in mine])
        if len(seeds) > 1:
            frames[s].to_csv(root / f"seed{s}" / "all_targets.csv")
    overall = frames[seeds[0]] if len(seeds) == 1 else pd.concat(frames, names=["seed"])
    overall.to_csv(root / "all_targets.csv")
    if len(seeds) > 1:
        seed_summary(overall, episodes).to_csv(root / "all_seeds_summary.csv")
    print("\nAll targets ->", (root / "all_targets.csv").resolve())
    return overall


POLICY_SCRIPT = """\"\"\"Reload the checkpoints and verify they reproduce the recorded trajectories.

Run from this folder with atomfab-gym installed:  python fabrication_policy.py
\"\"\"
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fablib import load_agents, verify  # noqa: E402

loaded = load_agents(HERE)

if __name__ == "__main__":
    verify(HERE)
"""


def build_submission(exp, report, agents, out, writeup="WRITEUP.md"):
    """Save checkpoints, plan, training.json, this file and fabrication_policy.py; verify; zip."""
    out = Path(out)
    folder = out / "submission"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    exp.design.save(folder / "target.json")
    exp.plan().save(folder / "evaluation-plan.json")
    export_report(report, folder)
    config = dict(**report["training"], settings=asdict(exp.settings), evaluation_seed=report["evaluation_seed"],
                  evaluation_digest=exp.plan().digest, evaluation_episodes=exp.episodes,
                  python=sys.version.split()[0], versions={p: version(p) for p in PACKAGES})
    (folder / "training.json").write_text(json.dumps(config, indent=2))
    for name, agent in agents.items():
        agent.save(folder / checkpoint_name(name, exp.fits[name][0]))
    for module in ("fablib.py", "gnn_agent.py"):
        shutil.copy(Path(__file__).with_name(module), folder / module)
    (folder / "fabrication_policy.py").write_text(POLICY_SCRIPT)
    if writeup and Path(writeup).exists():
        shutil.copy(writeup, folder / "WRITEUP.md")
    verify(folder)
    bundle = out / "fabrication.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for f in sorted(folder.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                archive.write(f, f.relative_to(folder))
    print("Submission:", bundle.resolve())
    return bundle


def list_outputs(out):
    out = Path(out)
    print("\nFiles in", out.resolve())
    for f in sorted(out.rglob("*")):
        if f.is_file() and "submission" not in f.parts:
            print(f"  {f.relative_to(out)}  ({f.stat().st_size / 1024:.0f} KB)")
