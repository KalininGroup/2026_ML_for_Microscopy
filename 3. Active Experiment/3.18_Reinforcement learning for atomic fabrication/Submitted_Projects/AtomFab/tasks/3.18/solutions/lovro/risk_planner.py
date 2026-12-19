"""Risk-aware expectimax planner for AtomFab (challenge 3.18).

Decision rule (one beam command): minimise the expected cost to completion
    Q(a) = [dose + w_a + p_term(a) F + p_ex V(after exchange) + p_slip E V(after slip)] / (1 - p_miss)
where V(config) = min-cost assignment of silicon atoms to target sites, with each hop into a site s
costing  min_d (d + w_a + p_term(s, d) F) / p_ex(s, d)  (the expected exposure and risk of one successful hop).
p_term = damage probability from the observation's rate table + the learned probability that the hybrid MD check
rejects the swap (estimated from training transitions, by the number of Si neighbours the moved atom would have).
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from atomfab_gym import decode_action, encode_action, legal_actions, silicon_sites


@dataclass
class RiskPlanner:
    F: float = 80.0              # cost of a failed build (damage or rejected swap), in exposure units
    blocking: bool = False       # path costs avoid sites held by the other silicon atoms
    depth: int = 1               # expectimax plies before the assignment heuristic
    P_block: float = 8.0         # extra cost when every path is blocked (a blocker must move first)
    w_a: float = 0.3             # cost of one beam command, in exposure units
    md_fail: list = field(default_factory=lambda: [[0, 0] for _ in range(4)])   # [rejections, attempts] by #Si neighbours
    _cache: dict = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------------- learned MD rejection
    def p_md(self, n_si):
        r, n = self.md_fail[min(n_si, 3)]
        return (r + 0.5) / (n + 20.0)            # shrunk towards ~2.5 % with few observations

    @staticmethod
    def si_neighbours(obs, site, exclude):
        nb = obs["neighbors"][site]
        return int(sum(1 for s in nb if s >= 0 and s != exclude and obs["si_at_site"][s]))

    # ---------------------------------------------------------------- static path costs
    def _hop_costs(self, obs):
        rates = obs["site_rates"]                                    # (N, 3 doses, [ex, slip, dmg, miss])
        dose = np.arange(1, 4)[None, :]
        pt = rates[:, :, 2] + self.p_md(0)
        cost = (dose + self.w_a + pt * self.F) / np.maximum(rates[:, :, 0], 1e-6)
        return cost.min(axis=1)

    def _dist(self, obs):
        key = (obs["neighbors"].tobytes(), obs["protected"].tobytes(), obs["site_rates"].tobytes(), obs["target_si"].tobytes(),
               json.dumps(self.md_fail), self.F, self.w_a)   # path costs depend on the learned MD rejection rates
        if key in self._cache:
            return self._cache[key]
        nbr = obs["neighbors"]; prot = obs["protected"].astype(bool)
        hop = self._hop_costs(obs)
        o, d = np.nonzero(nbr >= 0); dst = nbr[o, d]
        ok = ~(prot[o] | prot[dst])
        g = csr_matrix((hop[dst[ok]], (o[ok], dst[ok])), shape=(len(nbr), len(nbr)))
        targets = np.flatnonzero(obs["target_si"][0])
        D = dijkstra(g, directed=True)[:, targets]                  # cost from every site to every target
        self._cache = {key: D}
        return D

    def _graph(self, obs):
        nbr = obs["neighbors"]; prot = obs["protected"].astype(bool)
        hop = self._hop_costs(obs)
        o, d = np.nonzero(nbr >= 0); dst = nbr[o, d]
        ok = ~(prot[o] | prot[dst])
        return o[ok], dst[ok], hop[dst[ok]], len(nbr)

    def value(self, D, sites, obs=None):
        sites = np.asarray(sites)
        if not self.blocking or obs is None:
            M = D[sites]
            r, c = linear_sum_assignment(np.minimum(M, 1e6))
            return float(M[r, c].sum())
        o, dst, w, n = self._g
        targets = self._targets
        M = np.empty((len(sites), len(targets)))
        for i, s in enumerate(sites):
            others = np.zeros(n, bool); others[np.delete(sites, i)] = True
            keep = ~(others[o] | others[dst])
            g = csr_matrix((w[keep], (o[keep], dst[keep])), shape=(n, n))
            db = dijkstra(g, directed=True, indices=int(s))[targets]
            M[i] = np.minimum(db, D[s] + self.P_block)
        r, c = linear_sum_assignment(np.minimum(M, 1e6))
        return float(M[r, c].sum())

    def _value_free(self, D, sites):
        M = D[np.asarray(sites)]
        r, c = linear_sum_assignment(np.minimum(M, 1e6))
        return float(M[r, c].sum())

    # ---------------------------------------------------------------- policy
    def _q(self, obs, D, sites, depth):
        """Expected cost-to-go of every legal command from the configuration `sites` (dict action-key -> Q)."""
        rates = obs["site_rates"]; nbr = obs["neighbors"]; prot = obs["protected"].astype(bool)
        occ = set(int(x) for x in sites)
        if self._is_target(sites):
            return {}
        n_slot = len(sites)
        V = (lambda c: self.value(D, c, obs)) if depth <= 1 else (lambda c: self._v(obs, D, c, depth - 1))
        out = {}
        v_now = None
        for slot in range(n_slot):
            origin = int(sites[slot])
            free = [int(t) for t in nbr[origin] if t >= 0 and not prot[t] and t not in occ and not prot[origin]]
            for dest in free:
                moved = sites.copy(); moved[slot] = dest
                v_ex = V(moved)
                alts = [t for t in free if t != dest]
                v_slip = float(np.mean([V(np.where(np.arange(n_slot) == slot, t, sites)) for t in alts])) if alts else 0.0
                n_si = sum(1 for t in nbr[dest] if t >= 0 and t != origin and t in occ)
                p_md = self.p_md(n_si)
                for dose in (1, 2, 3):
                    ex, slip, dmg, miss = rates[dest, dose - 1]
                    if not alts:
                        miss, slip = miss + slip, 0.0
                    pt = dmg + (ex + slip) * p_md
                    out[(slot, dest, dose)] = (dose + self.w_a + pt * self.F + ex * (1 - p_md) * v_ex
                                               + slip * (1 - p_md) * v_slip) / max(1 - miss, 1e-6)
        return out

    def _is_target(self, sites):
        return set(int(x) for x in sites) == set(int(x) for x in self._targets)

    def _v(self, obs, D, sites, depth):
        key = (tuple(sorted(int(x) for x in sites)), depth)
        if key in self._vmemo:
            return self._vmemo[key]
        if self._is_target(sites):
            v = 0.0
        else:
            q = self._q(obs, D, np.asarray(sites), depth)
            v = min(q.values()) if q else self.value(D, sites, obs) + self.F
        self._vmemo[key] = v
        return v

    def __call__(self, obs):
        legal = legal_actions(obs)
        D = self._dist(obs)
        self._g = self._graph(obs); self._targets = np.flatnonzero(obs['target_si'][0])
        self._vmemo = {}
        sites = np.asarray(silicon_sites(obs), int)
        budget_dose = int(obs["budget"][1])
        q = self._q(obs, D, sites, self.depth)
        best, best_q = None, np.inf
        for a in legal:
            slot, direction, dose = decode_action(int(a))
            dest = int(obs["neighbors"][sites[slot], direction])
            v = q.get((slot, dest, dose), np.inf)
            if v < best_q - 1e-9:
                best, best_q = int(a), v
        return best if best is not None else int(legal[0])

    # ---------------------------------------------------------------- training: learn the MD rejection rate
    @classmethod
    def train(cls, env, seed=17, steps=512, epsilon=0.3, **kw):
        agent = cls(**kw)
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed)
        for _ in range(steps):
            a = agent(obs) if rng.random() > epsilon else int(rng.choice(legal_actions(obs)))
            slot, direction, dose = decode_action(int(a))
            origin = silicon_sites(obs)[slot]; dest = int(obs["neighbors"][origin, direction])
            n_si = cls.si_neighbours(obs, dest, origin)
            obs, r, done, trunc, info = env.step(a)
            if info.get("actual_site") is not None or info.get("failure") or info.get("event") == "unstable":
                k = min(n_si, 3)
                agent.md_fail[k][1] += 1
                agent.md_fail[k][0] += int(info.get("event") == "unstable" or info.get("failure") is not None)
            if done or trunc:
                obs, _ = env.reset()
        return agent

    def save(self, path):
        Path(path).write_text(json.dumps(dict(format="risk-planner-v1", F=self.F, w_a=self.w_a, md_fail=self.md_fail, blocking=self.blocking, P_block=self.P_block, depth=self.depth)))
        return path

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(F=d["F"], w_a=d["w_a"], md_fail=d["md_fail"], blocking=d.get("blocking", True), P_block=d.get("P_block", 8.0), depth=d.get("depth", 1))
