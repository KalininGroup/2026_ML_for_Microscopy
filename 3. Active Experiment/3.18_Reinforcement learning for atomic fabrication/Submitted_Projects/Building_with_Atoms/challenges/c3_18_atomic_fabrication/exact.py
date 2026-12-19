"""Best possible beam policy for a small structure, by backward induction over every arrangement of the silicon atoms and every remaining budget.

Rates are an argument, (2 site classes, 3 exposures, [exchange, unintended, damage]): the published ones give the true optimum, the ones an agent
has estimated give that agent's policy."""
from itertools import combinations
import numpy as np
from atomfab_gym import silicon_sites, encode_action
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.simulation.training_transitions import FABRICATION_RATES, SENSITIVE_RATES, STOCHASTIC


def published(settings):
    a = FABRICATION_RATES if settings.scenario == "fabrication" else STOCHASTIC
    return np.array([np.column_stack((r.exchange, r.unintended, r.damage)) for r in (a, SENSITIVE_RATES)])


class Exact:
    def __init__(self, design, settings, rates, price=1e-6):
        """Maximises P(exact build) - price x exposure. Damage ends an episode, so it is already counted as a failed build."""
        self.d, self.s = design, settings
        nb = self.nb = Lattice(design.nx, design.ny).neighbors
        free = [i for i in range(len(nb)) if i not in design.protected]
        states = np.array(list(combinations(free, len(design.target)))); self.index = {tuple(s): i for i, s in enumerate(states)}
        n, k = states.shape; self.to = np.full((n, k, 3), -1)
        for i, s in enumerate(states):
            for a in range(k):
                for j in range(3):
                    x = nb[s[a], j]
                    if x not in design.protected and x not in s:
                        self.to[i, a, j] = self.index[tuple(sorted((*s[:a], *s[a + 1:], x)))]
        self.sens = np.isin(nb[states], design.sensitive).astype(int); self.goal = self.index[design.target]; self.solve(rates, price)

    def solve(self, rates, price=1e-6):
        A, E, n = self.s.actions, self.s.exposure, len(self.to); ok = self.to >= 0; me = np.arange(n)[:, None, None]
        p = rates[self.sens]                                                        # state, atom, direction, exposure, outcome
        other = ok.sum(2, keepdims=True) - ok; self.V = np.zeros((A + 1, E + 1, n)); self.V[:, :, self.goal] = 1
        self.best = np.full((A + 1, E + 1, n), -1, np.int16)
        for a in range(1, A + 1):
            for e in range(1, E + 1):
                q = np.full((*self.to.shape, 3), -1.)
                for l in range(min(3, e)):
                    v = self.V[a - 1, e - l - 1]; land = np.where(ok, v[self.to], 0); stay = v[me]
                    slip = np.where(other > 0, (land.sum(2, keepdims=True) - land) / np.maximum(other, 1), stay)
                    x, u, d = p[..., l, 0], p[..., l, 1], p[..., l, 2]
                    q[..., l] = np.where(ok, x * land + u * slip + (1 - x - u - d) * stay - price * (l + 1), -1)
                q = q.reshape(n, -1); b = q.argmax(1); self.best[a, e] = b; v = q[np.arange(n), b]; v[self.goal] = 1; self.V[a, e] = np.maximum(v, 0)
        return self

    def __call__(self, obs):
        slots = list(silicon_sites(obs)); s = tuple(sorted(slots)); a, e = obs["budget"]
        b = int(self.best[a, e, self.index[s]]); at, rest = divmod(b, 9)
        return encode_action(slots.index(s[at]), rest // 3, rest % 3 + 1)
