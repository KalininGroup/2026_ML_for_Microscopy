"""Exact dynamic programming for small AtomFab targets: the policy that maximises P(exact build).

State = set of silicon sites. Misses repeat the state, damage (and an MD-rejected swap) ends the build, a slip lands
on a uniformly chosen other free neighbour (else counts as a miss): exactly the simulator's rules, with the rates the
observation publishes. Budgets are generous for the presets and are ignored by the values (ties are broken by the
expected exposure). Value iteration:  V(c) = max_a [p_ex V(c_ex) + p_slip mean V(c_slip)] / (1 - p_miss),  V(target) = 1.
"""
from itertools import combinations
import numpy as np
from atomfab_gym import decode_action, legal_actions, silicon_sites


class ExactDP:
    def __init__(self, p_md=0.0, max_states=80000, tol=1e-10):
        self.p_md, self.max_states, self.tol = p_md, max_states, tol
        self.key = None

    def build(self, obs):
        nbr = obs["neighbors"]; prot = obs["protected"].astype(bool)
        rates = obs["site_rates"]
        edit = np.flatnonzero(~prot); K = int(obs["si_at_site"].sum())
        target = tuple(sorted(np.flatnonzero(obs["target_si"][0]).tolist()))
        from math import comb
        if comb(len(edit), K) > self.max_states:
            raise ValueError("state space too large for exact DP")
        configs = list(combinations(edit.tolist(), K)); index = {c: i for i, c in enumerate(configs)}
        acts = []          # per config: list of (dose, p_ex, next_ex, p_slip, [next_slips], p_miss, slot_site, dest)
        for c in configs:
            cs = set(c); row = []
            for s in c:
                free = [int(d) for d in nbr[s] if d >= 0 and not prot[d] and d not in cs]
                for dest in free:
                    ex_c = index[tuple(sorted((cs - {s}) | {dest}))]
                    alts = [index[tuple(sorted((cs - {s}) | {a}))] for a in free if a != dest]
                    for dose in (1, 2, 3):
                        pe, ps, pdm, pm = rates[dest, dose - 1]
                        if not alts:
                            pm, ps = pm + ps, 0.0
                        row.append((dose, pe * (1 - self.p_md), ex_c, ps * (1 - self.p_md), alts, pm, s, dest))
            acts.append(row)
        V = np.zeros(len(configs)); V[index[target]] = 1.0
        for it in range(2000):
            Vn = V.copy()
            for i, row in enumerate(acts):
                if configs[i] == target or not row: continue
                best = 0.0
                for dose, pe, nx, ps, alts, pm, _, _ in row:
                    v = (pe * V[nx] + (ps * V[alts].mean() if alts else 0.0)) / max(1 - pm, 1e-9)
                    if v > best: best = v
                Vn[i] = best
            if np.abs(Vn - V).max() < self.tol: V = Vn; break
            V = Vn
        self.V, self.index, self.acts, self.target = V, index, acts, target
        self.key = (nbr.tobytes(), prot.tobytes(), rates.tobytes(), obs["target_si"].tobytes())
        self.iterations = it

    def p_success(self, obs):
        return float(self.V[self.index[tuple(sorted(silicon_sites(obs)))]])

    def __call__(self, obs):
        key = (obs["neighbors"].tobytes(), obs["protected"].astype(bool).tobytes(), obs["site_rates"].tobytes(), obs["target_si"].tobytes())
        if key != self.key:
            self.build(obs)
        sites = list(silicon_sites(obs)); c = self.index[tuple(sorted(sites))]
        V = self.V
        scores = {}
        for dose, pe, nx, ps, alts, pm, s, dest in self.acts[c]:
            v = (pe * V[nx] + (ps * V[alts].mean() if alts else 0.0)) / max(1 - pm, 1e-9)
            scores[(s, dest, dose)] = (round(v, 9), -dose / max(1 - pm, 1e-9))
        best_a, best = None, None
        for a in legal_actions(obs):
            slot, direction, dose = decode_action(int(a))
            s = sites[slot]; dest = int(obs["neighbors"][s, direction])
            sc = scores.get((s, dest, dose))
            if sc is not None and (best is None or sc > best):
                best, best_a = sc, int(a)
        return best_a
