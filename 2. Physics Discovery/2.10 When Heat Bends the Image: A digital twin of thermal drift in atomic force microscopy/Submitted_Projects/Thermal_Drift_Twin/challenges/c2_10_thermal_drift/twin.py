"""Digital twin of thermal drift in a gantry AFM with a small heated sample stage.

Heat: a network of 22 bodies, each with one temperature. Motion: every body expands freely; the
tip-sample displacement is the signed sum of the expansions around the loop base - bridge - head - tip
and base - chuck - stand-off - sample. Units SI inside; displacement in nm; time in s.
Axes: x along the bridge, y from the bridge towards the tip, z up. Displacement = tip minus sample.
"""
import csv, os
import numpy as np
from scipy.linalg import expm, lu_factor, lu_solve

HERE = os.path.dirname(os.path.abspath(__file__))
SIGMA = 5.67e-8
RHO = dict(al=2700., steel=7900., granite=2700., macor=2520., pzt=7800., si=2330.)
CP = dict(al=897., steel=500., granite=790., macor=790., pzt=350., si=750.)
NT, NS = 8, 4                                   # slices of the piezo tube and of the stand-off
NODES = ['heater', 'puck', 'sample'] + [f'stand{i}' for i in range(NS)] + ['chuck', 'base', 'leg_l', 'leg_r', 'beam', 'head'] \
        + [f'tube{i}' for i in range(NT)] + ['tip_holder']
IX = {n: i for i, n in enumerate(NODES)}
SENSORS = ['heater', 'puck', f'stand{NS-1}', 'chuck']          # up to four sensors on the sample holder
GROUPS = {'sample and heater': ['heater', 'puck', 'sample'], 'stand-off': [f'stand{i}' for i in range(NS)], 'chuck': ['chuck'],
          'granite base': ['base'], 'bridge': ['leg_l', 'leg_r', 'beam'], 'Z stage and head': ['head'],
          'piezo tube': [f'tube{i}' for i in range(NT)], 'tip holder': ['tip_holder'], 'cantilever bending': ['lever']}


def table():
    return list(csv.DictReader(open(os.path.join(HERE, 'params.csv'))))


def nominal():
    return {r['name']: float(r['nominal']) for r in table()}


def draw(rng):
    """One possible instrument: each parameter uniform in its range (log-uniform if the range is wider than a factor 3)."""
    p = {}
    for r in table():
        lo, hi = float(r['low']), float(r['high'])
        p[r['name']] = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if lo > 0 and hi / lo > 3 else float(rng.uniform(lo, hi))
    return p


def h_air(L, dT, eps, conv=1.0, T0=296.0):
    """Air exchange [W/m2K]: laminar vertical-plate formula of Churchill and Chu plus linear radiation."""
    nu, al, k, Pr = 1.55e-5, 2.2e-5, 0.026, 0.71
    Ra = 9.81 / T0 * np.maximum(np.abs(dT), 0.05) * L**3 / (nu * al)
    Nu = 0.68 + 0.67 * Ra**0.25 / (1 + (0.492 / Pr)**(9 / 16))**(4 / 9)
    return conv * Nu * k / L + 4 * eps * SIGMA * (T0 + dT / 2)**3


class Twin:
    def __init__(self, p=None):
        self.p = p = dict(nominal(), **(p or {}))
        n = len(NODES); C = np.zeros(n); G = np.zeros((n, n)); A = np.zeros(n); L = np.full(n, .1); sh = np.ones(n)
        def body(name, mat, vol, area, length): C[IX[name]] = RHO[mat] * CP[mat] * vol; A[IX[name]] = area; L[IX[name]] = length
        def link(a, b, g): G[IX[a], IX[b]] += g; G[IX[b], IX[a]] += g
        D, t, W, H = p['D_bridge'], p['t_bridge'], p['W_bridge'], p['H_leg']
        for s, f in (('leg_l', 1 - p['asym']), ('leg_r', 1 + p['asym'])):
            body(s, 'al', H * D * t, 2 * H * D, H); sh[IX[s]] = f
        body('beam', 'al', W * D * t, 2 * W * D, D)
        self.L_head = Lh = H - p['L_tube'] - 0.01 - p['h_chuck'] - p['L_stand'] - 0.008        # loop closes in z
        area_h = 2 * (0.08 + 0.07) * Lh + 2 * 0.08 * 0.07
        body('head', 'al', area_h * p['t_head'], area_h, Lh)
        body('base', 'granite', .55 * .5 * p['t_base'], .55 * .5 + 2.1 * p['t_base'], .5)
        body('chuck', 'al', np.pi * .105**2 * p['h_chuck'] * .6, np.pi * .105**2 + 2 * np.pi * .105 * p['h_chuck'], .2)
        body('heater', 'steel', p['m_heater'] * .7 / RHO['steel'], 8e-4, .02); body('puck', 'steel', p['m_heater'] * .3 / RHO['steel'], 4e-4, .02)
        body('sample', 'si', 1e-4 * 5e-4, 1e-4, .01)
        body('tip_holder', 'al', 4e-6, 8e-4, .01)
        ring = np.pi * .0127 * p['t_tube']
        for i in range(NT): body(f'tube{i}', 'pzt', ring * p['L_tube'] / NT, np.pi * .0127 * p['L_tube'] / NT, p['L_tube']); sh[IX[f'tube{i}']] = p['g_shield']
        for i in range(NS): body(f'stand{i}', 'macor', p['A_stand'] * p['L_stand'] / NS, 3 * np.sqrt(p['A_stand']) * p['L_stand'] / NS, .01)
        g = p['k_pzt'] * ring / (p['L_tube'] / NT)
        for i in range(NT - 1): link(f'tube{i}', f'tube{i+1}', g)
        link('head', 'tube0', 2 * g); link(f'tube{NT-1}', 'tip_holder', 2 * g)
        g = p['k_macor'] * p['A_stand'] / (p['L_stand'] / NS)
        for i in range(NS - 1): link(f'stand{i}', f'stand{i+1}', g)
        link('heater', 'stand0', 2 * g); link(f'stand{NS-1}', 'chuck', 2 * g)
        link('heater', 'puck', p['G_sample']); link('puck', 'sample', p['G_sample'])
        link('chuck', 'base', p['G_joint']); link('base', 'leg_l', p['G_joint']); link('base', 'leg_r', p['G_joint'])
        gb = p['k_al'] * D * t / ((W / 2 + H) / 2); gb = 1 / (1 / gb + 1 / p['G_joint'])
        link('beam', 'leg_l', gb); link('beam', 'leg_r', gb); link('beam', 'head', p['G_joint'])
        link('puck', 'tip_holder', 0.026 * 3e-4 / p['gap'] + 4 * SIGMA * 310**3 * 3e-4 * .3)
        self.C, self.G, self.A, self.L, self.sh = C, G, A, L, sh
        self.expansion()

    def expansion(self):
        """E[axis, node]: nm of tip-sample displacement per kelvin; last column = cantilever itself."""
        p = self.p; E = np.zeros((3, len(NODES) + 1)); H, W, Lo = p['H_leg'], p['W_bridge'], p['L_over']
        def add(ax, node, v): E[ax, IX[node] if node != 'lever' else -1] += v * 1e9
        add(2, 'leg_l', p['a_al'] * H / 2); add(2, 'leg_r', p['a_al'] * H / 2); add(2, 'head', -p['a_al'] * self.L_head)
        add(2, 'tip_holder', -p['a_al'] * .01); add(2, 'chuck', -p['a_al'] * p['h_chuck'])
        add(2, 'heater', -p['a_steel'] * .006); add(2, 'puck', -p['a_steel'] * .0015); add(2, 'sample', -p['a_si'] * 5e-4)
        for i in range(NT): add(2, f'tube{i}', -p['a_pzt'] * p['L_tube'] / NT)
        for i in range(NS): add(2, f'stand{i}', -p['a_macor'] * p['L_stand'] / NS)
        add(2, 'lever', -p['b_lever'])                                    # gold side up: a warm lever bends down
        add(1, 'head', p['a_al'] * Lo); add(1, 'base', -p['a_granite'] * Lo)
        add(1, 'chuck', -p['a_al'] * p['r_chuck_y']); add(1, 'base', p['a_granite'] * p['r_chuck_y'])
        add(1, 'heater', -p['a_steel'] * p['r_clamp_y'])
        for s, sg in (('leg_l', 1), ('leg_r', -1)): add(0, s, sg * p['a_al'] * H * (H - p['h_chuck']) / W)   # unequal legs tilt the bridge
        add(0, 'chuck', -p['a_al'] * p['r_chuck_x']); add(0, 'base', p['a_granite'] * p['r_chuck_x'])
        add(0, 'heater', -p['a_steel'] * p['r_clamp_x'])
        self.E = E

    def conductance(self, dT):
        return h_air(self.L, dT, self.p['eps'], self.p['conv']) * self.A * self.sh

    def system(self, hA, stage):
        """dT/dt = M T + Ba T_room + Bs T_stage + q. With `stage` the heater follows the controller (lag 15 s)."""
        M = self.G / self.C[:, None]; M = M - np.diag(self.G.sum(1) / self.C + hA / self.C); Ba = hA / self.C
        Bs = np.zeros(len(self.C)); q = np.zeros(len(self.C)); q[IX['head']] = self.p['P_head'] / self.C[IX['head']]
        if stage:
            i = IX['heater']; M[i] = 0; M[i, i] = -1 / 15; Ba[i] = 0; Bs[i] = 1 / 15
        return M, Ba, Bs, q

    def steady(self, room, stage=None, heat=True):
        T = np.full(len(self.C), float(room))
        for _ in range(60):
            M, Ba, Bs, q = self.system(self.conductance(T - room), stage is not None)
            T = np.linalg.solve(M, -(Ba * room + Bs * (stage or 0) + q * heat))
        return T

    def run(self, t, room, stage=None, T0=None, heat=True, linear=False):
        """Temperatures [len(t), nodes]. Exact step for linear inputs if `linear`; else implicit midpoint with air exchange that follows dT."""
        t = np.asarray(t, float); room = np.broadcast_to(room, t.shape).astype(float); dt = t[1] - t[0]
        st = None if stage is None else np.broadcast_to(stage, t.shape).astype(float)
        T = np.empty((len(t), len(self.C))); T[0] = self.steady(room[0], None if st is None else st[0], heat) if T0 is None else T0
        s = np.zeros(len(t)) if st is None else st; I = np.eye(len(self.C))
        if linear:
            M, Ba, Bs, q = self.system(self.conductance(np.full(len(self.C), 2.0)), st is not None)
            n = len(I); Z = np.zeros((3 * n, 3 * n)); Z[:n, :n] = M * dt; Z[:n, n:2*n] = I * dt; Z[n:2*n, 2*n:] = I
            X = expm(Z); F, P1, P2 = X[:n, :n], X[:n, n:2*n], X[:n, 2*n:]
            u = np.outer(room, Ba) + np.outer(s, Bs) + q * heat
            for k in range(len(t) - 1): T[k+1] = F @ T[k] + P1 @ u[k] + P2 @ (u[k+1] - u[k])
            return T
        for k in range(len(t) - 1):
            if k % 6 == 0:
                M, Ba, Bs, q = self.system(self.conductance(T[k] - room[k]), st is not None); lu = lu_factor(I - dt / 2 * M)
            u = Ba * (room[k] + room[k+1]) / 2 + Bs * (s[k] + s[k+1]) / 2 + q * heat
            T[k+1] = lu_solve(lu, T[k] + dt / 2 * (M @ T[k]) + dt * u)
        return T

    def lever(self, T):
        return T[:, IX['tip_holder']] + self.p['f_lever'] * (T[:, IX['sample']] - T[:, IX['tip_holder']])

    def parts(self, T):
        """Displacement [nm] of every body, shape [time, axis, body]; zero at the first time."""
        Tx = np.column_stack([T, self.lever(T)]); return (Tx - Tx[0])[:, None, :] * self.E[None]

    def drift(self, T):
        return self.parts(T).sum(2)

    def sensors(self, T, rng=None, noise=0.03, lag=10.0, dt=10.0):
        """Four readings on the sample holder, with sensor lag and white noise (K)."""
        S = T[:, [IX[s] for s in SENSORS]].copy(); a = 1 - np.exp(-dt / lag)
        for k in range(1, len(S)): S[k] = S[k-1] + a * (S[k] - S[k-1])
        return S if rng is None else S + rng.normal(0, noise, S.shape)


def programme(t, points):
    """Piecewise-linear temperature programme from (minute, temperature) points."""
    m, v = zip(*points); return np.interp(np.asarray(t) / 60, m, v)
