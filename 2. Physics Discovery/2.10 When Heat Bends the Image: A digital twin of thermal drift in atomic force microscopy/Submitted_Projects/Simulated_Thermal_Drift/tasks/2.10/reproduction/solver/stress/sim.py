"""Stress-test simulator (SIMULATION ONLY).  Same physics as twin.simulate (linked heat stores, PI stage controller,
expansion x length x temperature), generalised so that the assumptions of the frozen correction can be broken:

  tdep   heat links and expansion coefficients change with temperature
  rad    radiation + natural convection from every exposed surface to the ROOM (T^4 and dT^1.25 laws)
  room   room temperature drifts (HVAC cycle + slow trend; a NEW phase and slope for every run, smooth in time)
  warm   the run starts while the instrument is still warm from a previous run
  oned   holder and/or frame are chains of N small cells joined by internal conduction (finite differences), not lumps
  lag / crosstalk / offset   faults of the temperature sensors, present during calibration ('both') or only after it ('test')

With every switch off it reproduces twin.simulate to rounding error (verify.py).  The correction that is tested
(estimators.py, CFG) never sees any of this."""
from dataclasses import dataclass, field
import numpy as np
from scipy.linalg import expm
from scipy.signal import lfilter
from twin import TwinParams, Programme, HEATER, STAGE, HOLDER, SAMPLE, HEAD, FRAME, EXTRA

SIGMA, T_ABS = 5.670374e-8, 296.15
# exposed area (m2) and emissivity per part for radiation / convection to the room (assumed, see PLAN.md)
AREA = np.array([0.0, 15e-4, 40e-4, 2e-4, 120e-4, 400e-4, 0.0])
EPS = np.array([0.0, 0.3, 0.85, 0.7, 0.6, 0.8, 0.0])
# slope of the expansion coefficient, fraction per K, range per part (stage Cu, holder Macor, sample Si, head Al, frame steel)
KALPHA = np.array([[0, 0], [3e-4, 6e-4], [5e-4, 12e-4], [15e-4, 35e-4], [4e-4, 8e-4], [3e-4, 6e-4], [3e-4, 6e-4]])
KG_RANGE = (-1e-3, 3e-3)          # slope of each heat link, fraction per K (Macor falls, steel and air rise)
G_BULK_HOLDER, G_BULK_FRAME = 0.30, 0.225       # end-to-end conductance of the 1D parts, W/K (assumed; see PLAN.md)


@dataclass
class Break:
    name: str = "control"
    k_alpha: float = 0.0        # multiplier on KALPHA (0 = off, 1 = realistic, 3 = strong)
    k_G: float = 0.0            # multiplier on the heat-link slopes
    loss: float = 0.0           # multiplier on the exposed areas (0 = off)
    room_amp: float = 0.0       # K
    room_trend: float = 0.0     # K/h, maximum
    room_period: tuple = (1200.0, 2400.0)
    warm_rest: float = 0.0      # s of rest between the previous run and this one (0 = cold start)
    n_holder: int = 0           # cells (0 = lump)
    n_frame: int = 0
    lag_sensors: tuple = ()
    lag_tau: float = 0.0        # s
    xt_sensors: tuple = ()
    xt_k: float = 0.0           # K per W of heater power
    off_sensors: tuple = ()
    off_value: tuple = ()       # K
    sensor_scope: str = "both"  # 'both' = present during calibration too, 'test' = appears after calibration

    @property
    def nonlinear(self):
        return bool(self.k_alpha or self.k_G or self.loss)


class StressSim:
    def __init__(self, brk: Break, bseed):
        self.b, self.bseed = brk, list(bseed)
        r = np.random.default_rng(self.bseed + [1])         # instrument-level draws, same for every run
        self.kalpha = r.uniform(KALPHA[:, 0], KALPHA[:, 1]) * brk.k_alpha
        kg = r.uniform(*KG_RANGE, (7, 7)); kg = np.triu(kg) + np.triu(kg, 1).T
        self.kG = kg * brk.k_G
        self.area = AREA * np.exp(r.normal(0, .3, 7)) * brk.loss
        self.glink = np.exp(r.normal(0, .3, 2)) * np.array([G_BULK_HOLDER, G_BULK_FRAME])
        self.room_period = r.uniform(*brk.room_period)

    # ------------------------------------------------------------------ network
    def build(self, p: TwinParams):
        b = self.b
        nc = np.ones(7, int); nc[HOLDER] = max(1, b.n_holder); nc[FRAME] = max(1, b.n_frame)
        first = np.concatenate([[0], np.cumsum(nc)[:-1]]); n = int(nc.sum())
        part = np.repeat(np.arange(7), nc)
        node = lambda a, c: int(first[a] + c)
        H, F = nc[HOLDER], nc[FRAME]
        attach = {(HOLDER, STAGE): 0, (HOLDER, SAMPLE): int(round(.75 * (H - 1))), (HOLDER, FRAME): H - 1, (HOLDER, EXTRA): H // 2,
                  (FRAME, HOLDER): 0, (FRAME, HEAD): F - 1}
        cell = lambda a, o: attach.get((a, o), 0) if nc[a] > 1 else 0
        C = (p.C / nc)[part]; Gamb = (p.G_amb / nc)[part]
        G = np.zeros((n, n)); K = np.zeros((n, n))
        for a in range(7):
            for c in range(7):
                if a < c and p.G[a, c] > 0:
                    i, j = node(a, cell(a, c)), node(c, cell(c, a))
                    G[i, j] = G[j, i] = p.G[a, c]; K[i, j] = K[j, i] = self.kG[a, c]
        for a, gl in ((HOLDER, self.glink[0]), (FRAME, self.glink[1])):
            for c in range(nc[a] - 1):
                i, j = node(a, c), node(a, c + 1)
                G[i, j] = G[j, i] = gl * nc[a]; K[i, j] = K[j, i] = self.kG[a, a]
        A = (G - np.diag(G.sum(1) + Gamb)) / C[:, None]
        Lm = (p.L / nc)[:, part] * p.alpha[part]               # nm/K per node, linear part
        Mq = Lm * (0.5 * self.kalpha[part])                      # extra drift per K^2
        M = Lm.copy()
        s_node, h_node = node(SAMPLE, 0), node(HEAD, 0)
        M[2, s_node] += p.bimetal * p.tip_mix; M[2, h_node] += p.bimetal * (1 - p.tip_mix)
        W = np.zeros((4, n))
        spos = [min(1, H - 1), H // 2, int(round(.75 * (H - 1))), H - 1]
        for s in range(4):
            for a in range(7):
                w = p.sens_W[s, a]
                if w == 0: continue
                W[s, node(a, 0)] += w                         # lumps
        if H > 1:                                              # point sensors on the holder bar
            for s in range(4):
                W[s, node(HOLDER, 0)] -= p.sens_W[s, HOLDER]; W[s, node(HOLDER, spos[s])] += p.sens_W[s, HOLDER]
        return dict(n=n, C=C, Gamb=Gamb, G=G, K=K, A=A, M=M, Mq=Mq, W=W, part=part, area=(self.area / nc)[part], eps=EPS[part],
                    he=node(HEATER, 0), st=node(STAGE, 0))

    def room(self, p, t, rr, b):
        r = p.room(t)
        if b.room_amp or b.room_trend:
            ph = rr.uniform(0, 6.2832); sl = rr.uniform(-1, 1) * b.room_trend / 3600.0
            r = r + b.room_amp * (np.sin(2 * np.pi * t / self.room_period + ph) - np.sin(ph)) + sl * t   # zero at t=0
        return r

    # ------------------------------------------------------------------ one run of the heat network
    def _heat(self, p, prog, net, room, x0=None, dt=1.0):
        n, b = net["n"], self.b
        t = np.arange(0, prog.duration + dt / 2, dt)
        ref, ref_mid = prog(t), prog(t + dt / 2)
        rm = room(t + dt / 2)
        nl = b.nonlinear
        he = net["he"]
        B = np.zeros((n, 2 + (n if nl else 0)))
        B[he, 0] = 1 / net["C"][he]; B[:, 1] = net["Gamb"] / net["C"]
        if nl: B[:, 2:] = np.eye(n)
        m = B.shape[1]
        Z = expm(np.block([[net["A"], B], [np.zeros((m, n + m))]]) * dt)
        Ad, Bd = Z[:n, :n], Z[:n, n:]
        x = np.zeros((len(t), n)); P = np.zeros(len(t))
        if x0 is not None: x[0] = x0
        integ = u = 0.0
        K, G0, C, area, eps = net["K"], net["G"], net["C"], net["area"], net["eps"]
        u_in = np.zeros(m)
        for k in range(len(t) - 1):
            if prog.mode == "power":
                u = ref_mid[k]
            else:
                e = ref[k] - x[k, net["st"]]
                raw = p.Kp * e + p.Ki * (integ + e)
                u = min(max(raw, 0.0), p.P_max)
                if raw == u: integ += e
            P[k] = u
            u_in[0], u_in[1] = u, rm[k]
            if nl:
                xk = x[k]
                src = np.zeros(n)
                if b.k_G:
                    Tb = 0.5 * (xk[:, None] + xk[None, :])
                    src = (G0 * np.maximum(K * Tb, -0.8) * (xk[None, :] - xk[:, None])).sum(1)
                if b.loss:
                    dT = xk - rm[k]
                    src = src - area * (eps * SIGMA * ((T_ABS + xk) ** 4 - (T_ABS + rm[k]) ** 4) + 1.3 * np.sign(dT) * np.abs(dT) ** 1.25)
                u_in[2:] = src / C
            x[k + 1] = Ad @ x[k] + Bd @ u_in
        P[-1] = P[-2]
        return t, x, P, rm

    def __call__(self, p: TwinParams, prog: Programme, seed=0, run_id=0, dt=1.0):
        b = self.b
        net = self.build(p)
        rr = np.random.default_rng(self.bseed + [2, run_id])
        x0 = None
        if b.warm_rest:
            # previous use of the instrument: random temperature run, then b.warm_rest seconds of rest
            q = np.random.default_rng(self.bseed + [3, run_id])
            v, th, ho, co = q.uniform(5, 30), q.uniform(60, 900), q.uniform(900, 2400), q.uniform(60, 900)
            e = np.cumsum([0, 60, th, ho, co, b.warm_rest])
            prev = Programme("temperature", tuple(map(float, e)), (0, 0, v, v, 0, 0), "previous")
            rp = np.random.default_rng(self.bseed + [4, run_id])
            _, xp, _, _ = self._heat(p, prev, net, lambda t: self.room(p, t, rp, b), None, dt)
            x0 = xp[-1]
        t, x, P, rm = self._heat(p, prog, net, lambda t: self.room(p, t, rr, b), x0, dt)
        drift = x @ net["M"].T
        if b.k_alpha: drift = drift + (x ** 2) @ net["Mq"].T
        s = x @ net["W"].T
        if b.sensor_scope == "both" or run_id >= 10:
            if b.lag_sensors:
                a = np.exp(-dt / b.lag_tau); ix = list(b.lag_sensors)
                s0 = s[0, ix]
                s[:, ix] = lfilter([1 - a], [1, -a], s[:, ix] - s0, axis=0) + s0
            for i in b.xt_sensors: s[:, i] += b.xt_k * P
            for i, v in zip(b.off_sensors, b.off_value): s[:, i] += v
        rng = np.random.default_rng(seed)
        sens = s + p.sens_bias + rng.normal(0, p.sens_noise, (len(t), p.sens_W.shape[0]))
        return dict(t=t, T=x, P=P, sensors=sens, drift=drift, room=rm, net=net)
