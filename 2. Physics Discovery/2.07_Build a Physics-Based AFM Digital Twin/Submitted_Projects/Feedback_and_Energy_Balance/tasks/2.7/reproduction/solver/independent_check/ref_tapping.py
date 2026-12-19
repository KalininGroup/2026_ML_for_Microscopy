"""Independent scipy reference for the point-mass DMT tapping oscillator (written from the equations, not from the C file)."""
import os, sys, math, json
import numpy as np
from scipy.integrate import solve_ivp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from afm_twin import tapping as tp

def reference(cant, tip, mat, zc, n_settle, n_meas=40, nstep=256, rtol=1e-12):
    k, m, om0, Q, om, Fd = cant.k, cant.m, cant.om0, cant.Q, cant.om, cant.Fd
    c = m*om0/Q; R, H, a0, Es, eta = tip.R, tip.H, tip.a0, mat.E, mat.eta
    Fadh = H*R/(6*a0*a0); K = 4.0/3.0*Es*math.sqrt(R)
    def F(g, v, contact):
        if g >= a0: return -H*R/(6*g*g)      # the true law is selected by g itself; `contact` only restarts the integrator at the kink
        d = a0-g
        return -Fadh + K*d**1.5 - eta*math.sqrt(d*R)*v
    T = 2*math.pi/om
    def rhs_factory(contact):
        def rhs(t, y):
            x, v = y[0], y[1]; f = F(zc+x, v, contact)
            return [v, (-k*x-c*v+f+Fd*math.cos(om*t))/m, 2*x*math.cos(om*t), 2*x*math.sin(om*t), -f*v]
        return rhs
    rhs_free, rhs_cont = rhs_factory(False), rhs_factory(True)
    ph = cant.free_phase()
    y = np.array([cant.A0*math.cos(-ph), cant.A0*om*math.sin(-ph), 0, 0, 0.0]); t = 0.0

    def advance(y, t, tend, samples=None):
        """integrate y from t to tend, splitting at g = a0; returns y, t, list of (t, x, v, contact) sample points and contact entries"""
        entries = 0; contact = (zc+y[0] < a0)
        while t < tend-1e-13:
            ev = lambda tt, yy: zc+yy[0]-a0
            ev.terminal = True; ev.direction = +1 if contact else -1
            sol = solve_ivp(rhs_cont if contact else rhs_free, (t, tend), y, method="DOP853", rtol=rtol, atol=1e-12, events=ev, dense_output=True)
            if samples is not None:
                ts = samples[(samples > t-1e-12) & (samples <= sol.t[-1]+1e-12)]
                if len(ts):
                    ys = sol.sol(ts)
                    for tt, xx, vv in zip(ts, ys[0], ys[1]): samples_out.append((tt, xx, vv, contact))
                # fine grid for true peak force
                fine = np.linspace(t, sol.t[-1], max(50, int((sol.t[-1]-t)/T*4000)))
                yf = sol.sol(fine); fine_out.append((yf[0], yf[1], contact))
            y, t = sol.y[:, -1].copy(), sol.t[-1]
            if sol.status == 1:        # event: switch side (force is continuous at g = a0)
                contact = not contact
                if contact: entries += 1
                y = y.copy()
            elif sol.status == 0: break
        return y, t, entries
    samples_out, fine_out = [], []
    y, t, _ = advance(y, t, n_settle*T)
    y0 = y.copy(); y0[2:] = 0
    h = T/nstep; grid = n_settle*T + h*np.arange(1, n_meas*nstep+1)
    y, t, ent = advance(y0, t, (n_settle+n_meas)*T, samples=grid)
    Tm = n_meas*T; I, Qs, Ed = y[2]/Tm, y[3]/Tm, y[4]/n_meas
    # forces on kernel grid and fine grid
    Fg = max(F(zc+x, v, c_) for _, x, v, c_ in samples_out)
    Ff = max(F(zc+x, v, c_) for xs, vs, c_ in fine_out for x, v in zip(xs, vs))
    gmin = min(zc+x for xs, vs, c_ in fine_out for x in xs)
    return dict(A=math.hypot(I, Qs), phase=math.atan2(Qs, I), E_dis=Ed, F_peak_grid=Fg, F_peak_true=Ff, gap_min=gmin, entries_per_cycle=ent/n_meas)

CASES = {
 "C1": (tp.Cantilever(), tp.Tip(), tp.Material(1.0, eta=0.0), 12.0),
 "C2": (tp.Cantilever(), tp.Tip(), tp.Material(1.0, eta=0.0), 8.0),
 "C3": (tp.Cantilever(k=40.0, f0_kHz=350.0, Q=400.0, A0=30.0), tp.Tip(20.0, hamaker=0.064, a0=0.165), tp.Material(49.0, eta=0.0), 20.0),
 "V1": (tp.Cantilever(), tp.Tip(), tp.Material(1.0, eta=0.02), 12.0),
}
