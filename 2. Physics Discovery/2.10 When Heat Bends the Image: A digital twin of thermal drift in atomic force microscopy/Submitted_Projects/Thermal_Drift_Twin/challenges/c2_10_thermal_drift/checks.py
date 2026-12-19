"""Solver against exact solutions."""
import json, os
import numpy as np
from twin import Twin, NT, IX, HERE, nominal
out = {}


class One(Twin):
    """The same solver with the network cut: each body sees only the room, with fixed exchange."""
    def __init__(self): super().__init__(); self.G[:] = 0
    def conductance(self, dT): return h_fixed * self.A


h_fixed = 5.0; tw = One(); n = len(tw.C); tau = tw.C / (h_fixed * tw.A); i = IX['beam']; t = np.arange(0, 6 * 3600, 10.)
# 1. one body after a step of the room: exponential. 2. under a 24 h sine: gain and phase of a low-pass
for name, lin in (('exact step', True), ('implicit midpoint', False)):
    T = tw.run(t, 21.0, T0=np.full(n, 20.0), heat=False, linear=lin)[:, i]; e = 21 - np.exp(-t / tau[i])
    out[f'one body, 1 K step, {name}: largest error (K)'] = float(np.abs(T - e).max())
    ts = np.arange(0, 5 * 86400, 60.); w = 2 * np.pi / 86400
    T = tw.run(ts, 20 + np.sin(w * ts), T0=np.full(n, 20.0), heat=False, linear=lin)[:, i]; m = ts > 4 * 86400
    e = 20 + np.sin(w * ts - np.arctan(w * tau[i])) / np.sqrt(1 + (w * tau[i])**2); out[f'one body, daily sine, {name}: largest error (K)'] = float(np.abs(T - e)[m].max())
# 3. conduction: piezo tube, insulated side, both ends stepped by 1 K: elongation against the Fourier series
p = nominal(); L = p['L_tube']; a = p['k_pzt'] / (7800 * 350); t = np.arange(0, 3600, 5.)
f = 1 - sum(8 / (np.pi * k)**2 * np.exp(-(k * np.pi / L)**2 * a * t) for k in range(1, 400, 2))      # mean temperature of the bar
class Bar(Twin):
    def conductance(self, dT): return 0 * self.A
b = Bar(); tb = [IX[f'tube{k}'] for k in range(NT)]; ends = [IX['head'], IX['tip_holder']]
T0 = np.zeros(n); T0[ends] = 1; b.C = b.C.copy(); b.C[ends] = 1e12
T = b.run(t, 0., T0=T0, heat=False, linear=True)[:, tb].mean(1)
out['piezo tube, ends +1 K: largest error of the elongation (% of final)'] = float(100 * np.abs(T - f)[t > 30].max())
out['piezo tube: time constant L^2/(pi^2 a) (s)'] = float(L**2 / (np.pi**2 * a))
# 4. energy: heat stored = heat received, full network, 10 h after switch-on
tw = Twin(); t = np.arange(0, 36000, 10.); T = tw.run(t, 20., T0=np.full(n, 20.))
lost = sum(0.5 * ((tw.conductance(T[k] - 20) * (T[k] - 20)).sum() + (tw.conductance(T[k+1] - 20) * (T[k+1] - 20)).sum()) * 10 for k in range(len(t) - 1))
out['energy balance after switch-on: missing heat (%)'] = float(100 * (p['P_head'] * t[-1] - lost - (tw.C * (T[-1] - 20)).sum()) / (p['P_head'] * t[-1]))
# 5. uniform warming of the whole instrument by 1 K: drift must be the plain sum of alpha*L
E = tw.drift(np.vstack([np.full(n, 20.), np.full(n, 21.)]))[1]; out['uniform +1 K: x, y, z drift (nm)'] = [round(float(v), 1) for v in E]
# 6. time step and air exchange: 10 s against 2 s on a 5 K/min ramp
from twin import programme
r = {}
for dt in (10., 2.):
    t = np.arange(0, 7200, dt); r[dt] = tw.drift(tw.run(t, 22., programme(t, [(0, 25), (7, 60), (120, 60)])))[::int(10 / dt)][:720]
out['ramp to 60 C: change of drift from 10 s to 2 s steps (% of range)'] = float(100 * np.abs(r[10.] - r[2.]).max() / np.ptp(r[2.]))
json.dump(out, open(os.path.join(HERE, 'results', 'checks.json'), 'w'), indent=1)
for k, v in out.items(): print(k, v)
