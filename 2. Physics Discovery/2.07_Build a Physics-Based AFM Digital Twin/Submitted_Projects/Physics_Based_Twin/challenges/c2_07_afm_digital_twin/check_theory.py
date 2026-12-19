"""The twin against results known in closed form, and against the integration of every oscillation. Writes theory.json."""
import json, pathlib, sys
import numpy as np
from twin import KT, Lever, Loop, Sample, Twin, averaged, full_ode, table

out = {}
def say(name, got, want, unit=""):
    out[name] = [float(got), float(want)]; print(f"{name:<70} twin {got:10.4f}  theory {want:10.4f} {unit}  ({100 * (got / want - 1) if want else 0:+.2f} %)", flush=True)

# 1. free lever away from resonance: amplitude and phase of a damped oscillator, found by the time integration of the envelope
t = Twin(Lever(21.3, 270.6e3, 470.)); l = t.lever
from twin import run
for det in (-400., 300.):
    w, w0, F0 = t._drive(10., 0.); w = w0 + 2 * np.pi * det; r = w / w0
    d, a, _ = run(table(), np.zeros(40), np.zeros((40, 5)), 2e-4, l.k, l.Q, w, w0, F0, 100., 0., 0., 0., 0., 5e3, 2e3, 0., 0., 0., 1e-6, 0, False, (0., 0.))
    say(f"free amplitude, {det:+.0f} Hz from resonance (nm)", d[-1, 4], F0 / l.k / np.hypot(1 - r * r, r / l.Q)); say(f"free phase, {det:+.0f} Hz from resonance (deg)", d[-1, 2], np.degrees(np.arctan2(r / l.Q, 1 - r * r)))
# 2. ring-up time of the envelope, 2Q/w0
w, w0, F0 = t._drive(10.); d, *_ = run(table(), np.zeros(400), np.zeros((400, 5)), 1e-5, l.k, l.Q, w, w0, F0, 100., 0., 0., 0., 0., 5e3, 2e3, 0., 0., 0., 1e-6, 0, False, (0., 0.))
x = (np.arange(400) + .5) * 1e-5; say("ring-up time (ms)", 1e3 * -1 / np.polyfit(x[:200], np.log(1 - d[:200, 4] / 10), 1)[0], 1e3 * 2 * l.Q / w0)
# 3. thermal motion: equipartition, <z^2> = kT/k
d, *_ = run(table(), np.zeros(100000), np.zeros((100000, 5)), 2e-4, l.k, l.Q, w, w0, 0., 100., 0., 0., 0., 0., 5e3, 2e3, 0., 0., t._thermal(), 2e-6, 1, False, (0., 0.))
say("thermal motion, rms (nm)", np.sqrt((d[1000:, 4] ** 2).mean() / 2), np.sqrt(KT / l.k))
# 4. van der Waals averages in closed form: in-phase force for F = -C/(6 d^2) is C A / (3 (z^2 - A^2)^1.5)
for zc, A in ((12., 10.), (10.6, 10.), (4., 2.)): say(f"average van der Waals force, z {zc}, A {A} (nN)", averaged(table(), 2., 0., 0., 0., 0., zc, A, 1.)[0], 2 * A / (3 * (zc ** 2 - A ** 2) ** 1.5))
# 5. contact mode: jump to contact where the force gradient equals the spring constant, pull-off at the DMT adhesion, Hertz indentation
c = Twin(Lever(.2, 15e3, 5.), Sample(E=5., R=10., H=.2), Loop(), seed=0); ap, re = c.contact_curve(start=80., stop=-30., speed=2e3, points=11000); slow, _ = c.contact_curve(start=4., stop=1., speed=100., points=1500); s = c.sample
dj = (s.H * s.R / (3 * c.lever.k)) ** (1 / 3); say("jump to contact, piezo height (nm)", slow["z"][np.argmin(np.diff(slow["deflection"]))], dj + s.H * s.R / (6 * dj ** 2) / c.lever.k, )
say("pull-off force (nN)", -re["force"].min(), s.adhesion)
i = -1; F = ap["force"][i]; ind = s.gap - (ap["z"][i] + ap["deflection"][i]); say(f"indentation at {F:.1f} nN (nm)", ind, ((F + s.adhesion) / (4 / 3 * s.E * np.sqrt(s.R))) ** (2 / 3))
# 6. the averaging step: envelope against every oscillation, for random levers, samples and distances. Both start free, far from the surface,
#    approach in 10 Q cycles (about 20 ms) and wait 10 Q cycles more. Then: is the same regime reached (attractive or repulsive), and are the numbers the same?
def compare(n, klo, khi, seed):
    rng = np.random.default_rng(seed); D = []
    for i in range(n):
        L = Lever(np.exp(rng.uniform(np.log(klo), np.log(khi))), rng.uniform(60e3, 350e3), rng.uniform(100, 600)); S = Sample(10 ** rng.uniform(-1, 2), rng.uniform(5, 30), rng.uniform(.03, .4), rng.choice([0., 10 ** rng.uniform(0, 3)]), rng.uniform(.165, .5), rng.choice([0., rng.uniform(1, 15)]), rng.uniform(1, 4)); A0 = rng.uniform(3, 40); zc = A0 * rng.uniform(.15, 1.05)
        T = Twin(L, S); w, w0, F0 = T._drive(A0); cs = S.strength; cyc = int(10 * L.Q); pts = 60; far = 1.2 * A0 + 8; dw = cyc * 2 * np.pi / w / pts
        _, a, _ = run(table(S), np.zeros(pts), np.tile(S.row, (pts, 1)), dw, L.k, L.Q, w, w0, F0, far, (zc - far) / dw / pts, 0., 0., 0., 5e3, 2e3, 0., 0., 0., 1e-6, 0, False, (0., -A0))
        e, *_ = run(table(S), np.zeros(pts), np.tile(S.row, (pts, 1)), dw, L.k, L.Q, w, w0, F0, zc, 0., 0., 0., 0., 5e3, 2e3, 0., 0., 0., 1e-6, 0, False, a)
        A, ph, pk, fm, *_ = full_ode(*cs, S.gap, S.range, zc, L.k, L.Q, w, w0, F0, 2 * cyc, 600, 0., A0 * w, far, cyc)
        D.append([zc / A0, A / A0, e[-1, 4] / A0, ph, e[-1, 2], pk, T.peak_force(zc, e[-1, 4])[0], L.k, A0, S.E, fm / L.k])
    D = np.array(D); ea = np.abs(D[:, 1] - D[:, 2]); ep = np.abs(D[:, 3] - D[:, 4]); same = (D[:, 3] > 90) == (D[:, 4] > 90); hit = (D[:, 5] > 1) & same; hit = hit if hit.any() else np.ones(len(D), bool)
    r = dict(n=n, k=[klo, khi], amp_median=np.median(ea), amp_95=np.quantile(ea, .95), phase_median=np.median(ep), phase_95=np.quantile(ep, .95), same_regime=np.mean(same), amp_95_same=np.quantile(ea[same], .95), phase_95_same=np.quantile(ep[same], .95),
             peak_force_error_median=np.median(np.abs(D[hit, 6] / D[hit, 5] - 1)), peak_force_error_95=np.quantile(np.abs(D[hit, 6] / D[hit, 5] - 1), .95))
    r = {a: (float(b) if not isinstance(b, (int, list)) else b) for a, b in r.items()}; print("envelope against every oscillation", {a: (round(b, 5) if isinstance(b, float) else b) for a, b in r.items()}, flush=True)
    b = np.argsort(-ea)[:4]; print("  worst (z/A0, A full, A env, phase full, phase env, peak full, peak env, k, A0, E, mean bending)\n", np.array2string(D[b], precision=3, suppress_small=True, max_line_width=220), flush=True)
    return r
n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
out["envelope_stiff"] = compare(n, 10, 50, 0); out["envelope_soft"] = compare(n // 2, 1, 10, 1)
pathlib.Path(__file__).with_name("theory.json").write_text(json.dumps(out))
