"""Factory calibration for center_c2_aperture (uses twin truth): with the aperture centred by truth trilateration,
the walk slope measured exactly as the skill measures it is the column walk b; J from two 2 um aperture probes."""
import importlib.util, sys
from tw import *
from autoscript_tem_microscope_client.structures import Point
from scipy.optimize import least_squares
spec = importlib.util.spec_from_file_location("c2", "skills/center_c2_aperture.py"); sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
m = connect(); ap = m.optics.aperture_mechanisms.C2
seed = int(sys.argv[1]); D = 0.02
bench.prepare(m, "center_c2_aperture", seed)
if str(ap.insertion_state) != "Inserted": ap.insert()
p0 = ap.position; P, E = [], []
for d in ((0, 0), (5e-6, 0), (0, 5e-6), (-5e-6, -5e-6)):
    p = np.array([p0.x + d[0], p0.y + d[1]]); ap.position = Point(*p); P.append(p); E.append(metrics(m)["c2Aperture"])
r = least_squares(lambda q: [np.hypot(*(p - q[:2])) - q[2] * e for p, e in zip(P, E)], [p0.x, p0.y, 20e-6])
c, U = r.x[:2], r.x[2]
ap.position = Point(*c); centred = metrics(m)["c2Aperture"]
i = sk._acquire(m, 20000)
if i is None:
    m.optics.deflectors.beam_shift = Point(0.0, 0.0); i = sk._acquire(m, 20000)
if i is None: i = sk._search(m, 20000)
Jb = sk._centre_beam(m); I0 = sk._crossover(m, Jb, i); sk._centre_beam(m, Jb)
b = np.mean([sk._slope(m, I0, D) for _ in range(2)], axis=0)
J = []
for dv in ((2e-6, 0), (0, 2e-6)):
    ap.position = Point(c[0] + dv[0], c[1] + dv[1]); J.append((sk._slope(m, I0, D) - b) / 2e-6)
ap.position = Point(*c); J = np.column_stack(J)
b2 = sk._slope(m, I0, D)
print(json.dumps({"seed": seed, "D": D, "I0": I0, "b": b.tolist(), "b_repeat": b2.tolist(), "J_per_um": (J * 1e-6).tolist(),
                  "unit_um": U * 1e6, "centred_metric": centred, "via": "skill functions"}))
