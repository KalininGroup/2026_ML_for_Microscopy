"""L2: isolated-lens metrology with two beam kicks and two edge rulers."""
import copy
import math
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtri
from tem_twin3 import edmore_emtwin
from tem_twin3.column_oracle.oracle import NOMINAL_COLUMN

edmore_emtwin.load()
from emtwin.MicroscopeBuilder import build, load_tree
from emtwin.RaySim import Rays, RaySim

LENSES = ("c1_lens", "c2_lens", "c3_lens", "mini_condenser", "objective_lens",
          "diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2")
BEAM = ("beam_deflector_upper", "beam_deflector_lower")
COILS = BEAM + ("gun_deflector", "image_deflector_upper", "image_deflector_lower")
MINI = LENSES[3]
KEYS = ("z_mm", "gain", "half_width_mm")
C1, G, PIX = 1.65, 463., 224000.  # excitation, period and binned pixel in nm
QE = 1.602176634e-19
STEP = np.array([.01, .0001, .00025] + [.01, .00001, .005]*2)


class Reject(Exception):
    pass


def check(x, why):
    if not x:
        raise Reject(why)


def vector(est, j):
    return np.array([est[MINI][k][j] for k in KEYS] +
                    [est[n][k][j] for n in BEAM for k in
                     ("z_mm", "gain_mT_per_unit", "rotation_deg")], float)


class Model:
    """Independent public-design tracer. No polynomial maps."""
    def __init__(self, nom):
        sc = build(load_tree(str(NOMINAL_COLUMN)))
        self.sim = RaySim(sc, rtol=3.e-11)
        self.b = [nom[n]["peak_field_T_at_1"] for n in LENSES]
        for n in LENSES:
            sc.element(n).params["peak_field"] = 0.
        sc.element(LENSES[0]).params["peak_field"] = self.b[0]*C1
        self.which = 3

    def use(self, k):
        self.sim.scope.element(LENSES[self.which]).params["peak_field"] = 0.
        self.which = k

    def set(self, p, i, m, u, f):
        sc = self.sim.scope
        z, g, a = p[:3]
        sc.element(LENSES[1]).params["peak_field"] = self.b[1]*f
        lens = sc.element(LENSES[self.which])
        lens.z = z*.001
        lens.params.update(half_width=a*.001, peak_field=m*g*self.b[self.which])
        for j, name in enumerate(BEAM):
            z, g, r = p[3+3*j:6+3*j]
            b = u*g*.001*np.exp(1j*math.radians(r)) if i == j else 0j
            e = sc.element(name)
            e.z = z*.001
            e.params.update(field_y=b.real, field_x=-b.imag)
        self.sim.refresh()

    def ray(self, p, i, m, u, cam=False, f=1.63):
        self.set(p, i, m, u, f)
        # On-axis up to the first dipole; C2 tail retained.
        r = Rays(.76, np.zeros((1, 4)), np.zeros(1), np.ones(1), np.zeros((1, 2)))
        xy = self.sim.trace(r, planes=[1.61 if cam else .9], apertures=False).states[0, 0]
        return complex(xy[0], xy[1])*1.e9

    def steer(self, p, i, m, y, cam=False, f=1.63):
        u = 7.
        for _ in range(4):
            v = self.ray(p, i, m, u, cam, f)
            u *= y/v
            if abs(y-v) < .0001:
                break
        return u

    def pupil(self, p, i, m, u, cam, f):
        self.set(p, i, m, u, f)
        r = self.sim.point_source_rays("c2_aperture", n_grid=1, n_rim=8)
        r.states[:, 2:] /= .999
        q = self.sim.trace(r, planes=[1.61 if cam else .9], apertures=False).states[0]
        return ((q[:, 0]+1j*q[:, 1])*1.e9)

    def focus(self, p, m, cam):
        # Radius of the on-axis footprint, signed across the crossover.
        def xy(f):
            v = self.pupil(p, 0, m, 0j, cam, f)
            return v[1]
        f = 1.45441 if cam else 1.63123
        for _ in range(3):
            y = xy(f)
            d = (xy(f+.0001) - y)*1.e4
            f -= (y/d).real
            if abs(y) < .05:
                break
        check(abs(xy(f)) < .5, "no optical focus")
        return f, abs(d)


PILOT, FULL = 90000, 210000


def uv(y):
    return np.array([y.real, y.imag])


def inv(q):
    """Left/below fraction -> signed displacement, in radii."""
    def g(x):
        return math.asin(x) + x*math.sqrt(max(0., 1.-x*x)) - math.pi*(.5-q)
    return brentq(g, -1., 1.)


def dose(current, n):
    for k in range(n, n+128):
        dt = QE*k/current
        if 0 < dt < 5 and current*dt/QE == k:
            return dt
    raise Reject("current range")


def fit(model, p0, data, off=False):
    # Each datum is a physical edge null, with its standard error in nm.
    def residual(p):
        return np.array([(uv(model.ray(p, i, m, u, cam, f))[a]-v)/sd
                         for i, m, u, cam, f, a, v, sd in data])
    p = p0.copy()
    step = np.diag(STEP)[3 if off else 0:]
    for _ in range(4):
        J = np.array([residual(p+h*.2)-residual(p-h*.2) for h in step]).T/.4
        pinv = np.linalg.pinv(J)
        dx = -pinv @ residual(p)
        check(np.max(abs(dx)) < 100, "unstable inversion")
        p += dx @ step
        if np.max(abs(dx)) < 1.e-5:
            break
    r = residual(p)
    check(np.max(abs(r)) < 4. and r@r < 23, "optics residual")
    return p, np.linalg.norm(step.T @ pinv, axis=1), float(r@r)


class Run:
    def __init__(self, col, model, tic, log):
        self.col, self.model, self.tic, self.log = col, model, tic, log
        self.n = 0
        self.data = []

    def shot(self, t):
        check(self.n < 198 and time.perf_counter()-self.tic < 560, "budget")
        self.n += 1
        return self.col.acquire(exposure_s=float(t), binning=16)

    def prepare(self, f):
        for n in BEAM:
            self.col.set_deflector(n, 0., 0.)
        self.col.set_lens(LENSES[1], f)
        self.cur = current = self.shot(1.e-10)["beam_current_A"]
        self.times = [dose(current, n) for n in (PILOT, FULL)]

    def read(self, i, u, X, cam, full=False):
        check(0 < abs(u) < 9.95, "kick range")
        self.col.set_deflector(BEAM[1-i], 0., 0.)
        self.col.set_deflector(BEAM[i], float(u.real), float(u.imag))
        h = self.shot(self.times[full])
        a = np.asarray(h["image"])
        n = h["electrons"]
        check(n == int(n) and n >= (FULL if full else PILOT), "dose")
        q = float(a.sum())/n
        if cam:
            check(q == 1., "lost charge")
            j = a.shape[0]//2
            return np.array([a[:, :j+round(X/PIX)].sum()/n, a[j:].sum()/n])
        return np.array([q])

    def pilot(self, p, i, m, cam, f, X, alpha, R):
        delta = 0j
        for goal, axes in edges(X, cam, m):
            u = self.model.steer(p, i, m, goal/(1+alpha), cam, f)
            q = self.read(i, u, X, cam)
            if min(q) < .012 or max(q) > .988:
                return None
            for a, v in zip(axes, q):
                delta += (1j**a)*inv(v)*R
        return alpha+delta/X

    def lock(self, p, i, m, cam, f, X, alpha, goal, axes, R):
        u = self.model.steer(p, i, m, goal/(1+alpha), cam, f)
        def shift(a):
            return complex(*a) if cam else a[0]*(1j**axes[0])
        def measure(v, full):
            q = self.read(i, v, X, cam, full)
            check(min(q) > .01 and max(q) < .99, "missed edge")
            return np.array([inv(z) for z in q])

        # Predict projected pupil widths and the even (coma) median shift.
        y = self.model.pupil(p, i, m, u, cam, f)
        y = np.c_[y.real, y.imag][:, list(axes)]
        plus, minus = y[1:5]-y[0], y[5:9]-y[0]
        v, w = .5*(plus-minus), .5*(plus+minus)
        width = np.hypot(v[0], v[2])
        # The median chord has <t^2>=1/3 along the perpendicular.
        cos2 = (v[2]**2-v[0]**2)/width**2
        sin2 = -2*v[0]*v[2]/width**2
        bias = (w[0]+w[2]+cos2*(w[0]-w[2])+sin2*(w[1]-w[3]))/6.
        check(min(width) > .4*R and max(width) < 2.5*R, "spot size")

        for _ in range(3):
            q = measure(u, False)
            u *= 1-shift(width*q)/X
            if max(abs(q)) < .22:
                break
        # Fresh symmetric triplet. Estimate rather than assume the edge slope.
        d = .14*width
        y = np.array([measure(u*(1+s*shift(d)/X), True) for s in (-1, 0, 1)])
        s = .5*(y[2]-y[0])
        check(min(s) > .075 and max(s) < .28 and max(abs(y[1])) < .055,
              "split slope or centering")
        check(max(abs(y[0]+y[2]-2*y[1])) < .022, "split consistency")
        c = d*y.mean(0)/s
        for j, a in enumerate(axes):
            # Each boundary gives one scalar equation at its own null.
            u0 = u*(1-shift(c)/X)
            se = .79*d[j]/s[j]/math.sqrt(3*FULL)
            sd = math.hypot(se, .08 if cam else .015)
            val = uv(goal)[a]-bias[j]
            self.data.append((i, m, u0, cam, f, a, val, sd))
            if self.log:
                self.log(f"{self.n}: cam={int(cam)} e={m:g} i={i} a={a}: "
                         f"W={d[j]/s[j]:.2f} b={bias[j]:+.4f} se={sd:.4f} nm")

    def group(self, p, m, cam=False):
        self.col.set_specimen(not cam)
        self.col.set_lens(MINI, m)
        f, d = self.model.focus(p, m, cam)
        R0, R = (1400., 85.) if cam else (78., 15.)
        f0, f1 = f+R0/d, f+R/d
        self.prepare(f0)
        plans = []
        for i in range(2):
            per = PIX if cam else G
            X = round(abs(self.model.ray(p, i, m, 8, cam, f1))/per)*per
            if cam:
                a = 0j
            else:
                a = self.pilot(p, i, m, cam, f0, 75*G, 0j, R0)
                if a is None:
                    a = self.pilot(p, i, m, cam, f0, 27*G, 0j, R0)
                check(a is not None and abs(a) < .004, "grating pilot")
            b = self.pilot(p, i, m, cam, f0, X, a, R0)
            check(b is not None and abs((b-a)*X) < R0, "inconsistent pilot")
            plans.append((i, X, b))
        self.prepare(f1)
        for i, X, b in plans:
            for goal, axes in edges(X, cam, m):
                self.lock(p, i, m, cam, f1, X, b, goal, axes, R)


def edges(X, cam, m):
    # On either grating boundary put the unused coordinate midway in a gap.
    if cam:
        return [(complex(X), (0, 1))]
    a = [(X-.325j*G, (0,))]
    if m:
        a.append((complex(X-.325*G), (1,)))
    return a



# ---- Isolated, high-excitation camera images of the source -----------------


def aim(model, p, i, m, X, f):
    """Invert the on-axis transfer first. Stay on the low-angle branch."""
    u = .25
    for _ in range(7):
        y = model.ray(p, i, m, u, True, f)
        check(abs(y) > 1000., "weak transfer")
        u *= X/y
        if abs(y-X) < .04:
            break
    check(abs(u) < 9.7 and abs(X-y) < 5., "steering transfer")
    return u


def close_focus(model, p, m, u, f, iters=4):
    # Least confusion for upper coil. The other arm has nearly the same height.
    def image(t):
        q = model.pupil(p, 0, m, u, True, t)
        return (q[1:5]-q[5:])*0.5
    for _ in range(iters):
        y = image(f)
        d = (image(f+.00004)-y)/.00004
        df = np.vdot(d, y).real/np.vdot(d, d).real
        f -= df
        check(1.3 < f < 1.8, "C2")
        if abs(df) < 1.e-7:
            break
    return f, float(np.linalg.norm(d)/2)


def rms_spot(model, p, i, m, u, f):
    """RMS sizes from pupil, source ellipse and energy dispersion in quadrature."""
    model.set(p, i, m, u, f)
    rs = model.sim
    def rays(x,y):
        q = rs.point_source_rays("c2_aperture", n_grid=1, n_rim=4, source_xy=(x,y))
        return q.states
    sig = 15.e-9/2.3548
    r = np.vstack([rays(0., 0.), rays(sig, 0.)[0], rays(0., sig)[0], np.zeros(4)])
    v = Rays(0., r, np.array([0.]*7+[.8/2.3548]), np.ones(8), np.zeros((8,2)))
    y = rs.trace(v, planes=[1.61], apertures=False).states[0, :, :2]*1e9
    a = (y[1:3]-y[3:5])/4.
    return np.linalg.norm(np.vstack([a, y[5:]-y[0]]), axis=0)


def camera_fit(model, p, m, us, f, X, errors):
    def g(x):
        return np.concatenate([uv(model.ray(x, j, m, u, True, f)-X)
                               for j, u in enumerate(us)])
    step = np.diag(STEP)[:3]
    p = p.copy()
    for _ in range(4):
        J = np.array([g(p+.2*h)-g(p-.2*h) for h in step]).T/.4
        pinv = np.linalg.pinv(J/errors[:,None])
        dp = -pinv@(g(p)/errors)
        check(max(abs(dp)) < 90, "camera unstable")
        p += dp @ step
        if max(abs(dp)) < .0001:
            break
    return p, STEP[:3]*np.linalg.norm(pinv, axis=1), float(np.linalg.norm(g(p)/errors))


def relay(run, k, beam, est):
    """Measure the three thick-lens coordinates; only report g and a."""
    col, model = run.col, run.model
    model.use(k)
    name = LENSES[k]
    p0 = beam.copy()
    p0[:3] = [est[name][key][0] for key in KEYS]
    prior = np.array([est[name][key][1] for key in KEYS])
    # q = K a B. High excitation increases both rotation and radial transfer.
    q = [.68,.99,.74,.74,.65][k-4]
    m = min(1.975, q/(.238020683111*p0[2]*p0[1]*model.b[k]))
    col.set_lens(name, m)
    col.set_specimen(False)
    f0 = [1.632,1.543,1.515,1.505,1.493][k-4]
    X = 100*PIX
    us = [aim(model,p0,i,m,X,f0) for i in range(2)]
    f, d = close_focus(model, p0, m, us[0], f0)
    if run.log:
        run.log(f"{name} m={m:.4f} f={f:.6f} |u|={abs(us[0]):.3f},{abs(us[1]):.3f}")

    def read(i, u, n=0):
        check(abs(u) < 9.95, "relay kick")
        col.set_deflector(BEAM[1-i], 0., 0.)
        col.set_deflector(BEAM[i], float(u.real), float(u.imag))
        h = run.shot(dose(run.cur,n) if n else 1850*QE/run.cur)
        run.cur = h["beam_current_A"]
        a = np.asarray(h["image"])
        N = float(a.sum())
        j = a.shape[0]//2
        if n:
            check(h["electrons"] == int(h["electrons"]), "relay dose")
        if n > 8192 and N == h["electrons"]:
            run.matches += 1
        check(abs(N-h["electrons"]) < 7*math.sqrt(h["electrons"]), "charge loss")
        return np.array([a[:, :j+round(X/PIX)].sum()/N, a[j:].sum()/N])

    def adjust(u, dy):
        return u*(1.-complex(*dy)/X)

    # Approach the sharp split using successively smaller C2 defocus discs.
    for radius in (105000., 19000., 3400.):
        ff = f+radius/d
        col.set_lens(LENSES[1], ff)
        for i in range(2):
            for _ in range(3):
                q = read(i, us[i])
                check(min(q) > .001 and max(q) < .999, "coarse saturation")
                dy = np.array([inv(v) for v in q])
                us[i] = adjust(us[i], dy*radius)
                if max(abs(dy)) < .60:
                    break

    pt, _, _ = camera_fit(model, p0, m, us, ff, X, np.full(4,150.))
    check(abs(pt[0]-p0[0]) < .7, "coarse z")
    f, d = close_focus(model, pt, m, us[0], f, 3)
    col.set_lens(LENSES[1], f)
    run.matches = 0
    noise = []
    for i in range(2):
        widths = rms_spot(model, pt, i, m, us[i], f)
        check(min(widths)>25. and max(widths)<1500., "camera spot")
        for _ in range(6):
            q = read(i, us[i])
            z = -ndtri(np.clip(q, .002, .998))
            us[i] = adjust(us[i], widths*z)
            if max(abs(z)) < .35:
                break
        check(max(abs(z)) < .75, "pilot centering")
        h = .44*widths
        # At least one above-cap shot tests for an interpolated image
        # (exact charge) rather than direct rays resampled with Poisson noise.
        N = 56000 if k == 4 else (64000 if k == 5 else 3500)
        pair = np.array([-ndtri(read(i, adjust(us[i], -s*h),
                            64000 if i==0 and s<0 and k>5 else N))
                         for s in (-1., 1.)])
        slope = .5*(pair[1]-pair[0])
        delta = pair.mean(0)
        if run.log:
            run.log(f"{run.n} i={i} W={widths.round(1)} slope={slope.round(3)} "
                    f"a={delta.round(3)} matches={run.matches}")
        check(min(slope)>.15 and max(slope)<.80 and max(abs(delta)) < .25,
              "relay split")
        us[i] = adjust(us[i], h*delta/slope)
        n_eff = 7100 if k==5 else N
        noise.extend(h/slope*.98/math.sqrt(n_eff))

    col.set_lens(name, 0.)
    # Camera-plane allowances in nm. Do not try to predict map residuals.
    mapped = run.matches >= (2 if k <= 5 else 1)
    floor = 3.8 if k==4 else (200. if mapped else 2.4)
    err = np.hypot(noise, floor)
    p, se, r = camera_fit(model, p0, m, us, f, X, err)
    if run.log:
        run.log(f"{name} diff={np.round((p-p0)[:3]/prior,3)} se={np.round(se*1e6,3)} r={r:.2f}")
    check(r < 5. and np.all(abs((p-p0)[:3])<6*np.hypot(prior,se)), "relay residual or prior")
    return p[:3], se, r, mapped


def post_step(col, sub, log=print):
    """Return a deep copy; all 13 target rows commit together or none."""
    tic = time.perf_counter()
    out = copy.deepcopy(sub)
    est = out["estimates"]
    rows = {MINI+"."+k: dict(old=est[MINI][k], new=est[MINI][k]) for k in KEYS}
    more = (4, 5, 6, 7, 8)
    for k in more:
        name = LENSES[k]
        for key in KEYS[1:]:
            x = est[name][key]
            rows[name+"."+key] = dict(old=x,new=x)
    added, diag = {}, {}
    run, fail, chi = None, "", None
    try:
        check(col.state()["level"] == "L2", "level")
        nom = col.nominal()
        p0, sig = vector(est, 0), vector(est, 1)
        run = Run(col, Model(nom), tic, log)
        col.set_specimen(False)
        col.set_ht_offset(0.)
        for n in LENSES:
            col.set_lens(n, 0.)
        for n in COILS:
            col.set_deflector(n, 0., 0.)
        col.set_lens(LENSES[0], C1)
        run.group(p0, 0., True)
        run.group(p0, 0.)
        p, _, _ = fit(run.model, p0, run.data, True)
        check(max(abs(p-p0)/sig) < 6, "steering prior")
        run.group(p, 2.)
        p, sd, chi = fit(run.model, p, run.data)
        check(max(abs(p-p0)/sig) < 6, "solution vs input")
        prior = nom[MINI]
        mu = np.array([prior[k] for k in KEYS])
        scale = np.array([2., .05, .15*mu[2]])
        check(np.all(abs(p[:3]-mu) <= 2.5*scale+4*sd[:3]) and
              np.all(sd[:3] < .25*sig[:3]), "prior or precision")
        col.set_lens(MINI, 0.)
        for k in more:
            x, se, r, mapped = relay(run, k, p, est)
            name = LENSES[k]
            diag[name] = dict(residual=r, mapped=mapped)
            a = nom[name]["half_width_mm"]
            check(abs(x[1]-1) <= .125+4*se[1] and abs(x[2]-a) <= .375*a+4*se[2] and
                  all(se[j] < .6*est[name][KEYS[j]][1] for j in (1,2)), "relay precision")
            for j in (1, 2):
                added[LENSES[k],KEYS[j]] = [float(x[j]),float(se[j])]
    except (Reject, ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        fail = str(exc) or "optics"
        if log:
            log("rollback: "+fail)
    else:
        for j, k in enumerate(KEYS):
            new = [float(p[j]), float(sd[j])]
            rows[MINI+"."+k]["new"] = est[MINI][k] = new
        for (name,key), new in added.items():
            rows[name+"."+key]["new"] = est[name][key] = new
    return out, dict(n_acquire=run.n if run else 0, seconds=time.perf_counter()-tic,
                     guard_fired=bool(fail), reason=fail, rows=rows, chi2=chi, camera=diag)
