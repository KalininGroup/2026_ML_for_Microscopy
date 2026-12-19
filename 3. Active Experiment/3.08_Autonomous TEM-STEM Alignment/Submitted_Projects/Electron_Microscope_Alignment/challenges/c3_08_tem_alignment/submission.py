"""Challenge 3.8 submission: align(tem, task).

Corrector: take Ronchigrams at known defocus steps, get a coarse estimate of the 10 hidden aberrations from a network
trained on random simulated films, refine film, aberrations and specimen drift together by physics (drift_solver.py), correct. The fit residual says whether to trust the answer; if not, more starts are tried.
Time: the scorer reads the microscope as it stands when the time is over. So every better answer is set at once, beginning with the network's, and the fits are cut
to the speed of this computer, measured on the spot.
TEM focus: the public example algorithm, then a correction of its constant focus error (refine).
"""
import hashlib
import importlib.util
import math
import sys
import time
from pathlib import Path

T0 = time.time()      # the scorer's clock has just started: it loads this file again for every case
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OFFS = (-300, -200, -100, -50, 50, 100, 200, 300)
EXTRA = (-250, -150, -25, 0, 25, 150, 250, 350)
GOOD = .18         # share of the images' contrast left unexplained, below which a fit is taken as solved (0.012 on TEM-view's strong film; a real film can be 30 times weaker)
CLEAN = .13         # the same share, above which a longer fit that includes a spread of focus is tried (ideal carbon ends at 0.09; 30 s on a GPU, never on a CPU)
BUDGET_S = 270       # the scorer stops an episode at 300 s (corrector)
SECOND_S = 45        # seconds of it kept for the second round of a weak film on a GPU (it takes 5 to 35 s)
WINDOWS = (2, 4, 8)  # on a GPU, after a failed first fit: half-widths of the groups of images on which the movement is measured
SCOUT = 80           # steps for each group
PASSES = 2           # whole fits with the measured movement as the start
FROM = 2             # starts of the fit with a spread of focus after a failed first fit: the network's estimate, the failed answer
FINE = 5             # focus values in the average of the last polish with a spread of focus
NEAR = (25, 36, 46, 57, 68, 79, 89, 100)      # focus steps (nm, both signs) of the second round: the beam then lights less than the 9.9 nm of film that the model has
WEAK = .03           # contrast of the images below which a second round is made (TEM-view's film 0.066, 3 nm of carbon 0.002)
MOVING = .25         # share left unexplained in the second round, above which a movement of the film is measured
SOLVED = .45         # share left unexplained in the second round, above which its answer is not used
FEW = 30             # a fit with fewer steps per cone than this is not worth starting again
WEIGHTS = HERE / "coarse8.pt"      # the network, 46 MB
SHA256 = "f8487f5abb214583c203da9296a078b43ca055a6287bffe8f06c700b62b770c9"


def weights_problem():
    """Empty if the weights are there and complete, otherwise what is wrong."""
    if not WEIGHTS.exists(): return f"{WEIGHTS.name} is missing: put it next to {Path(__file__).name} (see README.md). Without it only the TEM focus task works"
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256: return f"{WEIGHTS.name} is not the published file (wrong checksum): copy it again, or change SHA256 if you trained your own"
    return ""


if weights_problem(): print("WARNING:", weights_problem(), file=sys.stderr, flush=True)


def _polar(x, y, n):
    return math.hypot(x, y), math.degrees(math.atan2(y, x)) / n


def _apply(tem, p):
    """Set the knobs to minus the estimated misalignment p."""
    c1, c3, *v = [-float(a) for a in p[:10]]
    a1, b2, a2, a3 = _polar(v[0], v[1], 2), _polar(v[2], v[3], 1), _polar(v[4], v[5], 3), _polar(v[6], v[7], 4)
    tem.set(defocus_nm=c1)
    tem.aberrations(Cs_um=c3, A1=a1, B2=b2, A2=a2, A3=a3)


def corrector(tem, log=None, star=False):
    if weights_problem(): raise FileNotFoundError(weights_problem())
    import torch
    from model import Net
    from ronch_sim import standardise
    from drift_solver import DriftSolver
    end = max(T0, time.time() - 30) + BUDGET_S      # 30: time to load the libraries, if this file was loaded long ago
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = DriftSolver(dev, star)      # star: one more aberration, for microscopes that have it (independent_test.py)
    take = lambda o: (tem.set(defocus_nm=o), torch.tensor(tem.acquire().arrays["pattern"], dtype=torch.float32, device=dev))[1]
    tem.aberrations(Cs_um=0)
    imgs = torch.stack([take(o) for o in OFFS + EXTRA])
    knobs = torch.zeros(len(imgs), len(S.unit), device=dev); knobs[:, 0] = torch.tensor(OFFS + EXTRA, dtype=torch.float32)
    ck = torch.load(WEIGHTS, map_location=dev, weights_only=True); net = Net(len(OFFS)).to(dev).eval(); net.load_state_dict(ck["net"])
    with torch.no_grad():
        m = torch.asinh(net(standardise(imgs[None, :len(OFFS)], S.sim.mask))[0]) * S.prior[:10]
        m = torch.cat([m, m.new_zeros(1, len(S.unit) - 10)], 1)
        signal = float(imgs.clamp(min=0).sqrt()[:, S.sim.mask].var(1).mean())      # contrast of the images: 0.066 for TEM-view's film, 0.002 for 3 nm of carbon atoms
    good, weak = GOOD * signal, min(1., signal / .06); last = end
    if dev == "cuda" and signal < WEAK: end -= SECOND_S
    scale = dict(film_lr=.03 * math.sqrt(weak), ridge=3e-4 * weak)                   # a weak film needs smaller steps and a weaker pull to the starting point, or the fit misses the right answer
    _apply(tem, m[0] / S.unit)                           # a rough answer is better than none
    for n in (1, 3): S.fit(imgs, knobs, m / S.unit, radii=(.010,), steps=n)      # a trial: how fast is this computer? (the first step is always slow)
    best, film, move, res, blur = None, None, None, float("inf"), None; torch.manual_seed(0); CONES = (.010, .015, .020, .027, .035, .045); done = []
    gpu = dev == "cuda"      # the steps for weak films below need one: they are 5 times slower

    def keep(p, r, f, i=0, limit=1., spread=False):
        """Take start i of a fit as the best answer if its misfit is below limit times the best so far."""
        nonlocal best, film, move, res, blur
        if log is not None: log.append((spread and "focus spread %.1f nm" % float(S.spread[i]) or "fit", float(r[i])))
        if float(r[i]) < limit * res: best, film, move, res, blur = p[i], f[i:i + 1], tuple(q[i:i + 1] for q in S.last), float(r[i]), float(S.spread[i]) if spread else None

    def focus_spread(starts):
        """A spread of focus (the beam's energies are not all equal) is fitted too, from a small cone again. Each image is then an average over 5 focus values,
        which also smooths the search: on weak films this fit finds the answer where the plain one stops at a wrong one, whether there is a spread or not."""
        for start in starts[:FROM]:
            p, r, f = S.fit(imgs, knobs, start, prior=.5, radii=CONES, steps=100, lr=.3, **scale, spread=4., v0=move, until=end); done.append(1); keep(p, r, f, limit=.8, spread=True)
            if res < good: break

    def movement():
        """The film may move from one image to the next. With atoms as the only detail, a fit over all 16 images feels the velocity only if it starts within
        about 0.1 A per image of it. So it is measured first on the 4 images in the middle of the series (which move little against each other), then on 8, then on
        all, in the small cone; then the whole fit is repeated with that velocity as the start."""
        k = len(knobs); v = torch.zeros(1, 2, device=dev)
        for h in WINDOWS:
            i = slice(k // 2 - h, k // 2 + h); S.fit(imgs[i], knobs[i], m / S.unit, prior=.5, radii=(.010,), steps=SCOUT, lr=.3, **scale, v0=(v, torch.zeros(1, 2 * h, 2, device=dev)), until=end); v = S.last[0]
        if log is not None: log.append(("movement %.2f %.2f A" % tuple(v[0].tolist()), 0.))
        if float(v.norm()) < .03: return
        for _ in range(PASSES):      # a pass that fails still brings the velocity nearer
            p, r, f = S.fit(imgs, knobs, m / S.unit, prior=.5, radii=CONES, steps=100, lr=.3, **scale, v0=(v, torch.zeros(1, k, 2, device=dev)), until=end); v = S.last[0]; keep(p, r, f)
            if res < good: break

    for spread in (0., .08, .12, .2, .3):              # first the network's estimate, then starts scattered around it
        wide = gpu and spread > 0                      # on a GPU the later starts are fitted with the spread of focus, around the movement already found
        b = 1 if spread == 0 else 2 if wide else 1
        left = end - time.time()
        if spread and left < 8 * FEW * S.pace * b * len(knobs): break
        p0 = (m + torch.randn(b, len(S.unit), device=dev) * S.prior * spread) / S.unit
        v0 = None if spread == 0 else (move[0] + torch.randn(b, 2, device=dev) * .1 if wide else torch.randn(b, 2, device=dev) * .6, torch.zeros(b, len(knobs), 2, device=dev))      # A per image
        p, r, f = S.fit(imgs, knobs, p0, prior=.5, radii=CONES, steps=100, lr=.3, **scale, b=b, v0=v0, spread=4. if wide else None,
                        until=end - .25 * left, report=None if spread else lambda r, q: _apply(tem, q) if r >= .02 else None)      # a quarter of the time is kept for the polish; cones below 20 mrad are still worse than the network
        if log is not None: log.append((spread, 0.))
        keep(p, r, f, int(r.argmin()), spread=wide)
        _apply(tem, best)
        if res < good: break
        if not spread and gpu: movement(); _apply(tem, best)        # before other starts: movement and spread of focus make every plain start fail
        if res < good: break
        if not spread and gpu: focus_spread((m / S.unit, best[None])); _apply(tem, best)      # after a failed fit its answer may be far: the network's estimate first
        if res < good: break
    # polish at full aperture, starting from the film already found
    p, r, f = S.fit(imgs, knobs, best[None], prior=.1, radii=(.045, .045), steps=200, lr=.05, **scale, film0=film, v0=move, until=end); keep(p, r, f)
    if res > CLEAN * signal and gpu and not done: focus_spread((best[None],))      # something the model leaves out
    if blur:      # the answer comes from a fit with a spread of focus: polish it with the spread too
        p, r, f = S.fit(imgs, knobs, best[None], prior=.1, radii=(.045, .045), steps=200, lr=.05, **scale, film0=film, v0=move, spread=blur, nodes=FINE, until=end); keep(p, r, f, spread=True)
    _apply(tem, best)
    if signal < WEAK and (gpu or last - time.time() > 60): best = second_round(tem, S, best, last, log)
    return m / S.unit, best, res


def second_round(tem, S, best, end, log=None):
    """Measure again after the correction. In the first round the beam, far from focus, lights up to 31 nm of film, but the model has a film of 9.9 nm that repeats: if the real one
    does not repeat, the answer is slightly wrong. Now that the aberrations are small, 16 new images close to focus light less than 9 nm, and the model is right. The fit starts at zero,
    with an unknown film; nothing of the first round is used but the knobs it has set."""
    import torch
    offs = [-o for o in NEAR[::-1]] + list(NEAR); c1 = -float(best[0]); imgs = []
    for o in offs: tem.set(defocus_nm=c1 + o); imgs.append(torch.tensor(tem.acquire().arrays["pattern"], dtype=torch.float32, device=S.dev))
    tem.set(defocus_nm=c1); imgs = torch.stack(imgs); knobs = torch.zeros(len(offs), len(S.unit), device=S.dev); knobs[:, 0] = torch.tensor(offs, dtype=torch.float32)
    signal = float(imgs.clamp(min=0).sqrt()[:, S.sim.mask].var(1).mean()); weak = min(1., signal / .06)
    k = len(offs); zero = torch.zeros(1, len(S.unit), device=S.dev); still = torch.zeros(1, 2, device=S.dev); how = dict(prior=.5, lr=.3, film_lr=.03 * math.sqrt(weak), ridge=3e-4 * weak, until=end)
    fit = lambda v, **kw: S.fit(imgs, knobs, zero, radii=(.010, .015, .020, .027, .035, .045), steps=100, v0=(v, torch.zeros(1, k, 2, device=S.dev)), **how, **kw)
    p, res = zero, float("inf")

    def keep(name, q, r):
        nonlocal p, res
        if log is not None: log.append((f"second round, {name}", float(r[0]) / signal))
        if float(r[0]) < res: p, res = q, float(r[0])

    keep("film at rest", *fit(still)[:2])
    if res > MOVING * signal:      # the film may move: measure it on the middle images first, as in the first round
        v = still
        for h in WINDOWS: i = slice(k // 2 - h, k // 2 + h); S.fit(imgs[i], knobs[i], zero, radii=(.010,), steps=SCOUT, v0=(v, torch.zeros(1, 2 * h, 2, device=S.dev)), **how); v = S.last[0]
        if log is not None: log.append(("movement %.2f %.2f A" % tuple(v[0].tolist()), 0.))
        for _ in range(PASSES if float(v.norm()) > .03 else 0):
            keep("movement", *fit(v)[:2]); v = S.last[0]
            if res < MOVING * signal: break
    if log is not None: log.append(("second round", res / signal))
    if res > SOLVED * signal: return best      # no fit explains the images: keep the first answer
    _apply(tem, best + p[0]); return best + p[0]


def refine(tem, target, start, steps=(-120, -150, -200), other=(.6, .8, 1.)):
    """The public algorithm ends 1.3 nm too far, always on the same side: its fit leaves out the amplitude contrast of the specimen. Three more images,
    further from focus where the rings are many, are fitted with ctf.py (rings with amplitude contrast, every pixel of the spectrum), and the last step is taken.
    The knob has a limited range. If it has no room for two of the steps under focus, the three images are taken on the other side of focus, where it then has 150 nm or more."""
    import numpy as np
    from scipy.optimize import minimize
    from ctf import Fit
    k0, est = tem.state()["defocus_nm"], []

    def room(s): tem.set(defocus_nm=k0 + s); t = tem.state()["defocus_nm"] - k0; tem.set(defocus_nm=k0); return t      # the step the knob can really make, read back; no image is taken
    if sum(abs(room(s) - s) <= 1 for s in steps) < 2: most = room(200); steps = [most * f for f in other]
    for s in steps:
        if time.time() - start > 70: break      # the scorer stops an episode at 120 s (TEM focus)
        tem.set(defocus_nm=k0 + s); t = tem.state()["defocus_nm"] - k0
        if abs(t - s) > 1: continue      # end of the knob's range: an image nearer to focus has too few rings for this
        q = tem.acquire(); tem.set(defocus_nm=k0); c = q.calibration; f = Fit(np.asarray(q.image, float), c["pixel_A"]); x = np.array([target + s, 0., 0.])
        for fun, d in ((f.cost, 6.), (f.whittle, 2.)): x = minimize(fun, x, method="Nelder-Mead", options=dict(initial_simplex=x + np.r_[np.zeros((1, 3)), d * np.eye(3)], xatol=.02, fatol=1e-7, maxfev=160)).x
        est.append(x - [s, 0, 0])
    if len(est) < 2: tem.set(defocus_nm=k0); return
    m = np.median(est, 0); spread = np.ptp(est, 0).max(); tem.set(defocus_nm=k0)
    if spread > 4 or abs(m[0] - target) > 10: return      # the three images disagree: leave the public result as it is
    tem.set(defocus_nm=k0 + target - m[0])      # astigmatism is left as the public algorithm found it: ours was not better


def align(tem, task):
    start = max(T0, time.time() - 30)      # as in corrector: the time to load the libraries is counted, not what ran before in the same program
    if task["id"] == "corrector-ronch":
        corrector(tem)
    else:
        spec = importlib.util.spec_from_file_location("base", HERE / "tem_focus.py"); base = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(base); base.align(tem, task)
        refine(tem, task["target"]["df_true_nm"], start)
