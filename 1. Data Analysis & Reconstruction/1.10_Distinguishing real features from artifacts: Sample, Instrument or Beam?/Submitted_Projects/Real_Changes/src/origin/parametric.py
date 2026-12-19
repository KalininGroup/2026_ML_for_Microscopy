"""The method ([filters] compare = "parametric"): turn one frame into the other with a few NAMED transformations.

For every pair of frames (i, j), frame i is changed by ONE transformation T that is a linear combination of named
kernels, all applied after the same small extra shift (dx, dy) on top of the logged stage move:

    T(I_i) = offset + a_identity * I_i + a_blur * Gauss(radius) * I_i
             + a_astigmatism * Gauss(angle, width, length) * I_i + a_smear * Line(length, angle) * I_i

(* = convolution, I_i already moved by the stage log + (dx, dy)). The strengths a_* and the offset are linear and are
solved by least squares for given shape parameters (with the same noise ridge as the free 11 x 11 filter, so that a
strength never just amplifies noise); the shape parameters (dx, dy, radius, astigmatism angle/width/length, smear
length/angle) are found by a bounded optimiser around the least squares ("variable projection"). The strengths are
free in sign: a negative blur strength is a sharpening (unsharp mask), which the transformation needs when frame i
is the blurrier one. Contrast = the sum of the strengths.

The kernels are written in Fourier space (Gauss: exp(-2 pi^2 sigma^2 f^2); line of length L: sinc(L f.u)), so a
kernel has no fixed size; frame i is padded by reflection before filtering.

Similarity of T(I_i) and I_j: 1 - (Var(T(I_i) - I_j) - noise of both) / pattern of I_j, clipped to 0..1, with the
noise T(I_i) carries = noise * sum(kernel^2); this is origin.filters._unexplained, the measure of the per-pair method.
The pair is made symmetric by fitting both directions (i -> j and j -> i) and taking the MEAN of the two
unexplained shares. There is one transformation per pair: the same list goes into "free" and "smear"
(see origin.evidence.measure), "patch" is its worst patch, and the fitted parameters are saved per pair.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from origin.evidence import pairs
from origin.filters import low_pass
from origin.frames import Series, displacement_peaks

PAD = 16                       # pixels of reflection around each frame, so wide kernels do not wrap around
REACH = 5                      # border kept free of the frame edge, as for the 11 x 11 filter
NAMES = ("dx", "dy", "blur_radius", "astigmatism_angle", "astigmatism_width", "astigmatism_length",
         "smear_length", "smear_angle")
STRENGTHS = ("identity", "blur", "astigmatism", "smear")


def _bounds(allowed: float) -> list[tuple[float, float]]:
    """Shift within the stage readout tolerance of the logged move; kernel sizes in pixels (sigma; full line)."""
    return [(-allowed, allowed), (-allowed, allowed), (0.3, 4.0), (-np.pi, 2 * np.pi), (0.3, 6.0), (0.3, 6.0),
            (0.0, 8.0), (-np.pi, 2 * np.pi)]


def _transfer(p: np.ndarray, fx: np.ndarray, fy: np.ndarray) -> list[np.ndarray]:
    """Fourier transforms of the four named kernels (identity, blur, astigmatism, smear) for shape parameters p."""
    _, _, radius, a_angle, width, length, smear_length, s_angle = p
    along = fx * np.cos(a_angle) + fy * np.sin(a_angle)
    across = -fx * np.sin(a_angle) + fy * np.cos(a_angle)
    f2 = fx ** 2 + fy ** 2
    return [np.ones_like(f2), np.exp(-2 * np.pi ** 2 * radius ** 2 * f2),
            np.exp(-2 * np.pi ** 2 * (length ** 2 * along ** 2 + width ** 2 * across ** 2)),
            np.sinc(smear_length * (fx * np.cos(s_angle) + fy * np.sin(s_angle)))]


class PairFit:
    """Everything fixed while one frame is fitted onto another: the padded source in Fourier space, the target."""

    def __init__(self, source: np.ndarray, target: np.ndarray, logged: np.ndarray, allowed: float, noise: float):
        n = source.shape[0]
        self.size = n + 2 * PAD
        self.spectrum = np.fft.rfft2(np.pad(source, PAD, mode="reflect"))
        self.fy = np.fft.fftfreq(self.size)[:, None]
        self.fx = np.fft.rfftfreq(self.size)[None, :]
        self.logged, self.allowed, self.noise = np.asarray(logged, float), allowed, noise
        m = int(np.ceil(np.abs(self.logged).max() + allowed)) + REACH + 1
        self.cut = np.s_[PAD + m:PAD + n - m, PAD + m:PAD + n - m]
        self.target = target[m:n - m, m:n - m]
        self.y = self.target.ravel() - self.target.mean()

    def columns(self, p: np.ndarray) -> np.ndarray:
        """Frame i moved by the logged move + (dx, dy), then filtered by each named kernel: one column each."""
        dx, dy = self.logged + p[:2]
        ramp = self.spectrum * np.exp(-2j * np.pi * (self.fx * dx + self.fy * dy))
        cols = [np.fft.irfft2(ramp * h, (self.size, self.size))[self.cut].ravel() for h in
                _transfer(p, self.fx, self.fy)]
        return np.stack(cols, 1)

    def strengths(self, X: np.ndarray) -> np.ndarray:
        """Least squares strengths (means removed = free offset), with the noise ridge of the free filter."""
        Xc = X - X.mean(0)
        A = Xc.T @ Xc
        A[np.diag_indices(len(A))] += self.noise * len(self.y)
        return np.linalg.solve(A, Xc.T @ self.y)

    def misfit(self, p: np.ndarray) -> float:
        X = self.columns(p)
        left = self.y - (X - X.mean(0)) @ self.strengths(X)
        return float(left @ left)

    def fit(self, start_shift: np.ndarray, iterations: int) -> np.ndarray:
        """Coarse grid for the angles and sizes, then a bounded local search over all shape parameters."""
        p = np.array([*start_shift, 1.0, 0.0, 0.7, 2.0, 0.0, 0.0])
        for angle in np.arange(12) * np.pi / 12:                     # the smear's direction and length
            for smear_length in (2.0, 5.0):
                trial = p.copy()
                trial[6:] = smear_length, angle
                p = min((p, trial), key=self.misfit)
        for angle in np.arange(4) * np.pi / 4:                       # the astigmatism's direction and elongation
            for width, length in ((0.7, 2.0), (1.0, 4.0)):
                trial = p.copy()
                trial[3:6] = angle, width, length
                p = min((p, trial), key=self.misfit)
        found = minimize(self.misfit, p, method="Powell", bounds=_bounds(self.allowed),
                         options=dict(maxfev=iterations, xtol=1e-2, ftol=1e-4))
        return found.x

    def kernel_energy(self, p: np.ndarray, a: np.ndarray) -> float:
        """Sum of the squared weights of the whole kernel (Parseval), for the noise that T(I_i) carries."""
        fy, fx = np.fft.fftfreq(self.size)[:, None], np.fft.fftfreq(self.size)[None, :]
        h = sum(s * t for s, t in zip(a, _transfer(p, fx, fy)))
        return float((np.abs(h) ** 2).mean())


def _named(p: np.ndarray, a: np.ndarray, offset: float) -> dict:
    """The fitted transformation with names; astigmatism length >= width, angles in [0, pi)."""
    p = p.copy()
    if p[4] > p[5]:
        p[4], p[5], p[3] = p[5], p[4], p[3] + np.pi / 2
    p[3], p[7] = p[3] % np.pi, p[7] % np.pi
    out = {k: round(float(v), 4) for k, v in zip(NAMES, p)}
    out |= {k: round(float(v), 4) for k, v in zip(STRENGTHS, a)}
    return out | dict(offset=round(float(offset), 4), contrast=round(float(a.sum()), 4))


def _one_way(source, target, logged, start, allowed, noise, cfg) -> tuple[float, float, dict]:
    """Fit T so that T(source) matches target; the unexplained share, its worst patch, the named parameters."""
    fit = PairFit(source, target, logged, allowed, noise)
    p = fit.fit(start - logged, cfg.get("parametric_iterations", 300))
    X = fit.columns(p)
    a = fit.strengths(X)
    moved = (X - X.mean(0)) @ a
    noise_moved = noise * fit.kernel_energy(p, a)
    offset = float(fit.target.mean() - (X.mean(0) @ a))
    d = moved - fit.y
    # the target's pattern, as in origin.filters._unexplained (the per-pair measure): least squares shrinks T(I_i)
    # when the match is poor, and the mean pattern of both frames (origin.restore.compare) would then exceed 1
    pattern = fit.y.var() - noise
    named = _named(p, a, offset)
    if pattern < 5 * noise * np.sqrt(2 / d.size):
        return 0.0, 0.0, named | dict(unexplained=0.0)         # both frames only noise: nothing to explain
    share = lambda v: float(np.clip((v - noise_moved - noise) / pattern, 0, 1))
    everywhere = share(d.var())
    worst = share(gaussian_filter(d.reshape(fit.target.shape) ** 2, cfg["patch_px"], mode="reflect").max())
    return everywhere, worst, named | dict(unexplained=round(everywhere, 4))


def parametric_changes(s: Series, stage: dict, cfg: dict) -> dict:
    """free (= smear), patch and the fitted named parameters (both directions) for every pair of frames."""
    q = low_pass(s, cfg["keep_below"])
    allowed = 1 + stage["allowed_errors"] * np.sqrt(2) * stage["readout_error_nm"] / s.pixel_nm
    free, patch, fitted = [], [], []
    for i, j in pairs(len(s.frames)):
        logged = s.stage_px[i] - s.stage_px[j]
        near = displacement_peaks(s.frames[i], s.frames[j], logged, stage["search_px"])[0]
        start = logged + (near if np.all(np.abs(near) < allowed) else 0)
        u1, w1, forward = _one_way(q.frames[i], q.frames[j], logged, start, allowed, q.noise, cfg)
        u2, w2, backward = _one_way(q.frames[j], q.frames[i], -logged, -start, allowed, q.noise, cfg)
        free.append((u1 + u2) / 2)
        patch.append((w1 + w2) / 2)
        fitted.append(dict(forward=forward, backward=backward))
    return dict(free=free, patch=patch, smear=list(free), parametric=fitted)


def transformed_pair(s: Series, stage: dict, cfg: dict, i: int, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For pictures: frame i moved by the stage log, frame i after its fitted transformation, and frame j, all on the
    area that is compared (means removed). The transformation is the one fitted for i -> j."""
    q = low_pass(s, cfg["keep_below"])
    allowed = 1 + stage["allowed_errors"] * np.sqrt(2) * stage["readout_error_nm"] / s.pixel_nm
    logged = s.stage_px[i] - s.stage_px[j]
    near = displacement_peaks(s.frames[i], s.frames[j], logged, stage["search_px"])[0]
    start = logged + (near if np.all(np.abs(near) < allowed) else 0)
    fit = PairFit(q.frames[i], q.frames[j], logged, allowed, q.noise)
    p = fit.fit(start - logged, cfg.get("parametric_iterations", 300))
    X = fit.columns(p)
    shape = fit.target.shape
    moved = (X[:, 0] - X[:, 0].mean()).reshape(shape)
    after = ((X - X.mean(0)) @ fit.strengths(X)).reshape(shape)
    return moved, after, (fit.target - fit.target.mean())


def spread(named: dict) -> np.ndarray:
    """The 2 x 2 second moment (px^2) that the blur and astigmatism terms give the kernel, per unit contrast.
    Positive: the transformation blurs; negative: it sharpens. Stable even when blur and astigmatism trade off."""
    angle = named["astigmatism_angle"]
    u = np.array([np.cos(angle), np.sin(angle)])
    v = np.array([-np.sin(angle), np.cos(angle)])
    m = named["blur"] * named["blur_radius"] ** 2 * np.eye(2) + named["astigmatism"] * (
        named["astigmatism_length"] ** 2 * np.outer(u, u) + named["astigmatism_width"] ** 2 * np.outer(v, v))
    return m / max(abs(named["contrast"]), 1e-6)


def optics(evidence: dict) -> list[float]:
    """Per pair: how much blur or astigmatism the transformation needs, |spread| (Frobenius norm, px^2), mean of the
    two directions. Read by the step rule when [decision] step_reads = "optics" (variant B)."""
    return [float((np.linalg.norm(spread(f["forward"])) + np.linalg.norm(spread(f["backward"]))) / 2)
            for f in evidence["parametric"]]
