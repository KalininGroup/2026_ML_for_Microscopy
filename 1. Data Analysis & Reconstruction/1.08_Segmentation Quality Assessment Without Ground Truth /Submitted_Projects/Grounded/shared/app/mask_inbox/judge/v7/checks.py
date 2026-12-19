"""The checks that judge v7 has and v5 has not.
The others are those of v5, and can be used from here."""
import numpy as np
import scipy.ndimage as ndi
from ..v5.checks import NO_BORDER, ONE_CLASS, PILLAR, _border, features, fit_edge, fit_self, loose, result, shape_area, shape_frag, shape_rough, shape_thick, shape_zjump, shape_frame, cond_dark, fit_fisher, fit_tex  # noqa: F401


def _cloud(F, d=1e-3):
    """Where the values of some pixels lie: middle, spread (turned round) and size of the spread, for _near."""
    C = np.atleast_2d(np.cov(F.T)) + d * np.eye(F.shape[1])
    return F.mean(0), np.linalg.inv(C), np.linalg.slogdet(C)[1]


def _near(F, cloud):
    """How well values fit to such a cloud, as a logarithm."""
    d = F - cloud[0]
    return -0.5 * (np.einsum("ij,jk,ik->i", d, cloud[1], d) + cloud[2])


def impossible(m):
    """Where a mask of a lamella cannot be right: a second piece of platinum or lamella, a hole in the lamella that is no crack, and specks of fewer than 25 pixels."""
    out, lam = np.zeros(m.shape, bool), m == 2
    for c in (0, 1, 2, 4):
        lab, n = ndi.label(m == c)
        if n > 1:
            sizes = np.bincount(lab.ravel())[1:]; bad = sizes < 25
            if c in (1, 2): bad = bad | (np.arange(n) != sizes.argmax())
            out |= np.r_[False, bad][lab]
    return out | ndi.binary_fill_holes(lam) & ~lam & (m != 3) if lam.any() else out


def suspects(img, m):
    """A map for one mask of a lamella: what cannot be right, borders where the image has only a weak edge, and less and less away from a border."""
    border = ndi.morphological_gradient(m, size=3) > 0; far = ndi.distance_transform_edt(~border).astype(np.float32); grad = ndi.gaussian_gradient_magnitude(img, 1.5)
    usual = float(np.median(grad[border])) if border.any() else 1.0
    out = np.maximum(.42 * np.exp(-far / 2), (far <= 2.5) * np.clip(1 - grad / max(usual, 1e-5), 0, 1) * .55); out[impossible(m)] = .96
    return np.clip(out, 0, 1).astype(np.float32)


def shared(img, ms, agree):
    """A map for each of three masks of a lamella: where the others say something else, and a little also where the image does not look like what the
    mask says, so that a mistake all three make can be seen."""
    sd = np.sqrt(np.maximum(ndi.gaussian_filter(img * img, 3.0) - (m3 := ndi.gaussian_filter(img, 3.0)) ** 2, 0)); n, trust = len(ms), np.array([.5 + .5 * a for a in agree], np.float32)
    F = np.stack([m3, ndi.gaussian_filter(img, 8.0), np.log(sd + 1e-3)], -1).reshape(-1, 3).astype(np.float64); F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    L = np.stack([m.ravel() for m in ms], 1).astype(int); same, ll = (L == L[:, :1]).all(1), np.full((len(F), 5), -30.0)
    for k in range(5):
        p = np.flatnonzero(same & (L[:, 0] == k))
        if len(p) < 20: p = np.flatnonzero((L == k).sum(1) >= max(2, int(np.ceil(.75 * n))))
        if len(p) >= 20: ll[:, k] = _near(F, _cloud(F[p[::max(1, len(p) // 15000)][:15000]]))
    likely, out = np.exp(np.clip(ll - np.logaddexp.reduce(ll, axis=1, keepdims=True), -30, 0)), []
    for i, m in enumerate(ms):
        rest = [j for j in range(n) if j != i]; apart = sum(trust[j] * (ms[j] != m).astype(np.float32) for j in rest) / max(float(trust[rest].sum()), 1e-6)
        odd = ndi.gaussian_filter((1 - likely[np.arange(len(F)), np.clip(m.ravel(), 0, 4)]).reshape(m.shape).astype(np.float32), 1.0)
        map = np.maximum(apart, np.clip(.85 * apart + np.where(odd >= .85, .15, .0375) * odd, 0, 1)); bad = impossible(m); map[bad] = np.maximum(map[bad], .9)
        out.append(np.clip(map, 0, 1).astype(np.float32))
    return out


def image_fit(img, ms, rim):
    """How well each mask fits the image where the masks differ, less the length of its borders. What a material looks like is learned
    where all masks agree on it, rim pixels away from every border: in 16-bit images the materials shine into each other there. A crack is thin, so where that leaves too little, most masks must agree.
    Returns (the fit of each mask, for each such pixel the chance of each material, which pixels, whether a mask has cracks of its own)."""
    m3 = ndi.gaussian_filter(img, 3.0); sd = np.sqrt(np.maximum(ndi.gaussian_filter(img * img, 3.0) - m3 * m3, 0.0))
    F = np.stack([m3, ndi.gaussian_filter(img, 8.0), np.log(sd + 1e-3)], -1).reshape(-1, 3).astype(np.float64)
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    L = np.stack([m.ravel() for m in ms], 1).astype(int); agree = (L == L[:, :1]).all(1); differ = ~agree; most = max(2, int(np.ceil(0.75 * len(ms))))
    cracks = [bool((m == 3).any()) and ((L == 3).sum(1) >= most).sum() < 20 for m in ms]
    if not differ.any():
        return np.zeros(len(ms)), None, differ.reshape(img.shape), cracks
    core = agree & ~ndi.binary_dilation(_border(ms[0]) | differ.reshape(img.shape), iterations=rim).ravel() if rim else agree
    X, lab, ll = F[differ], L[differ], np.full((int(differ.sum()), 5), -1e9)
    for k in range(5):
        for where in (core & (L[:, 0] == k), agree & (L[:, 0] == k), (L == k).sum(1) >= most):
            if where.sum() >= 20:
                ll[:, k] = _near(X, _cloud(F[where]))
                break
    lp = ll - np.logaddexp.reduce(ll, axis=1, keepdims=True)
    border = lambda m: int((m[1:] != m[:-1]).sum() + (m[:, 1:] != m[:, :-1]).sum())
    return np.array([float(lp[np.arange(len(lab)), lab[:, a]].sum() - border(m)) for a, m in enumerate(ms)]), np.exp(np.clip(lp, -50, 0)), differ.reshape(img.shape), cracks
