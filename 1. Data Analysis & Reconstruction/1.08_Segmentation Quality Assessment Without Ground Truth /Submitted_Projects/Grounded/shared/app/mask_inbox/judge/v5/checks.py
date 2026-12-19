"""The single checks of the judge: one number for one mask, higher is better.

Each check gets the image, the mask and what was worked out once for the image (features), and returns value, map and reason. The map
says where the mask looks wrong, and is None for most checks."""
import numpy as np
import scipy.ndimage as ndi

PILLAR = {"fit_fisher": "image_fit", "fit_tex": "image_fit", "fit_edge": "image_fit", "fit_self": "image_fit", "cond_dark": "image_fit",
          "shape_frag": "physics", "shape_rough": "physics", "shape_area": "physics", "shape_thick": "physics", "shape_zjump": "physics", "shape_layer": "physics", "shape_frame": "physics"}


def features(img, spacing):
    s = np.asarray(spacing, float); s = s / s.min()
    sg = lambda x, k: ndi.gaussian_filter(x, k / s)
    g1, g4 = sg(img, 1.0), sg(img, 4.0)
    grad = ndi.gaussian_gradient_magnitude(img, 1.5 / s)
    m3, q3 = sg(img, 3.0), sg(img * img, 3.0)
    return dict(g1=g1, g4=g4, grad=grad, lstd=np.sqrt(np.clip(q3 - m3 * m3, 0, None)), dark=g4 < np.percentile(g4, 15))


def result(value, reason, map=None):
    return {"value": float(value), "map": map, "reason": reason}


ONE_CLASS, NO_BORDER, NOTHING = "The whole mask is one material.", "The mask has no borders.", "Nothing is marked."


def _r2(x, lab, classes):
    tot = x.var() * x.size + 1e-12
    within = sum(x[lab == c].var() * (lab == c).sum() for c in classes if (lab == c).sum() > 1)
    return 1 - within / tot


def _border(mask):
    b = np.zeros(mask.shape, bool)
    for ax in range(mask.ndim):
        d = np.diff(mask, axis=ax) != 0
        sl0 = [slice(None)] * mask.ndim; sl1 = [slice(None)] * mask.ndim
        sl0[ax] = slice(0, -1); sl1[ax] = slice(1, None)
        b[tuple(sl0)] |= d; b[tuple(sl1)] |= d
    return b


def _fg(mask, fg):
    return np.isin(mask, fg)


def fit_fisher(mask, ctx, **k):
    cl = np.unique(mask)
    if len(cl) < 2: return result(0, ONE_CLASS)
    v = _r2(ctx["g1"], mask, cl)
    return result(v, f"What is marked explains {100 * v:.0f}% of the light and dark in the image.")


def fit_tex(mask, ctx, **k):
    cl = np.unique(mask)
    if len(cl) < 2: return result(0, ONE_CLASS)
    v = 0.5 * (_r2(ctx["lstd"], mask, cl) + _r2(ctx["grad"], mask, cl))
    return result(v, f"What is marked explains {100 * v:.0f}% of where the image is smooth or rough.")


def fit_edge(mask, ctx, **k):
    b = _border(mask)
    if b.sum() == 0: return result(0, NO_BORDER)
    g = ctx["grad"]; ref = np.percentile(g, 90) + 1e-9
    v = float(g[b].mean() / ref)
    return result(v, f"At the mask's borders, the edges in the image are {v:.1f} times as strong as its other strong edges.")


def fit_self(mask, ctx, stride=1, **k):
    """A simple classifier learns each material from this mask, and draws the mask again. stride 2 looks at every second voxel: 8 times
    faster on volumes, and the same statistic."""
    if stride > 1 and mask.ndim == 3:
        sl = (slice(None, None, stride),) * 3
        r = fit_self(mask[sl], {n: ctx[n][sl] for n in ("g1", "g4", "lstd", "grad")})
        if r["map"] is not None:
            mp = r["map"]
            for ax in range(3): mp = np.repeat(mp, stride, ax)
            r["map"] = mp[tuple(slice(0, n) for n in mask.shape)]
        return r
    cl = np.unique(mask)
    if len(cl) < 2: return result(0, ONE_CLASS)
    F = np.stack([ctx[n].ravel() for n in ("g1", "g4", "lstd", "grad")], 1)
    F = (F - F.mean(0)) / (F.std(0) + 1e-9)
    lab, rng, ll = mask.ravel(), np.random.default_rng(0), []
    for c in cl:
        idx = np.flatnonzero(lab == c)
        if len(idx) > 20000: idx = rng.choice(idx, 20000, replace=False)
        mu, sd = F[idx].mean(0), F[idx].std(0) + 0.05
        ll.append(np.log((lab == c).mean()) - 0.5 * (((F - mu) / sd) ** 2).sum(1) - np.log(sd).sum())
    pred = cl[np.stack(ll, 1).argmax(1)].reshape(mask.shape)
    pred = ndi.median_filter(pred, size=3) if mask.ndim == 2 else pred
    wrong = pred != mask
    v = 1 - wrong.mean() if len(cl) > 2 else 2 * ((pred > 0) & (mask > 0)).sum() / ((pred > 0).sum() + (mask > 0).sum() + 1e-9)
    return result(v, f"A simple program learned from this mask what each material looks like. From the image alone it could draw {100 * v:.0f}% of the mask again.", ndi.uniform_filter(wrong.astype(np.float32), 5))


def cond_dark(mask, ctx, **k):
    b = _border(mask)
    if b.sum() == 0: return result(0, NO_BORDER)
    v = float((b & ctx["dark"]).sum() / b.sum())
    return result(-v, f"{100 * v:.0f}% of the mask's borders run through the darkest parts of the image, where mistakes are common.")


def shape_frag(mask, ctx, frag=None, fg=None, **k):
    n_small = 0
    for c in frag:
        lab, n = ndi.label(mask == c)
        if n <= 1: continue
        sz = np.bincount(lab.ravel())[1:]
        n_small += int((sz < max(sz.max() * 0.01, 1)).sum())
    area = max(_fg(mask, frag).sum(), 1)
    return result(-np.log1p(n_small / (area / 1e4)), f"The mask has {n_small or 'no'} small loose piece{'s' * (n_small != 1)}.")


def shape_rough(mask, ctx, fg=None, usual=1, **k):
    f = _fg(mask, fg); a = f.sum()
    if a == 0: return result(0, NOTHING)
    v = _border(f).sum() / 2 / a ** ((mask.ndim - 1) / mask.ndim)
    return result(v, f"For its size, the outline is {100 * v / usual:.0f}% as long as usual.")


def shape_area(mask, ctx, fg=None, usual=1, what="", **k):
    v = float(_fg(mask, fg).mean())
    return result(v, f"{100 * v:.1f}% of the image is marked as {what}. Usual is {100 * usual:.1f}%.")


def shape_thick(mask, ctx, fg=None, usual=1, what="", **k):
    from skimage.morphology import skeletonize  # here, as it loads slowly and only one or two masks need it
    f = _fg(mask, fg)
    if f.sum() == 0: return result(0, NOTHING)
    vals = []
    for s in [f] if f.ndim == 2 else [f[z] for z in range(0, f.shape[0], max(1, f.shape[0] // 12))]:
        if s.sum() < 10: continue
        d = ndi.distance_transform_edt(s)
        sk = skeletonize(s)
        if sk.any(): vals.append(2 * d[sk])
    if not vals: return result(0, "What is marked is too small to measure how thick it is.")
    v = float(np.median(np.concatenate(vals)))
    return result(v, f"What is marked as {what} is {100 * v / usual:.0f}% as thick as usual.")


def shape_zjump(mask, ctx, fg=None, **k):
    f = _fg(mask, fg)
    dz = (f[1:] != f[:-1]).sum() / (f[1:] | f[:-1]).sum().clip(1)
    dx = (f[:, :, 1:] != f[:, :, :-1]).sum() / (f[:, :, 1:] | f[:, :, :-1]).sum().clip(1)
    v = dz / (dx + 1e-9)
    return result(-float(v), f"From one slice to the next, the mask changes {v:.1f} times as much as within a slice.")


def shape_layer(mask, ctx, layer=None, **k):
    lay, obj = layer
    cols = np.flatnonzero((mask == obj).sum(0) > 3)
    if not len(cols): return result(0, "No lamella is marked.")
    v = float((mask[:, cols[0]:cols[-1] + 1] == lay).any(0).mean())
    return result(v, f"The platinum covers {100 * v:.0f}% of the width of the lamella. It should cover all of it.")


def shape_frame(mask, ctx, **k):
    fr = np.zeros(mask.shape[1:], bool); fr[:10] = fr[-10:] = True; fr[:, :10] = fr[:, -10:] = True
    v = float((mask[:, fr] > 0).mean() / max((mask > 0).mean(), 1e-9))
    return result(-v, f"Near the sides of each slice, {v:.1f} times as much is marked as in the whole volume.")


def loose(mask, c):
    """The share of a material that lies outside its biggest piece."""
    sizes = np.bincount(ndi.label(mask == c)[0].ravel())[1:]
    return float(1 - sizes.max() / sizes.sum()) if len(sizes) else 1.0


def weighted_vote(mask, others, fits):
    """The overlap (Dice) of a mask with a vote of the others, in which a mask that fits the image counts for more. A voxel needs a third of the votes."""
    w = np.clip(np.asarray(fits, float), 1e-3, None) ** 4
    vote = sum(wi * (o > 0) for wi, o in zip(w, others)) / w.sum() >= 1 / 3
    s = (mask == 1).sum() + vote.sum()
    return float(2 * ((mask == 1) & vote).sum() / s) if s else 1.0


def energy(img, ms):
    """Image fit with a short border: what each material looks like is learned where all masks agree. The score is how likely the
    labels of a mask are, less the length of its borders."""
    m3 = ndi.gaussian_filter(img, 3); sd = np.sqrt(np.maximum(ndi.gaussian_filter(img * img, 3) - m3 * m3, 0))
    F = np.stack([m3, ndi.gaussian_filter(img, 8), np.log(sd + 1e-3)], -1).reshape(-1, 3)
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    L = np.stack([m.ravel() for m in ms], 1).astype(int); agree = (L == L[:, :1]).all(1); rng = np.random.default_rng(0); ll = np.full((len(F), 5), -1e9)
    for k in range(5):
        p = np.flatnonzero(agree & (L[:, 0] == k))
        if len(p) < 20: continue
        Z = F[rng.choice(p, min(4000, len(p)), replace=False)]; mu = Z.mean(0); C = np.atleast_2d(np.cov(Z.T)) + 1e-3 * np.eye(3)
        Ci = np.linalg.inv(C); dd = F - mu; ll[:, k] = -0.5 * (np.einsum("ij,jk,ik->i", dd, Ci, dd) + np.linalg.slogdet(C)[1])
    lp = ll - np.logaddexp.reduce(ll, axis=1, keepdims=True)
    border = lambda lab: ((lab != np.roll(lab, 1, 0)) | (lab != np.roll(lab, 1, 1))).sum()
    return np.array([float(lp[np.arange(len(L)), L[:, a]].sum() - border(m)) for a, m in enumerate(ms)])
