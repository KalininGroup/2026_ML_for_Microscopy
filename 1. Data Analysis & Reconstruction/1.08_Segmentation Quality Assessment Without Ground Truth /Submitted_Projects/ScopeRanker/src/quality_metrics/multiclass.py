"""Ground-truth-free features for integer (multiclass) label maps of one 2D image.

Every candidate label map of the same image gets one feature row. Three families:
  intrinsic   - shape of the label map alone (fragments, jaggedness, boundary length)
  image       - does the image support the label map? (gradient under boundaries, intensity fit)
  relational  - how the candidate relates to the other candidates (agreement, and whether the
                image sides with the candidate where it is the only one that disagrees)
Nothing here reads ground truth or the answer key.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi

NAN = float("nan")


def prepare_image(img, p_low=1.0, p_high=99.0):
    """Percentile-normalised image, a lightly smoothed copy and a gradient-magnitude map."""
    img = np.asarray(img, np.float32)
    lo, hi = np.percentile(img[::4, ::4], [p_low, p_high])
    norm = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    smooth = ndi.gaussian_filter(norm, 2.0)
    grad = ndi.gaussian_gradient_magnitude(norm, 1.5)
    return norm, smooth, grad


def boundary_map(lab):
    """Pixels whose right or lower neighbour carries a different label."""
    b = np.zeros(lab.shape, bool)
    d = lab[:, 1:] != lab[:, :-1]
    b[:, 1:] |= d; b[:, :-1] |= d
    d = lab[1:, :] != lab[:-1, :]
    b[1:, :] |= d; b[:-1, :] |= d
    return b


def mode_filter(lab, size, n_classes):
    """Majority label in a size x size window (label smoothing)."""
    best = np.full(lab.shape, -1.0, np.float32)
    out = np.zeros(lab.shape, lab.dtype)
    for c in range(n_classes + 1):
        f = ndi.uniform_filter((lab == c).astype(np.float32), size)
        upd = f > best
        out[upd] = c
        best = np.maximum(best, f)
    return out


def _r2(values, labels, n_classes):
    """Share of intensity variance explained by the labels (0-1)."""
    if values.size < 10:
        return NAN
    tot = values.var() * values.size
    if tot <= 0:
        return NAN
    cnt = np.bincount(labels, minlength=n_classes + 1).astype(float)
    s1 = np.bincount(labels, values, minlength=n_classes + 1)
    s2 = np.bincount(labels, values * values, minlength=n_classes + 1)
    ok = cnt > 0
    within = (s2[ok] - s1[ok] ** 2 / cnt[ok]).sum()
    return float(1 - within / tot)


def intrinsic_features(lab, n_classes):
    out = {}
    fg = max(int((lab > 0).sum()), 1)
    stray = small = ncomp = 0
    for c in range(n_classes + 1):
        m = lab == c
        if c:
            out[f"frac{c}"] = float(m.mean())
        if not m.any():
            continue
        cl, n = ndi.label(m)
        sizes = np.bincount(cl.ravel())[1:]
        ncomp += n
        stray += int(sizes.sum() - sizes.max())
        small += int((sizes < 50).sum())
    out["n_components"] = ncomp
    out["n_small_components"] = small
    out["stray_fraction"] = stray / fg
    b = boundary_map(lab)
    nb = max(int(b.sum()), 1)
    out["boundary_len"] = nb / np.sqrt(fg)
    for s in (3, 7):
        out[f"jagged{s}"] = float((mode_filter(lab, s, n_classes) != lab).sum() / nb)
    # per-class detail: fragments, share of the boundary, and how much a 5x5 majority filter changes
    changed = mode_filter(lab, 5, n_classes) != lab
    for c in range(n_classes + 1):
        m = lab == c
        out[f"ncomp{c}"] = int(ndi.label(m)[1]) if m.any() else 0
        out[f"perim{c}"] = float((b & m).sum() / nb)
        out[f"jag{c}"] = float((changed & m).sum() / nb)
    # which classes touch each other: share of neighbouring pixel pairs for every class pair
    k = n_classes + 1
    codes = np.zeros(k * k)
    for x, y in ((lab[:, 1:], lab[:, :-1]), (lab[1:, :], lab[:-1, :])):
        d = x != y
        lo, hi = np.minimum(x[d], y[d]).astype(np.int64), np.maximum(x[d], y[d]).astype(np.int64)
        codes += np.bincount(lo * k + hi, minlength=k * k)
    tot = max(codes.sum(), 1)
    for a in range(k):
        for c in range(a + 1, k):
            out[f"adj{a}{c}"] = float(codes[a * k + c] / tot)
    # touching the image border
    edge = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    out["border_fg"] = float((edge > 0).mean())
    return out, b


def image_features(lab, b, smooth, grad, grad_mean, n_classes):
    out = {"grad_on_boundary": NAN, "edge_contrast": NAN, "fit_r2": NAN, "band_r2": NAN}
    if not b.any():
        return out
    dist = ndi.distance_transform_edt(~b)
    gb = float(grad[b].mean())
    ring = (dist >= 3) & (dist <= 6)
    out["grad_on_boundary"] = gb / (grad_mean + 1e-9)
    if ring.any():
        gr = float(grad[ring].mean())
        out["edge_contrast"] = (gb - gr) / (gb + gr + 1e-9)
    out["fit_r2"] = _r2(smooth[::2, ::2].ravel(), lab[::2, ::2].ravel(), n_classes)
    band = dist <= 8
    out["band_r2"] = _r2(smooth[band], lab[band], n_classes)
    return out


def relational_features(labels: dict, smooth, n_classes):
    names = list(labels)
    out = {n: {} for n in names}
    if len(names) < 2:
        return out
    L = np.stack([labels[n] for n in names])
    k = len(names)
    eq = np.ones((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            eq[i, j] = eq[j, i] = float((L[i] == L[j]).mean())
    all_agree = (L == L[0]).all(0)
    dis_total = max(int((~all_agree).sum()), 1)
    # per-class mean intensity estimated only where every candidate agrees, near the disputed pixels
    near = ndi.binary_dilation(~all_agree, iterations=20) & all_agree
    ref = near if near.sum() > 500 else all_agree
    cnt = np.bincount(L[0][ref], minlength=n_classes + 1).astype(float)
    mu = np.bincount(L[0][ref], smooth[ref], minlength=n_classes + 1) / np.maximum(cnt, 1)
    mu[cnt < 20] = np.nan
    for i, n in enumerate(names):
        others = [j for j in range(k) if j != i]
        o = out[n]
        dis = 1 - eq[i, others]
        o["mean_disagree"] = float(dis.mean())
        o["min_disagree"] = float(dis.min())
        o["max_disagree"] = float(dis.max())
        ious = []
        for j in others:
            v = []
            for c in range(1, n_classes + 1):
                a, bb = L[i] == c, L[j] == c
                u = (a | bb).sum()
                if u:
                    v.append((a & bb).sum() / u)
            ious.append(np.mean(v) if v else 1.0)
        o["mean_miou"] = float(np.mean(ious))
        o["max_miou"] = float(np.max(ious))
        if k >= 3:
            oth = L[others]
            others_agree = (oth == oth[0]).all(0)
            sole = others_agree & (L[i] != oth[0])
            ns = int(sole.sum())
            o["sole_dissent"] = ns / dis_total
            o["sole_dissent_px"] = ns / L[i].size
            o["sole_thick"] = float(ndi.binary_erosion(sole).sum() / ns) if ns else 0.0
            # where this candidate alone disagrees: is the pixel intensity closer to its class or theirs?
            if ns >= 20:
                mine, theirs, val = mu[L[i][sole]], mu[oth[0][sole]], smooth[sole]
                ok = ~np.isnan(mine) & ~np.isnan(theirs)
                if ok.sum() >= 20:
                    dm, dt = np.abs(val[ok] - mine[ok]), np.abs(val[ok] - theirs[ok])
                    o["dissent_support"] = float((dm < dt).mean())
                    o["dissent_margin"] = float((dt - dm).mean())
            o.setdefault("dissent_support", 0.5)
            o.setdefault("dissent_margin", 0.0)
            # agreement with the majority of the others (ties count as no majority)
            maj_ok = np.zeros(L[i].shape, bool)
            for j in others:
                votes = sum((L[m] == L[j]) for m in others)
                maj_ok |= (votes * 2 > len(others)) & (L[i] == L[j])
            o["majority_agree"] = float(maj_ok.mean())
    return out


def candidate_features(img, labels: dict, n_classes=4) -> list:
    """One feature row (dict) per candidate label map of this image."""
    norm, smooth, grad = prepare_image(img)
    gm = float(grad.mean())
    rel = relational_features(labels, smooth, n_classes)
    rows = []
    for name, lab in labels.items():
        if lab.shape != norm.shape:
            raise ValueError(f"label '{name}' shape {lab.shape} != image shape {norm.shape}")
        f, b = intrinsic_features(lab, n_classes)
        f.update(image_features(lab, b, smooth, grad, gm, n_classes))
        f.update(rel[name])
        rows.append({"variant": name, **f})
    return rows
