"""Pole of a Kikuchi pattern: the point where the bands converge. No training.

The illumination (direct disc, halo, aperture) does not move with the tilt and is removed as a smooth radial profile. Around
the right point every ray keeps its brightness along its length, so the ray averages differ from one another: the score is
the share of the image contrast that rays of constant brightness explain."""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter, map_coordinates


def flatten(img):
    """Band contrast: log image minus its radial profile around the direct beam, divided by the local noise. Also the weight map."""
    b = gaussian_filter(img, 6); cy, cx = np.unravel_index(b.argmax(), b.shape)
    disc = b > .5 * b.max(); cy, cx = np.array(np.nonzero(disc)).mean(1)
    y, x = np.indices(img.shape); r = np.hypot(y - cy, x - cx); k = r.astype(int)
    s = gaussian_filter(img, 1.2); l = np.log(s + 3)
    order = np.argsort(k.ravel(), kind="stable"); cut = np.searchsorted(k.ravel()[order], np.arange(k.max() + 2))
    med = np.array([np.median(l.ravel()[order[a:b]]) if b > a else 0 for a, b in zip(cut[:-1], cut[1:])])
    d = l - gaussian_filter(med, 1.0)[k]
    d = d - gaussian_filter(d, 18)
    w = np.sqrt(np.maximum(s - 4, 0) / (s + 30))                                            # no signal: no weight
    return np.clip(d, -.6, .6), w, (cx, cy)


def score(d, w, c, r0=12, r1=130, na=180):
    """c (m, 2) candidate poles (x, y) -> score of each."""
    a = np.arange(na) * 2 * np.pi / na; r = np.arange(r0, r1, 3.)
    X = c[:, 0, None, None] + r[None, None] * np.cos(a)[None, :, None]; Y = c[:, 1, None, None] + r[None, None] * np.sin(a)[None, :, None]
    v = cv2.remap(d, X.reshape(len(c), -1).astype(np.float32), Y.reshape(len(c), -1).astype(np.float32), cv2.INTER_LINEAR, borderValue=0).reshape(X.shape)
    u = cv2.remap(w, X.reshape(len(c), -1).astype(np.float32), Y.reshape(len(c), -1).astype(np.float32), cv2.INTER_LINEAR, borderValue=0).reshape(X.shape)
    # contrast energy explained by rays of constant brightness; opposite rays are the same band, so they are taken together too
    q, n = (v * u).sum(2), u.sum(2) + 3.
    h = na // 2; pair = (q[:, :h] + q[:, h:]) ** 2 / (n[:, :h] + n[:, h:])
    return pair.sum(1) / (d * d * w).sum() * 100


def find(img, reach=150):
    d, w, beam = flatten(img); d, w = d.astype(np.float32), w.astype(np.float32)
    g = np.arange(-reach, reach + 1, 6.); c = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) + beam
    s = np.concatenate([score(d, w, c[i:i + 400]) for i in range(0, len(c), 400)]); top = c[s.argmax()]; coarse = s
    for step in (2., .5):
        q = np.arange(-4, 5) * step; f = np.stack(np.meshgrid(q, q), -1).reshape(-1, 2) + top
        sf = score(d, w, f); top = f[sf.argmax()]
    far = np.hypot(*(c - top).T) > 25
    return top, np.array(beam), float(sf.max()), float(sf.max() / coarse[far].max()), d


if __name__ == "__main__":
    import sys
    from data import frames
    F = frames("../../data/1.28"); tiles = []
    for f in F:
        p, b, s, ratio, d = find(f["img"]); f.update(pole=p - b, score=s, ratio=ratio)
        print(f["name"][:9], f["tilt"], "pole-beam", np.round(p - b, 1), "score %.2f ratio %.2f" % (s, ratio))
        y = np.clip((d + .25) / .5 * 255, 0, 255).astype(np.uint8); y = cv2.cvtColor(y, cv2.COLOR_GRAY2BGR); cv2.circle(y, tuple(int(a) for a in np.round(p)), 7, (0, 0, 255), 2)
        x0 = 96; y = y[x0:416, x0:416].copy(); cv2.putText(y, str(f["tilt"]), (4, 20), 0, .6, (0, 255, 255), 2); tiles.append(y)
    while len(tiles) % 7: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite("../../outputs/1.28/poles.png", np.vstack([np.hstack(tiles[i:i + 7]) for i in range(0, len(tiles), 7)]))
    np.savez("../../outputs/1.28/poles.npz", tilt=np.array([f["tilt"] or (np.nan,) * 2 for f in F]), pole=np.array([f["pole"] for f in F]), ratio=[f["ratio"] for f in F], names=[f["name"] for f in F])
