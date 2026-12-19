"""The agent: reactor log -> survey fields -> zoom on the tubes found -> posterior over the diameter distribution.

It sees only what an operator has (temtwin.Instrument) and the reactor log. Time is instrument time (scope.t)."""
import os
import numpy as np
import torch
from skimage.measure import label as components_of
from scipy.ndimage import distance_transform_edt, gaussian_filter
from infer import posterior
from net import UNet
from scope_modes import MODES, N, normalise

W, DEV = "../../outputs/3.06", "cuda" if torch.cuda.is_available() else "cpu"


class Eyes:
    def __init__(self, weights=W):
        self.net = {}
        for m in MODES:
            self.net[m] = UNet().to(DEV).eval()
            self.net[m].load_state_dict(torch.load(f"{weights}/{m}.pt", map_location=DEV))

    def maps(self, mode, img):
        x = torch.from_numpy(normalise(img))[None, None].to(DEV)
        with torch.no_grad(), torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
            p = self.net[mode](x)[0].float()
        p[0] = torch.sigmoid(p[0])
        return p.cpu().numpy()  # tube probability, mean ln d, ln error, ln n

    def objects(self, mode, img, min_area):
        """One row per connected object: x, y (px, a point well inside the object and the field), ln d, error, n, area."""
        p, y, ls, ln = self.maps(mode, img)
        lab, out = components_of(p > .5, connectivity=2), []
        edge = np.minimum.outer(np.minimum(np.arange(N), N - 1 - np.arange(N)), np.full(N, N)).astype(float)
        edge = np.minimum(edge, edge.T)
        good = gaussian_filter((p > .5) * np.exp(-np.clip(ls, -5, 2)), 6 if mode == "survey" else 12)
        area = np.bincount(lab.ravel()); area[0] = 0
        for k in np.argsort(-area)[:60]:
            if area[k] < min_area:
                break
            i, j = np.nonzero(lab == k)
            score = good[i, j] * np.minimum(edge[i, j] / 40, 1)
            b = score.argmax()
            near = np.hypot(i - i[b], j - j[b]) < (60 if mode == "survey" else 200)
            w = np.exp(-np.clip(ls[i, j][near], -5, 2))
            a = np.argsort(y[i, j][near]); c = np.cumsum(w[a])
            out.append((j[b], i[b], y[i, j][near][a][np.searchsorted(c, c[-1] / 2)], np.exp(np.median(ls[i, j][near])),
                        np.exp(np.median(ln[i, j][near])), len(i)))
        return np.array(out).reshape(-1, 6)


def fields(step=14e-6):
    """Survey positions: an outward square spiral, spaced by the length over which tube density varies."""
    x = y = 0
    dx, dy, run = 1, 0, 1
    yield 0., 0.
    while True:
        for _ in range(2):
            for _ in range(run):
                x, y = x + dx, y + dy
                yield x * step, y * step
            dx, dy = -dy, dx
        run += 1


# Off by default: every table was made without it. A false thick reading can create a population of tubes that does not exist. With GUARD=1 the wide view must first be confirmed by CONFIRM close views, and a close
# view that is DISAGREE (ln d) thicker than the wide view of the same tube counts little. Seen on train/: 4 of the wide-view readings and 13 of 6206 close ones are impossible.
GUARD, CONFIRM, DISAGREE = os.environ.get("GUARD", "0") == "1", 3, .7
THICK, THICK_ERR = np.log(6.3), lambda y: float(np.interp(y, np.log([6.3, 8, 11, 16]), [.08, .07, .03, .02]))   # check_survey.py


def run(scope, log, eyes, budget=300., per_field=60, checkpoints=(30, 60, 120, 300), rng=None, detect=None, keep=None):
    """Measures until `budget` s of instrument time; returns {t: estimated diameters} at the checkpoints and the objects."""
    rng = rng or np.random.default_rng(0)
    kw = {} if detect is None else dict(detect=detect)
    t0, meas, out, todo = scope.t, [], {}, sorted(checkpoints); sure = 0 if GUARD else CONFIRM
    out[0], _ = posterior([], [], [], log, rng)

    def flush(now):
        while todo and now > todo[0]:
            m = np.array([q for q in meas if q[0] <= todo[0]]).reshape(-1, 4)
            out[todo.pop(0)], flush.info = posterior(m[:, 1], m[:, 2], m[:, 3], log, rng, **kw)
    for x, y in fields():
        if scope.t - t0 >= budget:
            break
        scope.set(MODES["survey"]); c = scope.move_to(x, y)
        f = scope.acquire()
        found = eyes.objects("survey", f.data, 60)
        # Thick tubes are sized well enough here; only the others deserve a closer look.
        thick = (found[:, 2] > THICK) & (found[:, 3] < .3) & (sure >= CONFIRM)
        for q in found[thick]:
            meas.append((scope.t - t0, q[2], 1., THICK_ERR(q[2])))
            if keep is not None: keep.append(dict(t=scope.t - t0, pos=(x + (q[0] - N / 2) * f.dx, y + (q[1] - N / 2) * f.dx), survey=q, zoom=q, img=None))
        pick = rng.permutation(np.flatnonzero(~thick))[:per_field]
        targets = [(x + (found[k, 0] - N / 2) * f.dx, y + (found[k, 1] - N / 2) * f.dx, found[k]) for k in pick]
        at = np.array([x, y])
        while targets and scope.t - t0 < budget:
            k = int(np.argmin([np.hypot(a - at[0], b - at[1]) for a, b, _ in targets]))
            a, b, s = targets.pop(k); at = np.array([a, b])
            scope.set(MODES["zoom"]); scope.move_to(a, b)
            z = scope.acquire()
            o = eyes.objects("zoom", z.data, 1500)
            if not len(o):
                continue  # nothing there: a false alarm of the survey
            i = int(np.argmin(np.hypot(o[:, 0] - N / 2, o[:, 1] - N / 2)))
            n = max(1., round(o[i, 4]))
            odd = GUARD and o[i, 2] - s[2] > max(DISAGREE, 1.5 * s[3])
            if s[2] > THICK and s[3] < .3: sure += 1 if abs(o[i, 2] - s[2]) < .35 else -1
            meas.append((scope.t - t0, o[i, 2], n, max(.5 if odd else .02, 1.3 * o[i, 3])))
            if keep is not None:
                keep.append(dict(t=scope.t - t0, pos=(a, b), survey=s, zoom=o[i], img=z.data if len(keep) < 12 else None))
            flush(scope.t - t0)
        flush(scope.t - t0)
    flush(np.inf)
    return out, np.array(meas).reshape(-1, 4), getattr(flush, "info", {})
