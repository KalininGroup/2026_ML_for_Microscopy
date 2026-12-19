"""Peak-template search: learn the shape of the sharpness peak, then locate it in a few jumps.

The kit's ``steer_lmin_s2`` sharpness is highest at the expert optimum in nearly every volume, and
in lattice steps the peak looks alike across volumes. We learn the mean log-sharpness profile
around the optimum (the template) and its spread from the training volumes. During an episode
every lattice point near the start is a hypothesis for where the optimum is; each acquired image
updates the probability of every hypothesis, with the unknown peak height fitted per hypothesis.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

R = 16  # template half-width in lattice steps
E = 6  # hypotheses cover start-E .. start+E on each axis (largest offset in the data: 5)


def load_table(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Log-sharpness table including the margin, index of the optimum in it, margin."""
    z = np.load(path)
    margin = int(z["margin"]) if "margin" in z.files else 0
    log_l = np.log(np.maximum(z["features"][..., 0].astype(np.float64), 1e-12))
    opt = np.array([int(np.argmin(np.abs(z[a]))) + margin for a in ("z_vals", "x_vals", "y_vals")])
    return log_l, opt, margin


def features(a: float, b: float, c: float) -> tuple[float, np.ndarray]:
    """From the gradient structure tensor [[a, b], [b, c]] of an image: log of its smaller
    eigenvalue (the kit's ``steer_lmin`` sharpness) and the blur direction ((a-c), 2b)/(a+c)."""
    lmin = 0.5 * (a + c) - np.sqrt(0.25 * (a - c) ** 2 + b * b)
    return float(np.log(max(lmin, 1e-12))), np.array([a - c, 2 * b]) / (a + c)


def load_tensor_table(path: Path) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """As ``load_table`` from a structure-tensor table (scripts/build_tensor_tables.py), plus the
    blur-direction channels, shape (2, ...)."""
    z = np.load(path)
    a, b, c = (z["tensor"][..., i] for i in range(3))
    lmin = 0.5 * (a + c) - np.sqrt(0.25 * (a - c) ** 2 + b * b)
    extra = np.stack([a - c, 2 * b]) / (a + c)
    return np.log(np.maximum(lmin, 1e-12)), z["opt"].astype(int), int(z["margin"]), extra


@dataclass
class Template:
    mu: np.ndarray  # (K, 2R+1, 2R+1, 2R+1): log L(opt+d) - log L(opt) for each of K training volumes
    log_prior: np.ndarray  # (2E+1,)*3 log probability of optimum - start
    reach: int = 0  # every training volume extends at least this far from its optimum on every axis
    extra: np.ndarray | None = None  # (K, C, 2R+1, ...): extra channels relative to their value at the optimum
    extra_at_opt: tuple[np.ndarray, np.ndarray] | None = None  # mean and std over volumes of those values


def learn_template(tables: list[tuple], mean_only: bool = False) -> Template:
    """One peak profile per training volume (extended by its nearest recorded value) and the start prior.

    A table is (log sharpness, optimum index, margin) or, with extra channels, (..., extra).
    """
    size = 2 * R + 1
    profiles, extras, at_opt = [], [], []
    prior = np.zeros((2 * E + 1,) * 3)
    reach = min(int(min(t[1].min(), (np.array(t[0].shape) - 1 - t[1]).min())) - t[2] for t in tables)
    for log_l, opt, margin, *rest in tables:
        d = np.indices(log_l.shape) - opt[:, None, None, None] + R
        mu = np.zeros((size,) * 3)
        known = np.zeros((size,) * 3, bool)
        mu[tuple(d)] = log_l - log_l[tuple(opt)]
        known[tuple(d)] = True
        nearest = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
        profiles.append(mu[tuple(nearest)])
        if rest:
            here = rest[0][(slice(None),) + tuple(opt)]
            channels = np.zeros((rest[0].shape[0],) + (size,) * 3)
            channels[(slice(None),) + tuple(d)] = rest[0] - here[:, None, None, None]
            extras.append(channels[(slice(None),) + tuple(nearest)])
            at_opt.append(here)
        inner = [np.arange(margin, s - margin) for s in log_l.shape]
        starts = np.stack(np.meshgrid(*inner, indexing="ij")).reshape(3, -1)
        np.add.at(prior, tuple(opt[:, None] - starts + E), 1.0 / starts.shape[1])
    prior = ndimage.gaussian_filter(prior, 1.0) + 1e-6
    mu = np.stack(profiles).astype(np.float32)
    if mean_only:
        mu = mu.mean(0, keepdims=True)
    if extras and not mean_only:
        at_opt = np.array(at_opt)
        return Template(mu, np.log(prior / prior.sum()), reach, np.stack(extras).astype(np.float32),
                        (at_opt.mean(0), at_opt.std(0) + 1e-3))
    return Template(mu, np.log(prior / prior.sum()), reach)


class Belief:
    """Probability of each hypothesis given the sharpness values seen so far.

    A hypothesis is (training profile k, optimum = start + e). The peak height is fitted per
    hypothesis; the misfit is judged with one noise level ``sigma`` (in log sharpness).
    """

    def __init__(self, template: Template, sigma: float = 0.2, sigma_extra: float = 0.0):
        self.t, self.sigma, self.sigma_extra = template, sigma, sigma_extra
        self.use_extra = sigma_extra > 0 and template.extra is not None
        axis = np.arange(-E, E + 1)
        self.e = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"))  # (3, G, G, G)
        self.sr, self.sr2 = (np.zeros((template.mu.shape[0],) + self.e.shape[1:], np.float32) for _ in range(2))
        self.seen: dict[tuple[int, int, int], float] = {}
        if self.use_extra:
            self.er, self.er2 = (np.zeros(template.extra.shape[:2] + self.e.shape[1:], np.float32) for _ in range(2))

    def add(self, pos, log_l: float, extra: np.ndarray | None = None) -> None:
        pos = tuple(int(v) for v in pos)
        if pos in self.seen:
            return
        self.seen[pos] = log_l
        d = np.clip(np.asarray(pos).reshape(3, 1, 1, 1) - self.e + R, 0, 2 * R)
        r = log_l - self.t.mu[:, d[0], d[1], d[2]]
        self.sr += r
        self.sr2 += r * r
        if self.use_extra:
            r = np.asarray(extra, np.float32).reshape(1, -1, 1, 1, 1) - self.t.extra[:, :, d[0], d[1], d[2]]
            self.er += r
            self.er2 += r * r

    def height(self) -> np.ndarray:
        """Fitted log peak height per hypothesis, shape (K, G, G, G)."""
        return self.sr / len(self.seen)

    def joint(self) -> np.ndarray:
        """Probability of every (profile, optimum) hypothesis."""
        n = len(self.seen)
        logp = self.t.log_prior[None] - 0.5 * (self.sr2 - self.sr**2 / n) / self.sigma**2
        if self.use_extra:
            # each extra channel has an unknown value at the optimum with a prior learned from the training volumes
            m0, s0 = (np.asarray(v, np.float32).reshape(1, -1, 1, 1, 1) for v in self.t.extra_at_opt)
            v = self.sigma_extra**2
            fit = self.er2 / v - (self.er / v + m0 / s0**2) ** 2 / (n / v + 1 / s0**2)
            logp = logp - 0.5 * fit.sum(1)
        p = np.exp((logp - logp.max()).astype(np.float64))
        return p / p.sum()


def to_pos(flat: int) -> tuple[int, int, int]:
    return tuple(int(v) - E for v in np.unravel_index(flat, (2 * E + 1,) * 3))


AXIS_STEPS = np.array([tuple(s * m if a == i else 0 for i in range(3)) for a in range(3) for s in (-1, 1) for m in (1, 2)])


def safety(belief: Belief, post: np.ndarray, queries: np.ndarray, margin: int = 2) -> np.ndarray:
    """Lower bound on the probability that each query lies inside the allowed area.

    The recorded volume is a box that holds every visited point and the optimum, and positions up
    to ``margin`` steps outside it are allowed. So under the hypothesis "optimum = c" a query is
    certainly allowed if it lies within ``margin`` of the box spanned by the visited points and c,
    widened to ``reach`` steps around c (the smallest half-size among the training volumes).
    """
    seen = np.array(list(belief.seen))
    axis = np.arange(-E, E + 1)
    ok = []
    for a in range(3):
        lo = np.minimum(seen[:, a].min(), axis - belief.t.reach) - margin  # (G,)
        hi = np.maximum(seen[:, a].max(), axis + belief.t.reach) + margin
        ok.append(((queries[:, a, None] >= lo) & (queries[:, a, None] <= hi)).astype(post.dtype))
    return np.einsum("qi,qj,qk,ijk->q", *ok, post)


def choose(belief: Belief, joint: np.ndarray, post: np.ndarray, safe: float, top: int = 96) -> tuple[int, int, int] | None:
    """Unseen, probably-allowed point where the likely hypotheses disagree most about what we would see."""
    flat = joint.ravel()
    order = np.argpartition(flat, -top)[-top:]
    order = order[np.argsort(flat[order])[::-1]]
    weight = flat[order] / flat[order].sum()
    k, rest = np.divmod(order, (2 * E + 1) ** 3)
    hyp = np.array([to_pos(i) for i in rest])
    height = belief.height().ravel()[order]
    steps = np.concatenate([np.zeros((1, 3), int), AXIS_STEPS])
    queries = {tuple(q) for q in (hyp[:24, None, :] + steps[None]).reshape(-1, 3).tolist()} - set(belief.seen)
    if not queries:
        return None
    queries = np.array(sorted(queries))
    d = np.clip(queries[:, None, :] - hyp[None] + R, 0, 2 * R)
    pred = height[None] + belief.t.mu[k[None], d[..., 0], d[..., 1], d[..., 2]]  # (queries, hypotheses)
    mean = (pred * weight).sum(1, keepdims=True)
    spread = ((pred - mean) ** 2 * weight).sum(1)
    p_safe = safety(belief, post, queries)
    spread = np.where(p_safe >= safe, spread, -1.0) if (p_safe >= safe).any() else p_safe
    return tuple(int(v) for v in queries[int(np.argmax(spread))])


def challenger(belief: Belief, post: np.ndarray, safe: float, tries: int = 8) -> tuple[tuple[int, int, int] | None, float]:
    """Most probable optimum that has not been visited and is probably inside the allowed area."""
    masked = post.copy()
    for p in belief.seen:
        if max(abs(v) for v in p) <= E:
            masked[tuple(v + E for v in p)] = 0.0
    order = np.argsort(masked.ravel())[::-1][:tries]
    cand = np.array([to_pos(i) for i in order])
    ok = safety(belief, post, cand) >= safe
    for c, i, fine in zip(cand, order, ok, strict=True):
        if fine and masked.ravel()[i] > 0:
            return tuple(int(v) for v in c), float(masked.ravel()[i])
    return None, 0.0


def is_local_max(belief: Belief, pos: tuple[int, int, int]) -> bool:
    """True when all six lattice neighbours of ``pos`` have been seen and are less sharp."""
    here = belief.seen[pos]
    for a in range(3):
        for s in (-1, 1):
            nb = tuple(v + s * (i == a) for i, v in enumerate(pos))
            if nb not in belief.seen or belief.seen[nb] >= here:
                return False
    return True


def search(acquire, start, template: Template, budget: int, tau: float = 0.9, sigma: float = 0.3,
           safe: float = 0.9, certificate: bool = True, spread_below: float = 0.0,
           sigma_extra: float = 0.0) -> tuple[int, int, int]:
    """Run one episode. ``acquire(pos)`` moves to ``pos`` (relative to the start) and returns log L,
    or (log L, extra channels); ``start`` is the same for the start image. The extra channels (blur
    direction) are used when ``sigma_extra`` > 0 and the template has them.

    The start image is step 1, each ``acquire`` is one more step. Returns the final position.

    The sharpest point seen so far is the champion. A visited point that is less sharp than the
    champion cannot be the optimum, so its probability is set to zero. Each step visits the most
    probable unvisited optimum (the challenger); while the champion's probability is below
    ``spread_below`` it visits the point the hypotheses disagree on most. The episode ends at
    the champion once its probability reaches ``tau`` or (``certificate``) all six of its
    neighbours were seen and are less sharp, or when the budget is used up.
    """
    belief = Belief(template, sigma, sigma_extra)

    def split(obs):
        return obs if isinstance(obs, tuple) else (obs, None)

    pos = (0, 0, 0)
    belief.add(pos, *split(start))
    moves = budget - 1
    while moves > 0:
        joint = belief.joint()
        champion = max(belief.seen, key=belief.seen.get)
        for p in belief.seen:
            if p != champion and max(abs(v) for v in p) <= E:
                joint[(slice(None),) + tuple(v + E for v in p)] = 0.0
        joint /= joint.sum()
        post = joint.sum(0)
        p_champion = float(post[tuple(v + E for v in champion)]) if max(abs(v) for v in champion) <= E else 0.0
        rival, p_rival = challenger(belief, post, safe)
        done = p_champion >= tau or rival is None or (certificate and is_local_max(belief, champion))
        if done or (moves == 1 and p_champion >= p_rival):
            if pos != champion:
                pos = champion
                acquire(pos)
            break
        target = rival
        if moves > 1 and p_champion < spread_below and p_rival < spread_below:
            target = choose(belief, joint, post, safe) or rival
        pos = target
        belief.add(pos, *split(acquire(pos)))
        moves -= 1
    return pos
