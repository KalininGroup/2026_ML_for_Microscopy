"""Causal replay of consecutive real frames with a row-scan schedule.

For frame t the policy returns the rows to scan from the history of frames < t only (rows scanned,
their values, reconstructions, uncertainty).  Only then the engine reveals those rows of frame t;
the reconstructor sees the revealed rows and the history, never the frame.  Every scanned row is
counted, including frame 0 and any full or calibration scan a policy asks for.

Reconstructors (all return measured rows unchanged and a raw per-pixel std):
  Linear  fixed baseline: per-column linear interpolation of the current frame's rows
  Prev    previous-frame method: unmeasured rows are copied from the previous reconstruction
          (affine intensity match on the rows measured now; every archive frame is separately
          rescaled to its own 0..max range, so raw levels are not comparable between frames)
  Fusion  linear interpolation + gain * (previous detail lost by the same row set)
"""
from __future__ import annotations

import numpy as np

from . import masks, recon as R


class History:
    """Everything a policy or reconstructor may read at frame t: frames < t only."""

    def __init__(self, shape):
        self.shape = shape
        self.rows, self.vals, self.recon, self.std, self.aux = [], [], [], [], []

    def __len__(self):
        return len(self.rows)

    def age(self):
        """Frames since each row was last measured (large if never)."""
        H = self.shape[0]
        age = np.full(H, 10 ** 6)
        for back, rows in enumerate(reversed(self.rows), 1):
            sel = age[rows] == 10 ** 6
            age[rows[sel]] = back
        return age


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def loo_rows(vals, rows):
    """Leave-one-out linear prediction residual of every interior measured row from its two
    measured neighbours.  Returns (index into rows, residual (n,W), l, r)."""
    rows = np.asarray(rows)
    if len(rows) < 3:
        return np.zeros(0, int), np.zeros((0, vals.shape[1])), np.zeros(0), np.zeros(0)
    l = (rows[1:-1] - rows[:-2]).astype(np.float64)
    r = (rows[2:] - rows[1:-1]).astype(np.float64)
    pred = (r[:, None] * vals[:-2] + l[:, None] * vals[2:]) / (l + r)[:, None]
    return np.arange(1, len(rows) - 1), vals[1:-1] - pred, l, r


def roughness_profile(vals, rows, H, alpha):
    """Row profile s(y) of the bridge increment variance implied by the leave-one-out residuals:
    E|e_i|^2 = s * (l*r/(l+r))**alpha.  Measured data only."""
    idx, e, l, r = loo_rows(vals, rows)
    if len(idx) == 0:
        return np.ones(H)
    s = (e ** 2).mean(1) / (l * r / (l + r)) ** alpha
    return np.interp(np.arange(H), np.asarray(rows)[idx], s)


def affine_match(P, rows, vals):
    """Least-squares a*P+b matching the previous estimate to the rows measured now."""
    p, v = P[rows].ravel(), vals.ravel()
    pc = p - p.mean()
    den = float(pc @ pc)
    a = float(pc @ (v - v.mean())) / den if den > 0 else 1.0
    if not np.isfinite(a) or a <= 0.05 or a > 20:
        a = 1.0
    return a * P + (v.mean() - a * p.mean())


col_bridge_std = R.col_bridge_std


# ----------------------------------------------------------------------------
# reconstructors
# ----------------------------------------------------------------------------

class Linear:
    name = "linear"
    alpha = 1.0

    def reconstruct(self, rows, vals, hist):
        H, W = hist.shape
        mask = masks.rows_mask((H, W), rows)
        obs = np.zeros((H, W))
        obs[rows] = vals
        rec = R.linear(obs, mask)
        aux = dict(rough=roughness_profile(vals, rows, H, self.alpha), kind="gap")
        return rec, col_bridge_std(obs, mask), aux


class Prev:
    """Previous-frame method."""
    name = "prev"

    def reconstruct(self, rows, vals, hist):
        H, W = hist.shape
        mask = masks.rows_mask((H, W), rows)
        obs = np.zeros((H, W))
        obs[rows] = vals
        if len(hist) == 0:
            rec = R.linear(obs, mask)
            return rec, col_bridge_std(obs, mask), dict(kind="row", innov=np.ones(H), cold=True)
        P = affine_match(hist.recon[-1], rows, vals)
        inn = ((vals - P[rows]) ** 2).mean(1)                      # prediction error on rows measured now
        age = hist.age()
        # per-row prediction error per frame of age, spread to all rows
        rate = inn / np.minimum(age[rows], 50)
        prof = np.interp(np.arange(H), rows, rate)
        prev = hist.aux[-1]
        if not prev.get("cold"):
            prof = 0.5 * prof + 0.5 * prev["innov"]
        rec = R.finish(P, obs, mask)
        age_now = np.where(mask[:, 0], np.minimum(age, 50) + 0.0, 0.0)   # unmeasured rows keep ageing
        std = np.sqrt(prof * age_now)[:, None] * np.ones((1, W))
        return rec, np.where(mask, std, 0.0), dict(kind="row", innov=prof)


class Fusion:
    """Linear interpolation of the current rows plus the previous frame's detail:
        x = lin_R(X) + g * (P - lin_R(P)),  P = affine-matched previous reconstruction.
    The gain g in [0,1] is fitted on measured rows only (leave-one-out residuals of X against
    those of P), so a changed scene falls back to the linear baseline."""
    name = "fusion"
    alpha = 1.0

    def __init__(self, gain="loo"):
        self.gain = gain

    def reconstruct(self, rows, vals, hist):
        H, W = hist.shape
        mask = masks.rows_mask((H, W), rows)
        obs = np.zeros((H, W))
        obs[rows] = vals
        lin = R.linear(obs, mask)
        if len(hist) == 0:
            return lin, col_bridge_std(obs, mask), dict(rough=roughness_profile(vals, rows, H, self.alpha), kind="gap", g=0.0)
        P = affine_match(hist.recon[-1], rows, vals)
        detail = P - R.linear(np.where(mask, 0.0, P), mask)
        if self.gain == "loo":
            _, ex, _, _ = loo_rows(vals, rows)
            _, ep, _, _ = loo_rows(P[rows], rows)
            den = float((ep * ep).sum())
            g = float(np.clip((ex * ep).sum() / den, 0.0, 1.0)) if den > 0 else 0.0
        else:
            g = float(self.gain)
        rec = R.finish(lin + g * detail, obs, mask)
        # the field left to interpolate is D = X - g*P; its roughness drives uncertainty and the policy
        D = vals - g * P[rows]
        Dobs = np.zeros((H, W))
        Dobs[rows] = D
        aux = dict(rough=roughness_profile(D, rows, H, self.alpha), kind="gap", g=g)
        return rec, col_bridge_std(Dobs, mask), aux


class Spatial:
    """Any single-frame reconstructor f(obs, mask) -> (recon, std) used frame by frame."""

    def __init__(self, fn, name):
        self.fn, self.name, self.alpha = fn, name, 1.0

    def reconstruct(self, rows, vals, hist):
        H, W = hist.shape
        mask = masks.rows_mask((H, W), rows)
        obs = np.zeros((H, W))
        obs[rows] = vals
        rec, std = self.fn(np.where(mask, np.nan, obs), mask)
        return rec, std, dict(rough=roughness_profile(vals, rows, H, self.alpha), kind="gap")


# ----------------------------------------------------------------------------
# row selection by dynamic programming
# ----------------------------------------------------------------------------

def gap_cost_profile(s, alpha=1.0, max_gap=None):
    """C[a,b] = sum_{a<y<b} s(y) * ((y-a)(b-y)/(b-a))**alpha, top[a] / bot[b] for the frame edges
    (one-sided, variance s*d**alpha)."""
    H = len(s)
    C = np.full((H, H), np.inf)
    for L in range(1, H):
        if max_gap and L > max_gap:
            break
        if L == 1:
            C[np.arange(H - 1), np.arange(1, H)] = 0.0
            continue
        j = np.arange(1, L)
        w = (j * (L - j) / L) ** alpha
        C[np.arange(H - L), np.arange(L, H)] = np.correlate(s, w, mode="valid")[1:H - L + 1]
    d = np.arange(H, dtype=np.float64)
    top = np.array([(s[:a] * (a - d[:a]) ** alpha).sum() for a in range(H)])
    bot = np.array([(s[b + 1:] * (d[b + 1:] - b) ** alpha).sum() for b in range(H)])
    if max_gap:
        top[max_gap:] = np.inf
        bot[:H - max_gap] = np.inf
    return C, top, bot


def gap_cost_gram(M):
    """Exact squared error of per-column linear interpolation for a frame with row Gram matrix
    M = X X^T: C[a,b] = sum over rows strictly between a and b, plus edge costs."""
    H = M.shape[0]
    dg = np.diag(M)
    C = np.zeros((H, H))
    C[np.tril_indices(H)] = np.inf
    for L in range(2, H):
        a = np.arange(H - L)[:, None]
        j = np.arange(1, L)[None, :]
        y, b, t = a + j, a + L, j / L
        c = (M[y, y] + (1 - t) ** 2 * dg[a] + t ** 2 * dg[b] - 2 * (1 - t) * M[y, a] - 2 * t * M[y, b]
             + 2 * t * (1 - t) * M[a, b])
        C[a[:, 0], b[:, 0]] = np.maximum(c, 0).sum(1)
    E = dg[:, None] + dg[None, :] - 2 * M                    # |X_y - X_a|^2
    top = np.array([E[:a, a].sum() for a in range(H)])
    bot = np.array([E[b + 1:, b].sum() for b in range(H)])
    return C, top, bot


def dp_rows(C, top, bot, k):
    """k rows minimising top[r0] + sum C[r_i, r_{i+1}] + bot[r_last]."""
    H = len(top)
    k = int(min(k, H))
    best = top.copy()
    arg = []
    for _ in range(1, k):
        cand = best[:, None] + C                               # (a, b)
        arg.append(np.argmin(cand, axis=0))
        best = cand[arg[-1], np.arange(H)]
    b = int(np.argmin(best + bot))
    rows = [b]
    for a in reversed(arg):
        b = int(a[b])
        rows.append(b)
    rows = np.array(sorted(set(rows)))
    assert len(rows) == k, (len(rows), k)
    return rows


# ----------------------------------------------------------------------------
# policies
# ----------------------------------------------------------------------------

def uniform_rows(H, k, phase=0.5):
    """k evenly spaced rows; phase in [0,1) shifts the comb by a fraction of the spacing."""
    return np.unique(np.clip(np.floor((np.arange(k) + phase % 1.0) * H / k), 0, H - 1).astype(int))


class Uniform:
    """Fixed schedule: the same evenly spaced rows in every frame."""
    name = "uniform"

    def choose(self, t, k, hist, frame_name):
        return uniform_rows(hist.shape[0], k)


class UniformEnds:
    """Fixed schedule: evenly spaced rows including the first and last row of the frame."""
    name = "uniform_ends"

    def choose(self, t, k, hist, frame_name):
        return np.unique(np.round(np.linspace(0, hist.shape[0] - 1, k)).astype(int))


class Interleaved:
    """Fixed schedule: evenly spaced rows whose phase advances every frame (golden-ratio steps), so
    successive frames cover different rows.  Does not look at any measurement."""
    name = "interleaved"

    def choose(self, t, k, hist, frame_name):
        return uniform_rows(hist.shape[0], k, 0.5 + t * 0.6180339887498949)


class RandomRows:
    """Fixed schedule: the organizer's random_rows mask (CLI seed rule) for this frame."""
    name = "random"

    def choose(self, t, k, hist, frame_name):
        from pathlib import Path
        H, W = hist.shape
        rng = np.random.default_rng(masks.cli_seed(Path(frame_name).stem, "random_rows", 0))
        m = masks.scar.make_mask((H, W), [("random_rows", {"fraction": (H - k) / H})], seed=int(rng.integers(2 ** 32)))
        return np.where(~m[:, 0])[0]


class Adaptive:
    """Next-frame rows from the reconstructor's own error model of the previous frames.

    kind 'gap' (linear, fusion, spatial): roughness profile s(y) -> rows minimising the expected
    interpolation error sum_gaps sum_y s(y) * bridge(y)**alpha by dynamic programming.
    kind 'row' (previous-frame method): expected error of an unmeasured row is its predicted change
    rate times its age; scan the k rows with the largest value.
    floor mixes the profile with its mean (floor=1 gives the uniform schedule), smooth is the
    Gaussian width in rows, ema the weight of older frames, max_gap bounds the widest gap as a
    multiple of the uniform spacing.  Frame 0 has no history: uniform rows.
    """
    name = "adaptive"

    def __init__(self, alpha=1.0, floor=0.3, smooth=4.0, ema=0.5, max_gap=4.0, jitter=True, trust=False, explore=0.0):
        self.alpha, self.floor, self.smooth, self.ema, self.max_gap, self.jitter = alpha, floor, smooth, ema, max_gap, jitter
        self.trust, self.explore = trust, explore
        self.state = None
        self._pred = None

    def reset(self):
        self.state = None
        self._pred = None

    def _trust(self, hist):
        """Rank correlation between the profile that placed the last frame's rows and the roughness
        those rows then showed (measured rows only).  1 = the profile predicted the frame, 0 = it
        did not (scene changed): the next schedule is shrunk towards evenly spaced rows."""
        if self._pred is None:
            return 1.0
        rows = hist.rows[-1]
        idx, e, l, r = loo_rows(hist.vals[-1], rows)
        if len(idx) < 8:
            return 1.0
        real = (e ** 2).mean(1) / (l * r / (l + r)) ** self.alpha
        pred = self._pred[rows[idx]]
        ra, rb = np.argsort(np.argsort(real)), np.argsort(np.argsort(pred))
        c = np.corrcoef(ra, rb)[0, 1]
        return float(np.clip(c, 0.0, 1.0)) if np.isfinite(c) else 0.0

    def choose(self, t, k, hist, frame_name):
        H = hist.shape[0]
        if len(hist) == 0:
            self.state = None
            self._pred = None
            return uniform_rows(H, k)
        from scipy.ndimage import gaussian_filter1d
        aux = hist.aux[-1]
        if aux["kind"] == "row":
            score = aux["innov"] * np.minimum(hist.age(), 50)
            score = gaussian_filter1d(score, self.smooth, mode="nearest") if self.smooth > 0 else score
            score = (1 - self.floor) * score + self.floor * score.mean() * np.minimum(hist.age(), 50) / np.minimum(hist.age(), 50).mean()
            return np.sort(np.argsort(-score, kind="stable")[:k])
        s = aux["rough"]
        s = gaussian_filter1d(s, self.smooth, mode="nearest") if self.smooth > 0 else s
        if self.state is not None and self.ema > 0:
            s = self.ema * self.state + (1 - self.ema) * s
        self.state = s
        floor = self.floor
        if self.trust:
            floor = 1.0 - self._trust(hist) * (1.0 - self.floor)
        self._pred = s
        if self.explore:
            # roughness is only known at measured rows: add ignorance growing with the distance to the
            # nearest row measured in the last frame (in units of the even spacing)
            rows = hist.rows[-1]
            y = np.arange(H)
            j = np.clip(np.searchsorted(rows, y), 1, len(rows) - 1)
            dist = np.minimum(np.abs(y - rows[j - 1]), np.abs(rows[j] - y))
            s = s + self.explore * s.mean() * dist / (H / k)
        s = (1 - floor) * s + floor * s.mean()
        mg = int(np.ceil(self.max_gap * H / k)) if self.max_gap else None
        C, top, bot = gap_cost_profile(s / s.mean(), self.alpha, mg)
        return dp_rows(C, top, bot, k)


class Oracle:
    """NOT CAUSAL - diagnostic ceiling only.  Rows that minimise the true linear-interpolation
    error of the frame being scanned (lag=0) or of the true previous frame (lag=1)."""

    def __init__(self, frames, lag=0):
        self.frames, self.lag, self.name = frames, lag, "oracle" if lag == 0 else f"oracle_lag{lag}"
        self._cache = {}

    def choose(self, t, k, hist, frame_name):
        s = max(t - self.lag, 0)
        if s not in self._cache:
            X = self.frames[s]
            self._cache[s] = gap_cost_gram(X @ X.T)
        return dp_rows(*self._cache[s], k)


# ----------------------------------------------------------------------------
# engine
# ----------------------------------------------------------------------------

class Scanner:
    """Online scheduling + reconstruction, one frame at a time (what a microscope controller calls):

        sc = Scanner((H, W), fraction=0.25, policy=Adaptive(...), reconstructor=Linear())
        rows = sc.next_rows()              # rows to scan in the coming frame (sorted, exactly k)
        recon, std = sc.submit(values)     # values: (k, W) lines measured at those rows

    The policy only ever receives the history of submitted frames; the frame being scanned does
    not exist for it until its rows are submitted.  replay() below drives exactly this object.
    """

    def __init__(self, shape, fraction, policy, reconstructor):
        self.shape = tuple(shape)
        self.k = max(2, int(round(fraction * self.shape[0])))
        self.policy, self.reconstructor = policy, reconstructor
        self.hist = History(self.shape)
        self.t = 0
        self._rows = None
        if hasattr(policy, "reset"):
            policy.reset()

    def next_rows(self, frame_name=""):
        H = self.shape[0]
        rows = np.asarray(self.policy.choose(self.t, self.k, self.hist, frame_name), int)
        assert len(rows) == self.k == len(set(rows.tolist())) and rows.min() >= 0 and rows.max() < H, "schedule must return k distinct rows"
        self._rows = np.sort(rows)
        return self._rows.copy()

    def submit(self, vals):
        assert self._rows is not None, "call next_rows() first"
        rows, vals = self._rows, np.array(vals, np.float64)
        assert vals.shape == (len(rows), self.shape[1])
        rec, std, aux = self.reconstructor.reconstruct(rows, vals, self.hist)
        assert np.array_equal(rec[rows], vals)                  # measured lines returned unchanged
        h = self.hist
        h.rows.append(rows); h.vals.append(vals); h.recon.append(rec); h.std.append(std); h.aux.append(aux)
        self.t += 1
        self._rows = None
        return rec, std


def replay(frames, names, policy, reconstructor, fraction, score=None, keep=False):
    """frames: list of (H,W) float arrays in chronological order.  Returns per-frame records.
    score(t, recon, std, mask) -> dict is called with the truth outside the causal path."""
    H, W = frames[0].shape
    sc = Scanner((H, W), fraction, policy, reconstructor)
    out = []
    for t, (X, name) in enumerate(zip(frames, names)):
        rows = sc.next_rows(name)
        rec, std = sc.submit(X[rows])                           # the only access to frame t
        r = dict(t=t, frame=name, rows_measured=len(rows), rows_total=H)
        if score is not None:
            r.update(score(t, rec, std, masks.rows_mask((H, W), rows)))
        if keep:
            r.update(_rows=rows, _recon=rec, _std=std)
        out.append(r)
    return out
