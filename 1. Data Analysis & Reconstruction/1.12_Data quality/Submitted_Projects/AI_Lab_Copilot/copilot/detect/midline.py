"""Did the tip break in the middle of this line? Compares the forward and the backward pass of one line.

    from copilot.detect.midline import MidLineCheck
    check = MidLineCheck()                                  # fresh per scan
    score, pixel = check.step(height_trace, height_retrace) # score >= LEVEL: break inside this line
    conda run -n microhack python -m copilot.detect.midline # test on copilot.samples.tip_break, entries 20-59

Both passes cross the same surface. If the tip breaks between them, the part of the line passed once with the old and once
with the new tip differs; the next line is all new tip, so the sign exists on this one line only. The feedback loop also
makes the passes differ at steep places, in proportion to the slope. So: (1) the difference expected from slope and curvature
is fitted on the last WINDOW lines and subtracted; (2) what remains is compared with what such a slope left over in those
lines (99.5 % quantile per slope class, at least 4 x the noise); (3) the score sums the excess over the line. Causal.
`pixel`: last pixel with an excess, a hint at most: the old-tip part is always the left one, so the break should lie near it
or to its right, but in 4 of 14 found breaks the mark lay 100 to 800 pixels too far right.

Measured on copilot.samples.tip_break, entries 20-59 (40 scans, 1024 lines, level fixed before): break line found in 14 of 19
scans with at least 20 differing pixels on it, 0 of 5 with 1 to 19, 0 of 16 with none (nothing to see there for any method);
no line flagged in the 40 undamaged twins and none besides the break line in the broken ones.

A demonstration for our own loop (idea of the users). Not part of the official alarm: the organisers' simulator changes the
tip only between lines. It sees nothing where the line is flat or the change small. The level was set on entries 0-19.
"""
from __future__ import annotations

import copilot.official.scoring  # noqa: F401  first: sets the DLL folder for numpy's solver

import numpy as np

WINDOW = 64       # earlier lines for the fit and the usual remainder
WARM_UP = 80      # no score before this line
LEVEL = 70.0      # between the strongest undamaged line (56) and the weakest visible break (89) of entries 0-19
CAP = 5.0         # one pixel counts at most this much
_QUANTILES = (0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 1)


class MidLineCheck:
    """Streaming check; a fresh object per scan."""

    def __init__(self) -> None:
        self._count = 0
        self._lines: list[tuple] = []  # per line: normal matrix, right side, |slope|, |remainder|, |difference|

    def step(self, height_trace: np.ndarray, height_retrace: np.ndarray) -> tuple[float, int]:
        """(score, last differing pixel or -1) of this line."""
        t, r = np.asarray(height_trace, float), np.asarray(height_retrace, float)
        d = t - r
        d = d - np.median(d)
        g = np.gradient(0.5 * (t + r))
        c = np.gradient(g)
        X = np.stack([g, *(np.roll(g, k) for k in (1, -1, 2, -2)), np.abs(g), c, np.abs(c)], axis=-1)
        rest, score, pixel = np.zeros_like(d), 0.0, -1
        past = self._lines
        if len(past) >= 16:
            A, b = sum(p[0] for p in past), sum(p[1] for p in past)
            rest = d - X @ np.linalg.solve(A + (1e-6 * np.trace(A) + 1e-9) * np.eye(X.shape[1]), b)
        self._count += 1
        if self._count > WARM_UP:
            slope, left = np.concatenate([p[2] for p in past]), np.concatenate([p[3] for p in past])
            noise = 1.4826 * np.median(np.concatenate([p[4] for p in past]))
            edges = np.unique(np.quantile(slope, _QUANTILES))
            n = len(edges) - 1
            of = lambda v: np.clip(np.searchsorted(edges, v, "right") - 1, 0, n - 1)
            k = of(slope)
            usual = np.maximum.accumulate([np.quantile(left[k == j], 0.995) if (k == j).any() else 0.0 for j in range(n)])
            excess = np.clip(np.abs(rest) / np.maximum(usual[of(np.abs(g))], 4.0 * noise) - 1.0, 0.0, CAP)
            score = float(excess.sum())
            pixel = int(np.flatnonzero(excess)[-1]) if score > 0 else -1
        past.append((X.T @ X, X.T @ d, np.abs(g), np.abs(rest), np.abs(d)))
        if len(past) > WINDOW:
            past.pop(0)
        return score, pixel


def _test(i: int) -> tuple:
    """Truth, scores of the broken scan and of its twin."""
    from copilot.samples.tip_break import make
    out = []
    for broken in (True, False):
        scan, check = make(i, broken=broken), MidLineCheck()
        out.append([check.step(r.height_trace, r.height_retrace) for r in scan["records"]])
        truth = scan["truth"] if broken else truth  # noqa: F821  broken comes first
    return i, truth, np.array(out[0]), np.array(out[1])


def main() -> None:
    import sys
    from concurrent.futures import ProcessPoolExecutor
    first, last = (int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "20-59").split("-"))
    seen, found, hidden, alarms, off = 0, 0, 0, 0, []
    with ProcessPoolExecutor(3) as pool:
        for i, t, a, b in pool.map(_test, range(first, last + 1)):
            y, hit = t["line"], a[t["line"], 0] >= LEVEL
            wrong = int((np.delete(a[:, 0], y) >= LEVEL).sum()), int((b[:, 0] >= LEVEL).sum())
            visible = t["visible_px"] >= 20
            seen, found, hidden, alarms = seen + visible, found + (visible and hit), hidden + (not visible and hit), alarms + (wrong[1] > 0)
            if hit:
                off.append(t["pixel"] - int(a[y, 1]))
            print(f"{i:3d} {t['kind']:15s} {t['pass']:7s} differing px {t['visible_px']:4d}  break line {a[y, 0]:7.1f}  strongest other "
                  f"{np.delete(a[:, 0], y).max():6.1f}  twin {b[:, 0].max():6.1f}  lines wrongly flagged {wrong}  pixel {int(a[y, 1])} of {t['pixel']}", flush=True)
    print(f"breaks with at least 20 differing pixels: {found} of {seen} found; with fewer: {hidden} of {last - first + 1 - seen}; "
          f"undamaged twins with a false flag: {alarms} of {last - first + 1}; break lies right of the marked pixel by {sorted(off)}")


if __name__ == "__main__":
    main()
