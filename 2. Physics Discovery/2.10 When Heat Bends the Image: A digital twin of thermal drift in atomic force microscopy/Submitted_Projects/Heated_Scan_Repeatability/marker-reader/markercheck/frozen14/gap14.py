"""Two paid marker returns with an internal or end-of-patch hold.

Requires the unmodified schedule.py API from Study 13A. No case access or I/O.
Only the public heater announcement can change the first pause row.
"""
from dataclasses import dataclass
from math import isfinite
from operator import index

import numpy as np

from ..frozen import schedule
from . import clip14

# Per-return holds in seconds and their placement.
ARMS = {
    "cap1": (1, "cap"), "cap2": (2, "cap"),
    "gap0": (0, "tail"),
    "gap1": (1, "split"), "idle1": (1, "tail"), "stretch1": (1, "stretch"),
    "gap2": (2, "split"), "idle2": (2, "tail"), "stretch2": (2, "stretch"),
}
STEP = 4. / 961.
SEAMS = (62, 107)
ALTERNATE = 50


@dataclass(frozen=True)
class GapVisit(schedule.Visit):
    """Wait after eight complete lines, between every pair, or after the patch.

    duration is active acquisition only. extra is additional elapsed time charged
    by the inherited .end and .release. No in-gap exposures or new encounters.
    """
    placement: str = "tail"

    def __post_init__(self):
        if (self.q != 2 or self.k not in (0, 1) or not isfinite(self.start)
                or self.start < 96 or (index(self.extra), self.placement) not in ARMS.values()):
            raise ValueError("Invalid two-visit paid clock")

    @property
    def cut(self):
        # Both masks start with eight even-numbered local lines. In the
        # odd mask their mean Y equals the full-patch mean exactly.
        return 248 if self.placement == "split" else 0

    @property
    def hiatus(self):
        """Seconds between exposures beyond the usual dwell. Excludes tail idle."""
        return self.extra if self.placement != "tail" else 0

    @property
    def center(self):
        # The midpoint of the observed time span, even with 8/15 lines before
        # the second gap. This preserves the center of the accumulated-slip model.
        return super().center + self.hiatus / 2.

    @property
    def pixels(self):
        t = super().pixels
        if self.cut:
            t[self.cut:] += self.extra
        elif self.placement == "cap":
            t += np.array(clip14.central_offsets(self.samples, self.extra))
        elif self.placement == "stretch":
            t += np.arange(self.samples)*self.extra/(self.samples-1)
        return t


@dataclass(frozen=True)
class GapPath(schedule.Path):
    """Exactly 272 s. Charge the added holds by reducing specimen integration."""
    hold_s: int = 0
    placement: str = "tail"

    def __post_init__(self):
        if (self.price != 272 or self.extra != 0 or self.warm != 80
                or self.seams not in (SEAMS, (ALTERNATE, SEAMS[1]))
                or (index(self.hold_s), self.placement) not in ARMS.values()):
            raise ValueError("Expected warm 80, fixed 272 s, authorized holds and seams")

    @property
    def width(self):
        # Do not also charge a Path.extra surcharge. Each Visit.extra is
        # already included in the row-clock interruption and this dwell debit.
        return super().width - len(self.seams)*self.hold_s/128.

    def visits(self):
        visits = [schedule.Visit(self.warm)]
        elapsed = 0.
        for k, seam in enumerate(self.seams):
            start = 96. + seam*(self.width + .1375) + elapsed
            v = GapVisit(start, 2, k, self.hold_s, self.placement)
            visits.append(v)
            elapsed += v.end - v.start
        return tuple(visits)

    def check(self):
        t = super().check()
        visits = self.visits()
        # 104 s comprises survey and the warm-up phase. 128 specimen lines,
        # two excursions including all settling, the 961 reads and the holds.
        wall = 104. + 128.*(self.width + .1375) + sum(v.end-v.start for v in visits[1:])
        if abs(wall - self.time) > 1.e-8:
            raise ValueError("The holds were not debited exactly once")
        for v in visits[1:]:
            interval = np.full(v.samples-1, STEP)
            if v.cut:
                interval[v.cut-1] += v.extra
            elif v.placement == "cap":
                interval += np.diff(clip14.central_offsets(v.samples, v.extra))
            elif v.placement == "stretch":
                interval += v.extra/(v.samples-1)
            x = v.pixels
            if (not np.allclose(np.diff(x), interval, atol=1.e-10, rtol=0.)
                    or abs(x[0] - (v.start+2.+STEP/2.)) > 1.e-10
                    or abs(x[-1] - (v.end-2.-STEP/2.-v.extra+v.hiatus)) > 1.e-10
                    or abs(v.center-(x[-1]+x[0])/2.) > 1.e-10):
                raise ValueError("Inconsistent retained exposure clock")
        return t


def clock(spec, base, ann):
    """Construct one of ARMS from a Study 13-style [name, [62,107], triangle]."""
    name, rows, kind = spec
    if (name not in ARMS or tuple(rows) != SEAMS or kind != "triangle"
            or index(ann) not in (116, 144, 168, 196)):
        raise ValueError("Unexpected gap14 arm, announcement, seams or route")
    hold, placement = ARMS[name]
    seams = (ALTERNATE, SEAMS[1]) if ann == 144 else SEAMS
    return GapPath(base.warm, seams, 272, hold_s=hold, placement=placement)

def switch_clearance(v, ann):
    """Smallest distance from either candidate heating switch to the patch.

    Uses only the announced time and modeled offsets. A zero means a possible
    switch occurs within the exposure span, including an internal pause.
    """
    if index(ann) not in (116, 144, 168, 196):
        raise ValueError("Unexpected heater announcement")
    t = v.pixels
    return min(max(t[0]-x, x-t[-1], 0.) for x in (ann-15, ann+20))
