"""Draft a soimems geometry file by measuring edges in the clean 15 kV images. A person must still check the overlays.

    PYTHONPATH=src uv run python scripts/fit_soimems.py runs/sam/train/soimems/2 segmentation/geometry/soimems-2.json

Needs left/body/right_15000V_etd.png plus shots.jsonl. At 15 kV every top surface has a bright rim with a one-pixel
jump to the dark surroundings: structures are found between an up and a down jump, and finger type by what the finger touches (body = moving, anchor = fixed).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from microscopy.instrument.fixtures import load_u16


class View:
    def __init__(self, d: Path, name: str):
        row = next(r for r in map(json.loads, (d / "shots.jsonl").read_text().splitlines()) if r["name"] == name)
        ro = row["readouts"]
        self.a = load_u16(d / f"{name}.png").astype(float) / 65535
        self.px = ro["pixel"] * 1e6
        self.cx, self.cy = -ro["stage"]["x"] * 1e6, -ro["stage"]["y"] * 1e6

    def col(self, x):
        return int(np.clip(round((x - self.cx) / self.px + 512), 0, 1023))

    def row(self, y):
        return int(np.clip(round((y - self.cy) / self.px + 384), 0, 767))

    def steps(self, axis, lo, hi, thr=0.3):
        """World positions where brightness jumps, along `axis`, averaged over lo..hi of the other axis.

        Returns (ups, downs): dark -> bright rim = a structure starts; bright rim -> dark = it ends.
        """
        if axis == "y":
            q, n, c = self.a[:, self.col(lo) : self.col(hi) + 1].mean(1), 384, self.cy
        else:
            q, n, c = self.a[self.row(lo) : self.row(hi) + 1].mean(0), 512, self.cx
        d = np.diff(q)
        ups, downs = [], []
        i = 0
        while i < len(d):  # an edge between two pixels is split over neighbouring steps: add them up
            j = i
            while j < len(d) and abs(d[j]) > 0.25 * thr and d[j] * d[i] > 0:
                j += 1
            if j > i and abs(d[i:j].sum()) > thr:
                k = np.average(np.arange(i, j), weights=abs(d[i:j]))
                (ups if d[i] > 0 else downs).append((k + 0.5 - n) * self.px + c)
            i = max(j, i + 1)
        return np.array(ups), np.array(downs)


def spans(steps, lo: float, hi: float) -> list[tuple[float, float]]:
    """Structures lo..hi wide. Rims also jump on their inner side, so of overlapping candidates the widest wins."""
    ups, downs = steps
    cand = sorted(((float(u), float(w)) for u in ups for w in downs if lo <= w - u <= hi), key=lambda p: p[0] - p[1])
    out: list[tuple[float, float]] = []
    for c in cand:
        if all(c[1] <= o[0] or c[0] >= o[1] for o in out):
            out.append(c)
    return sorted(out)


def regular(rows: list[tuple[float, float]]) -> tuple[list[tuple[float, float]], float, float]:
    """Fingers repeat at one pitch with one thickness: fit that comb. Returns (rows, pitch, worst misfit in um)."""
    c, w = np.array([sum(p) / 2 for p in rows]), float(np.median([p[1] - p[0] for p in rows]))
    pitch = float(np.median(np.diff(c)))
    k = np.round((c - c[0]) / pitch)
    all_k, all_c = k, c
    for _ in range(3):  # least squares, dropping rows that do not fit
        res = c - np.polyval(np.polyfit(k, c, 1), k)
        keep = abs(res) <= max(0.3, 2 * np.median(abs(res)))
        k, c = k[keep], c[keep]
    pitch, c0 = np.polyfit(k, c, 1)
    worst = float(abs(c - (c0 + pitch * k)).max())
    k = all_k[abs(all_c - (c0 + pitch * all_k)) < 1.0]  # an end finger may fit a little worse but still counts
    return [(float(c0 + pitch * i - w / 2), float(c0 + pitch * i + w / 2)) for i in range(int(k.min()), int(k.max()) + 1)], pitch, worst


def near(e, g, w=3.0):
    if not len(e) or abs(e - g).min() > w:
        raise ValueError(f"no edge within {w} um of {g}: found {np.round(e, 1)}")
    return float(e[np.argmin(abs(e - g))])


def r2(v):
    return [round(float(x), 2) for x in v]


def fit(d: Path, guess: dict) -> dict:
    """guess: rough body [x0, x1, y0, y1], left/right anchor [x0, x1], anchor y [y0, y1] in um (from the overview)."""
    # outer edges and holes come from the overview: the close-ups are not tall enough
    over, left, right = (View(d, f"{n}_15000V_etd") for n in ("overview", "left", "right"))
    gx0, gx1, gy0, gy1 = guess["body"]
    up, down = over.steps("y", gx0 + 3, gx0 + 8)
    y0, y1 = near(up, gy0), near(down, gy1)
    c0, c1 = (y0 + y1) / 2 - 60, (y0 + y1) / 2 + 60
    x0 = near(left.steps("x", c0, c1, 0.1)[0], gx0)
    x1 = near(right.steps("x", c0, c1, 0.1)[1], gx1)
    out: dict = {"body": ((x0, x1), (y0, y1)), "sides": {}}
    for name, v, b in (("left", left, x0), ("right", right, x1)):
        s = 1 if name == "right" else -1
        g0, g1 = guess[name]
        up, down = over.steps("y", g0 + 6, g1 - 6, 0.15)
        ay = near(up, guess["ay"][0]), near(down, guess["ay"][1])
        up, down = v.steps("x", c0, c1, 0.1)
        ax = near(up, g0), near(down, g1)
        a = ax[0] if s > 0 else ax[1]  # the anchor edge that faces the body
        m = (a + b) / 2
        # a finger's type is decided by what it touches: look in the strips right beside the body and the anchor
        moving = spans(v.steps("y", *sorted((b + s * 1.5, b + s * 4.5))), 1.5, 5)
        fixed = spans(v.steps("y", *sorted((a - s * 4.5, a - s * 1.5))), 1.5, 5)

        found = len(moving), len(fixed)
        moving, p_m, e_m = regular(moving)
        fixed, p_f, e_f = regular(fixed)

        # the comb can be taller than the close-up: keep adding rows while the overview shows a finger there
        seen = [sum(p) / 2 for p in spans(over.steps("y", m - 12, m + 12, 0.2), 1.5, 5.5)]

        def extend(rows, pitch, seen=seen):
            rows = list(rows)
            for step, end in ((-pitch, 0), (pitch, -1)):
                while True:
                    nxt = rows[end][0] + step, rows[end][1] + step
                    if not any(abs(sum(nxt) / 2 - c) < 0.9 for c in seen):
                        break
                    rows.insert(0, nxt) if end == 0 else rows.append(nxt)
            return rows

        moving, fixed = extend(moving, p_m), extend(fixed, p_f)

        def tip(rows, want_up, v=v, m=m, ends=(a, b)):
            lim, t = sorted(ends), []
            for p in rows:
                c = sum(p) / 2
                e = v.steps("x", c - 0.5, c + 0.5, 0.3)[0 if want_up else 1]
                e = e[(e > m) if not want_up else (e < m)]
                e = e[(e > lim[0] + 1) & (e < lim[1] - 1)]
                if len(e):
                    t.append(e[0] if want_up else e[-1])
            return float(np.median(t))

        out["sides"][name] = {"ax": ax, "ay": ay, "moving": moving, "fixed": fixed,
                              "info": (found, p_m, p_f, max(e_m, e_f)), "moving_tip": tip(moving, s < 0), "fixed_tip": tip(fixed, s > 0)}
    # etch holes: dark squares; project the dark pixels onto each axis
    r0, r1, k0, k1 = over.row(y0 + 3), over.row(y1 - 3), over.col(x0 + 3), over.col(x1 - 3)
    inner = gaussian_filter(over.a[r0:r1, k0:k1], 1.5)
    dark = inner < 0.8 * np.median(inner)

    def centres(m, origin):
        q = m > 0.5 * np.percentile(m, 98)
        e = np.flatnonzero(np.diff(np.r_[0, q.astype(int), 0]))
        return [origin + (i + j) / 2 * over.px for i, j in zip(e[::2], e[1::2], strict=True) if 3 < (j - i) * over.px < 12]

    out["hx"], out["hy"] = centres(dark.mean(0), (k0 - 512) * over.px + over.cx), centres(dark.mean(1), (r0 - 384) * over.px + over.cy)
    return out


HOLE = 7.2  # um, measured on seed 1


def to_geometry(f: dict, seed: int) -> dict:
    (x0, x1), (y0, y1) = f["body"]
    shapes = [{"class": "moving_body", "x": r2((x0, x1)), "y": r2((y0, y1))}]
    for cx in f["hx"]:
        for cy in f["hy"]:
            shapes.append({"class": "background", "what": "etch hole", "x": r2((cx - HOLE / 2, cx + HOLE / 2)),
                           "y": r2((cy - HOLE / 2, cy + HOLE / 2))})
    for name, s in f["sides"].items():
        right = name == "right"
        shapes.append({"class": "anchor", "what": name, "x": r2(s["ax"]), "y": r2(s["ay"])})
        for cls, start in (("moving", x1 if right else x0), ("fixed", s["ax"][0] if right else s["ax"][1])):
            for p in s[cls]:
                shapes.append({"class": f"{cls}_finger", "what": name, "x": r2(sorted((start, s[f"{cls}_tip"]))), "y": r2(p)})
    return {"specimen": "soimems", "seed": seed,
            "note": "Drafted by scripts/fit_soimems.py. World micrometres (0,0 = stage centre, +x right, +y down). "
                    "Painted in order. Springs, leads, pads and the outer frame stay background.",
            "classes": {"background": 0, "moving_finger": 1, "fixed_finger": 2, "anchor": 3, "moving_body": 4}, "shapes": shapes}


def main() -> int:
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    guess = json.loads(Path("segmentation/geometry/soimems-guess.json").read_text())[d.name]
    f = fit(d, guess)
    for n, s in f["sides"].items():
        (nm, nf), pm, pf, err = s["info"]
        w = s["moving"][0][1] - s["moving"][0][0], s["fixed"][0][1] - s["fixed"][0][0]
        print(f"seed {d.name} {n}: moving {len(s['moving'])} (found {nm}), fixed {len(s['fixed'])} (found {nf}), "
              f"thick {w[0]:.2f}/{w[1]:.2f}, pitch {pm:.2f}/{pf:.2f}, worst misfit {err:.2f} um, "
              f"tips {s['moving_tip']:.1f}/{s['fixed_tip']:.1f}")
    print(f"seed {d.name} body {[r2(v) for v in f['body']]}, holes {len(f['hx'])} x {len(f['hy'])}")
    g = to_geometry(f, int(d.name))
    head = {k: v for k, v in g.items() if k != "shapes"}
    text = json.dumps(head)[:-1] + ', "shapes": [\n ' + ",\n ".join(json.dumps(s) for s in g["shapes"]) + "\n]}\n"
    json.loads(text)
    out.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
