"""Build all README figures from the simulator and the published summaries."""

from html import escape
from pathlib import Path

import numpy as np

from afm.benchmark import compare
from afm.evidence import rate, table, total
from afm.example import surface

ROOT = Path(__file__).parent
W = 720
STYLE = """
text {font-family:Arial,Helvetica,sans-serif; font-variant-numeric:tabular-nums}
.ink{color:#172d40}.mid{color:#53677b}.rule{color:#cbd5df}
.sea{color:#007466}.rust{color:#b44013}.blue{color:#3b60aa}
@media (prefers-color-scheme:dark){
.ink{color:#e6edf3}.mid{color:#adbccc}.rule{color:#394b5d}
.sea{color:#4ddabe}.rust{color:#ff996c}.blue{color:#99b9ff}
}
"""


class Figure:
    def __init__(self, title, height):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" role="img"><title>{escape(title)}</title><style>{STYLE}</style>'
        ]

    def text(self, x, y, label, size=17, color="ink", anchor="start", bold=False):
        self.parts.append(
            f'<text class="{color}" x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}" fill="currentColor">{escape(str(label))}</text>'
        )

    def path(self, xy, color="rule", width=1, dash="none"):
        coord = " ".join(f"{x:.2f},{y:.2f}" for x, y in xy)
        self.parts.append(
            f'<polyline class="{color}" points="{coord}" fill="none" stroke="currentColor" stroke-width="{width}" stroke-linejoin="round" stroke-dasharray="{dash}"/>'
        )

    def line(self, x, y, u, v, *args):
        self.path([(x, y), (u, v)], *args)

    def dot(self, x, y, color="sea", r=4):
        self.parts.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" class="{color}" fill="currentColor"/>'
        )

    def save(self, name):
        (ROOT / (name + ".svg")).write_text("\n".join([*self.parts, "</svg>"]) + "\n")


def curves():
    z, x = surface(64)
    ids = np.random.default_rng(114).permutation(len(x))
    # Chosen to illustrate a narrow dip missed at stride five.
    pixel = 3597
    i = int(np.flatnonzero(ids[512:] == pixel)[0])
    y = x[pixel]
    predictions = {
        label: (cols, p[i], e[i])
        for label, cols, p, e in compare(x[ids[:512]], x[ids[512:]], 30)
    }
    cols, p, _ = predictions["adaptive"]
    g = Figure("Simulated force versus nominal travel and pointwise error", 401)
    t = g.text
    t(8, 24, "Force (nN)", 19, bold=True)
    g.line(202, 18, 234, 18, "mid", 3)
    t(241, 24, "Original")
    g.line(337, 18, 371, 18, "sea", 2.6, "7 4")
    t(379, 24, "Rebuilt")
    g.dot(482, 18, "sea", 4.6)
    t(494, 24, "Kept")
    t(704, 24, "SIMULATION", 15, "mid", "end", True)
    X = lambda a: 66 + 9.81 * a
    Y = lambda a: 151 - 19 * a
    for tick in (-4, -2, 0, 2, 4):
        g.line(66, Y(tick), 695, Y(tick), "mid" if tick == 0 else "rule")
        t(53, Y(tick) + 6, tick, 16, "mid", "end")
    g.path(zip(X(z), Y(y)), "mid", 3.3)
    g.path(zip(X(z), Y(p)), "sea", 2.35, "6 4")
    for j in cols:
        g.dot(X(z[j]), Y(y[j]), "sea", 4)
    g.path([(X(z[y.argmax()]) + 6, Y(y.max())), (113, 53), (128, 53)], "mid", 1.3)
    t(134, 59, "Maximum force", 17, "ink", bold=True)
    g.line(X(z[y.argmin()]) + 7, Y(y.min()), 385, 219, "mid", 1.3)
    t(394, 225, "Late minimum", 17, "ink", bold=True)
    t(420, 102, "Approach  ←", 17, "mid")
    t(539, 179, "→  Withdrawal", 17, "mid")
    t(9, 263, "Rebuilt − original (nN)", 17, bold=True)
    t(699, 263, "30 retained  /  120 predicted", 16, "mid", "end")
    for v in [-0.2, 0, 0.2]:
        h = 308 - v * 143
        t(53, h + 5, f"{v:g}", 15, "mid", "end")
        g.line(66, h, 695, h, "mid" if v == 0 else "rule")
    g.path(zip(X(z), 308 - 143 * (p - y)), "blue", 1.6)
    for a in [0, 16, 32, 48, 64]:
        t(X(a), 359, a, 16, "mid", "middle")
    t(380, 390, "Nominal probe travel (nm)", 18, "ink", "middle")
    g.save("curve")

    g = Figure("Two sampling choices on the same simulated withdrawal branch", 283)
    t = g.text
    t(10, 22, "Force (nN)", 17, bold=True)
    t(710, 22, "WITHDRAWAL   /   SIMULATION", 14, "mid", "end", True)
    for i, (label, (a, b, e)) in enumerate(predictions.items()):
        start = 56 + 352 * i
        color = ("rust", "sea")[i]
        t(
            start,
            54,
            ["Every fifth reading", "Physics-guided selection"][i],
            19,
            color,
            bold=True,
        )
        sub = np.arange(100, 116)
        X = lambda u, left=start: left + 14.45 * (u - 16)
        Y = lambda v: 92 - 32 * v
        for v in [0, -2, -4]:
            g.line(start, Y(v), start + 286, Y(v))
            t(start - 10, Y(v) + 5, v, 15, "mid", "end")
        for q in [16, 24, 32]:
            t(X(q), 240, q, 15, "mid", "middle")
        g.path(zip(X(z[sub]), Y(y[sub])), "mid", 2.8)
        g.path(zip(X(z[sub]), Y(b[sub])), color, 2.6, "6 4")
        for q in np.intersect1d(sub, a):
            g.dot(X(z[q]), Y(y[q]), color, 4.5)
        t(start, 77, f"Error in minimum  {e[3]:.2f} nN", 16)
    t(368, 274, "Nominal probe travel (nm)", 17, "ink", "middle")
    g.save("selection")


def validation():
    rows = table("offsets")
    g = Figure("All starting positions compared with adaptive reconstruction", 247)
    t = g.text
    t(7, 23, "Kept", 17, bold=True)
    t(121, 23, "Curves within all four limits (%)", 18, bold=True)
    t(596, 23, "Best uniform", 16, "mid", "end", True)
    t(708, 23, "Adaptive", 16, "sea", "end", True)
    X = lambda n: 120 + (n - 50) * 7.26
    for q in range(50, 101, 10):
        g.line(X(q), 38, X(q), 175)
        t(X(q), 195, q, 15, "mid", "middle")
    for i, k in enumerate((30, 50, 75)):
        y = 59 + i * 51
        a, *u = [rate([r]) for r in rows if int(r["k"]) == k]
        t(7, y + 6, f"{k} / 150", 18)
        g.line(X(max(u)), y, X(a), y, "sea", 2)
        for n, offset in enumerate(sorted(u)):
            h = (
                y + 8 * (n - len(u) + 1)
                if n + 1 == len(u)
                else y + 8 * ((-1) ** n) * ((n // 2) + 1)
            )
            g.dot(X(offset), h, "mid", 3.4)
        g.dot(X(a), y, "sea", 6)
        t(596, y + 6, f"{max(u):.2f}%", 18, "mid", "end")
        t(708, y + 6, f"{a:.2f}%", 19, "sea", "end", True)
    g.dot(14, 225, "mid", 4)
    t(27, 231, "Even spacing, all starting positions", 16, "mid")
    g.dot(373, 225, "sea", 5)
    t(386, 231, "Adaptive sampling", 16, "sea")
    g.save("validation")


def storage():
    rows = table("storage")
    g = Figure("Deflection channel sizes and largest errors", 217)
    t = g.text
    t(7, 23, "Representation", 17, bold=True)
    t(256, 23, "Storage (MB)", 17, bold=True)
    t(709, 23, "Worst error (nN)", 17, "ink", "end", True)
    for i, (lab, key) in enumerate(
        zip(
            [
                "Original deflection",
                "Lossless delta + Zstd",
                "SZ3 alone",
                "Adaptive + SZ3",
            ],
            [None, "delta-zstd", "SZ3", "half-SZ3-0.099"],
        )
    ):
        r = [v for v in rows if v["method"] == (key or "SZ3")]
        mb = total(r, "encoded_bytes" if key else "raw_bytes") * 5 / len(r) / 1e6
        err = ["Reference", "Exact", None, None][
            i
        ] or f"{max(float(v['worst_nN']) for v in r):.3f}"
        y = 58 + 43 * i
        col = "sea" if i == 3 else "mid"
        t(7, y + 6, lab, 17, "sea" if i == 3 else "ink", bold=i == 3)
        g.line(257, y, 257 + mb * 2.29, y, col, 11)
        t(552, y + 6, f"{mb:.2f}", 18, col, "end", i == 3)
        t(709, y + 6, err, 18, "ink", "end")
    g.save("storage")


def transfer():
    rows = table("transfer")
    g = Figure("Neural reconstruction after holding out each frequency on SEBS", 290)
    t = g.text
    t(7, 22, "Held out", 17, bold=True)
    t(156, 22, "Curves within limits (%)", 17, bold=True)
    t(591, 22, "Standard", 16, "mid", "end", True)
    t(708, 22, "Guided", 16, "sea", "end", True)
    X = lambda v: 156 + 10.6 * (v - 35)
    for v in [35, 45, 55, 65]:
        g.line(X(v), 39, X(v), 209)
        t(X(v), 231, v, 15, "mid", "middle")
    for i, h in enumerate([20, 40, 60, 80]):
        y = 57 + i * 45
        a, b = [
            rate([r for r in rows if r["scan"] == "P" + str(h) and r["method"] == key])
            for key in ["nn", "physics_nn"]
        ]
        t(7, y + 6, f"{h} kHz", 18, bold=h == 60)
        g.line(X(a), y, X(b), y, "sea", 2)
        g.dot(X(a), y, "mid", 5)
        g.dot(X(b), y, "sea", 4.8)
        t(591, y + 6, f"{a:.2f}%", 18, "mid", "end", h == 60)
        t(708, y + 6, f"{b:.2f}%", 18, "sea", "end", h == 60)
    g.dot(15, 263, "mid", 5)
    t(27, 269, "Standard network", 17, "mid")
    g.dot(259, 263, "sea", 5)
    t(271, 269, "Network with contact and probe features", 17, "sea")
    g.save("transfer")


if __name__ == "__main__":
    curves()
    validation()
    storage()
    transfer()
