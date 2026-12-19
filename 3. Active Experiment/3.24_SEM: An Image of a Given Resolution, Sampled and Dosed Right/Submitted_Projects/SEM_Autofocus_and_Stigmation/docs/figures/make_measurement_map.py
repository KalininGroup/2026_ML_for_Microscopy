"""Measurement-to-parameter map: which acquisition step of rose_adaptive pins down which instrument parameter.

    python docs/figures/make_measurement_map.py            # writes docs/figures/measurement_map.png

Rows follow the order of the SmartSEM calls in docs/video/call_log.txt (S1-a seed 0, profile A) and the
Method section of MIC-challenge-3-24_Report.md. No simulation is run; the figure is a diagram.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
from matplotlib.font_manager import fontManager                          # noqa: E402

OUT = Path(__file__).resolve().parent / "measurement_map.png"
FONT = "Lato" if any(f.name == "Lato" for f in fontManager.ttflist) else "DejaVu Sans"
INK, MUTED, PANEL, LINE, TEAL, RUST = "#102941", "#415D72", "#EDF3F6", "#C7D6DF", "#006E69", "#AF481D"

COLS = ["focus\n(WD of best focus)", "astigmatism\nA1 (x, y)", "fit\nuncertainty σ", "probe current\nand dwell",
        "focus shift after\ncurrent change", "scored image"]
# (step, what is acquired, when, marks per column: 2 = main measurement, 1 = refines or checks)
ROWS = [
    ("Coarse pair", "WD ±6 µm · 20 nm/px · 512×384", "every run", [2, 0, 0, 0, 0, 0]),
    ("Fine pair", "WD ±0.6 µm · 3-4 nm/px", "every run", [2, 2, 2, 0, 0, 0]),
    ("Guard pair", "WD ±0.35 µm · joint refit", "if fit unreliable\n(30 % A, 22 % B)", [1, 1, 1, 0, 0, 0]),
    ("Stigmator check", "WD ±0.35 µm after stig step", "profile B,\nif |A1| > 0.4 µm", [1, 1, 0, 0, 0, 0]),
    ("Current readback", "Get AP_IPROBE after Set", "every run", [0, 0, 0, 2, 1, 0]),
    ("Final frame", "pixel = target / 2.4", "every run", [0, 0, 0, 0, 0, 2]),
]


def draw():
    plt.rcParams.update({"font.family": FONT})
    fig = plt.figure(figsize=(10, 4.3), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(3, 46)
    ax.axis("off")
    x_step, x_when, x0, dx = 1.5, 31.0, 44.5, 9.9          # column layout (axis units)
    y_head, dy = 39.0, 4.6
    ax.text(x_step, 44.2, "Which measurement pins down which parameter", fontsize=14, color=TEAL, weight="bold",
            va="center")
    ax.text(x_step, y_head, "acquisition step", fontsize=10.5, color=MUTED, va="center")
    ax.text(x_when, y_head, "when", fontsize=10.5, color=MUTED, va="center")
    for j, c in enumerate(COLS):
        ax.text(x0 + j * dx, y_head, c, fontsize=9.5, color=INK, ha="center", va="center", linespacing=1.15)
    for i, (step, what, when, marks) in enumerate(ROWS):
        y = y_head - 5.2 - i * dy
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((0.8, y - dy / 2), 98.4, dy, color=PANEL, lw=0, zorder=0))
        ax.text(x_step, y + 0.9, step, fontsize=11.5, color=INK, weight="bold", va="center")
        ax.text(x_step, y - 1.1, what, fontsize=9.5, color=MUTED, va="center")
        ax.text(x_when, y, when, fontsize=9.5, color=MUTED, va="center", linespacing=1.1)
        for j, m in enumerate(marks):
            if m == 2:
                ax.plot(x0 + j * dx, y, "o", ms=13, color=TEAL)
            elif m == 1:
                ax.plot(x0 + j * dx, y, "o", ms=11, mfc="white", mec=TEAL, mew=2)
    yl = y_head - 5.2 - len(ROWS) * dy + 1.0
    ax.plot(x_step + 0.6, yl, "o", ms=11, color=TEAL)
    ax.text(x_step + 2.0, yl, "main measurement", fontsize=9.5, color=INK, va="center")
    ax.plot(x_step + 19.6, yl, "o", ms=9, mfc="white", mec=TEAL, mew=2)
    ax.text(x_step + 21.0, yl, "refines or checks", fontsize=9.5, color=INK, va="center")
    ax.text(x_step + 39.0, yl, "Profile A also reads twin-only values (AP_TWIN_ALPHA, AP_TWIN_CS, AP_PROBE_SIZE);",
            fontsize=9, color=RUST, va="center")
    ax.text(x_step + 39.0, yl - 2.0, "profile B takes them from tables calibrated on twin images.",
            fontsize=9, color=RUST, va="center")
    return fig


if __name__ == "__main__":
    f = draw()
    f.savefig(OUT, dpi=160, facecolor="white")
    print("->", OUT)
