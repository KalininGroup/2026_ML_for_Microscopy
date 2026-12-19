"""Render a short README replay with actual observations from the first random start."""

from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont
from matplotlib import get_data_path

ROOT = Path(__file__).resolve().parents[1]
FONTS = Path(get_data_path()) / "fonts" / "ttf"
BG = "#102d37"
TEXT = "#f7fcfa"
SUB = "#b2cdd0"
GREEN = "#6ce5bf"
ORANGE = "#ffaf78"
LINE = "#38545d"
BLUE = "#9bc4ff"
CASES = ["one-off", "patch", "tip"]
NAMES = ["One bad reading", "Insulating patch", "Weak tip"]
ACTIONS = ["Reject reading 11", "Keep the region", "Stop and refit"]
TITLES = [
    "Three scans, one identical low reading",
    "Check both neighbors",
    "Repeat the site or revisit a reference",
    "A second reference confirms the drop",
    "Three causes, three different decisions",
]
NOTES = [
    "All 128 points on the first low curve match. What would you measure next?",
    "Only A has normal neighbors. A local patch and a weak tip still look alike.",
    "A recovers. B has a stable reference. In C even a known site reads low.",
    "Both old sites in C now give about a tenth of their starting current.",
    "One illustrative replay. See the matched experiment for all 200 starts.",
]


def load():
    s = (ROOT / "demo" / "index.html").read_text().split("const data = ", 1)[1]
    runs = json.JSONDecoder().raw_decode(s)[0]["runs"]["32400"]
    paths = [runs[k]["traces"]["adaptive"] for k in CASES]
    assert [x["decision"][10] for x in paths] == ["artifact", "novelty", "quarantine"]
    assert (
        paths[0]["roles"][13] == "repeat"
        and paths[0]["sites"][13] == paths[0]["sites"][10]
    )
    assert paths[1]["sites"][13] == paths[1]["sites"][9]
    assert paths[2]["sites"][13:15] == [paths[2]["sites"][9], paths[2]["sites"][6]]
    assert paths[2]["stop"] == 15
    assert all(p["roles"][11:13] == ["neighbour", "neighbour"] for p in paths)
    return paths


def slide(paths, step):
    image = Image.new("RGB", (1200, 570), BG)
    draw = ImageDraw.Draw(image)

    def text(x, y, s, size=20, color=TEXT, bold=False, align="lm", width=None):
        font = ImageFont.truetype(
            FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size
        )
        x0, y0, x1, y1 = draw.textbbox((x, y), s, font=font, anchor=align)
        assert (
            0 <= x0 < x1 <= 1200
            and 0 <= y0 < y1 <= 570
            and (not width or x1 - x0 <= width)
        ), s
        draw.text((x, y), s, fill=color, font=font, anchor=align)

    text(42, 39, "CONDUCTIVE AFM    /    MATCHED REPLAY", 17, GREEN, True)
    text(1156, 39, "RANDOM START 32400     ·     SIMULATION", 15, SUB, True, "rm")
    text(40, 92, TITLES[step], 37, TEXT, True)
    for i in range(5):
        x = 43 + i * 224
        draw.rounded_rectangle((x, 133, x + 216, 138), 2, GREEN if i <= step else LINE)
    for x, s in zip(
        [44, 196, 416, 694, 961],
        [
            "SCAN",
            "11    /    SITE",
            "12–13    /    NEARBY",
            "14–15    /    CHECK",
            "ACTION",
        ],
    ):
        text(x, 178, s, 16, SUB, True)
    for i, p in enumerate(paths):
        y = 241 + i * 100
        draw.line((43, y - 46, 1158, y - 46), fill=LINE, width=1)
        col = (BLUE, GREEN, ORANGE)[i]
        draw.ellipse((43, y - 20, 83, y + 20), fill=col)
        text(63, y - 1, chr(65 + i), 22, BG, True, "mm")
        curr = p["currents"]

        def bar(x, vals, width, lab, color):
            text(x, y - 12, lab, 21, color, True, width=width)
            for j, v in enumerate(vals):
                by = y + 12 + j * 9
                draw.rounded_rectangle((x, by, x + 145, by + 5), 2, fill=LINE)
                draw.rounded_rectangle(
                    (x, by, x + min(1, v / 70) * 145, by + 5), 2, fill=color
                )

        bar(196, [curr[10]], 155, f"{curr[10]:.2f} pA", TEXT)
        if step >= 1:
            bar(416, curr[11:13], 207, f"{curr[11]:.2f}  /  {curr[12]:.2f}", TEXT)
        if step >= 2:
            checks = curr[13 : (15 if i == 2 and step >= 3 else 14)]
            bar(694, checks, 202, "  /  ".join(f"{c:.2f}" for c in checks), col)
            text(
                694,
                y - 35,
                (
                    "Repeat",
                    f"Reference, was {curr[9]:.1f}",
                    f"Was {curr[9]:.1f}  /  {curr[6]:.1f}"
                    if step >= 3
                    else f"Reference, was {curr[9]:.1f}",
                )[i],
                14,
                SUB,
            )
        if step >= 4:
            text(961, y - 11, ACTIONS[i], 20, col, True, width=209)
            text(961, y + 17, NAMES[i], 17, SUB)
        else:
            text(961, y, "Pending", 17, SUB)
    draw.line((43, 493, 1158, 493), fill=LINE, width=1)
    text(43, 529, NOTES[step], 19, TEXT, width=930)
    text(1156, 529, "CURRENT IN pA", 15, SUB, True, "rm")
    return image


if __name__ == "__main__":
    paths = load()
    frames = [slide(paths, s) for s in range(5)]
    frames[0].save(
        ROOT / "results" / "three-causes.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[2600, 2800, 3200, 3000, 4600],
        loop=0,
        optimize=True,
    )
