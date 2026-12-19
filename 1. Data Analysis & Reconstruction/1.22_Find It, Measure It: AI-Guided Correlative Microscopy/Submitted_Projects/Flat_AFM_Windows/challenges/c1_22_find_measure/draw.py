"""One picture per sample: the image, what was found and how sure, where to measure first and why."""

import matplotlib

matplotlib.use("Agg")
import cv2, textwrap, numpy as np, matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from find import G, stretch

COLOUR = {
    "island": "#00c8ff",
    "bit": "#e4572e",
    "hole": "#f2c14e",
    "hill": "#9b5de5",
    "low area": "#f58be0",
    "thick area": "#00a896",
    "no relief": "#9e9e9e",
    "relief only": "#00e5ff",
    "inclusion": "#e4572e",
    "dark defect": "#f2c14e",
    "bright speck": "#c5e1a5",
    "scratch": "#43aa4b",
    "other line": "#43aa4b",
    "scan artefact or scratch": "#a5d6a7",
    "edge or thread": "#43aa4b",
    "filament": "#2a9df4",
    "bundle": "#f58be0",
    "matrix piece": "#9e9e9e",
    "pore": "#ff1744",
    "crack": "#ff1744",
    "not named: no EDS here": "#ffffff",
    "Si or Ta signal": "#e4572e",
    "Si or Ta signal in a pore": "#b5651d",
    "Al signal": "#8d6e63",
    "Al signal in a pore": "#8d6e63",
    "noise": "#757575",
    "noise of the map": "#757575",
    "mount": "#bdbdbd",
    "zone of packed grains": "#9b5de5",
    "Si particle": "#e4572e",
    "Ta particle": "#e4572e",
    "Al particle": "#8d6e63",
}
CAVEAT = (
    "Percentages are the program's own estimates. The test on the polymer did not confirm them: "
    "said 80 %, right 98 %; said 86 %, right 67 %."
)
MORE = ["#00a896", "#ff8c42", "#5e60ce", "#b5179e"]


def name_colour(c, extra):
    if c in COLOUR:
        return COLOUR[c]
    if c not in extra:
        extra[c] = MORE[len(extra) % len(MORE)]
    return extra[c]


def many(c, n):
    c = {"bit": "raised bit", "island": "flat island", "dark defect": "dark spot"}.get(c, c)
    if n > 1 and c.endswith("signal in a pore"):
        return c.replace("signal in a pore", "signals in pores")
    if c == "no relief":
        return "mark without relief" if n == 1 else "marks without relief"
    if c == "relief only":
        return "step seen only by AFM" if n == 1 else "steps seen only by AFM"
    if n > 1 and c == "scan artefact or scratch":
        return "scan artefacts or scratches"
    if c == "edge or thread":
        return c if n == 1 else "edges or threads"
    return c if n == 1 or c.endswith(("relief", "ore grains")) else c + ("es" if c.endswith("ch") else "s")


def counted(c, n):
    """An alloy is one material in several pieces, not several alloys."""
    return f"{c}, {n} piece{'s' if n > 1 else ''}" if c.endswith("alloy") else f"{n} {many(c, n)}"


def spots(P):
    """Very dark spots are called pores in the table; in the pictures only 'perhaps', with what the AFM said."""
    read = [o["measured"] for o in P.O if o["kind"] == "void" and o["measured"]]
    n = sum(o["cls"] == "pore" for o in P.everything())
    return f"{n} very dark spots, perhaps pores " + (
        f"(AFM read {len(read)} like them: {sum(r['relief'] == 'sunk' for r in read) or 'none'} lower)"
        if read
        else "(not tested)"
    )


def outline(ax, m, px, **k):
    for c in cv2.findContours(m.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        c = np.vstack([c[:, 0], c[:1, 0]])
        ax.plot((c[:, 0] + 0.5) * px[0], (c[:, 1] + 0.5) * px[1], **k)


def base(ax, P, g):
    W, H = P.s.size
    ax.imshow(g, cmap="gray", extent=(0, W, H, 0), interpolation="nearest")
    ax.set(xlim=(0, W), ylim=(H, 0), xticks=[], yticks=[])


def tag(ax, W, box, t, c, ls="-"):
    """A box with its label on the first free side."""
    x, y, w, h = box
    s = 0.02 * W
    H = ax.get_ylim()[0]
    u, v = (0.016 + 0.017 * len(t)) * W, 0.036 * W
    used = ax.__dict__.setdefault("_labels", [])
    v *= 1.12
    if w < s:
        x, w = x - (s - w) / 2, s
    if h < s:
        y, h = y - (s - h) / 2, s
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="black", lw=5, ls=ls))
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=c, lw=3, ls=ls))
    m = 0.004 * W
    best = None
    for px_, py_ in (
        (x + w + m, y + h / 2 - v / 2),
        (x - u - m, y + h / 2 - v / 2),
        (x + w / 2 - u / 2, y - v - m),
        (x + w / 2 - u / 2, y + h + m),
        (x + w + m, y - m),
        (x + w + m, y + h - v),
        (x - u - m, y),
        (x - u - m, y + h - v),
        (x, y - v - m),
        (x + w - u, y - v - m),
        (x, y + h + m),
        (x + w - u, y + h + m),
    ):
        out = max(0, -px_) + max(0, px_ + u - W) + max(0, -py_) + max(0, py_ + v - H)
        hit = sum(
            max(0, min(px_ + u, a + c_) - max(px_, a)) * max(0, min(py_ + v, b + d) - max(py_, b)) for a, b, c_, d in used
        ) / (u * v)
        q = out / u * 5 + hit
        if best is None or q < best[0] - 1e-9:
            best = (q, px_, py_)
        if q < 1e-9:
            break
    _, a, b = best
    used.append((a, b, u, v))
    ax.text(
        a + u / 2,
        b + v / 2,
        t,
        color=c,
        ha="center",
        va="center",
        fontsize=21,
        fontweight="bold",
        bbox=dict(fc="black", alpha=0.65, lw=0, pad=1.5),
    )


def write(ax, lines, width=58, size=16, step=0.0245, y=1.0):
    """lines: (key, colour, text, bold)."""
    import re

    ax.axis("off")
    for k, c, t, bold in lines:
        if k:
            ax.text(0, y, k, fontsize=size + 3, fontweight="bold", color=c, va="top", transform=ax.transAxes)
        t = re.sub(r"(?<=\d) (?=(s|%|nm|um|um2)\b|%)", "\u00a0", t)
        big = 7 if t.startswith("ON NEW GROUND") else 0  # a number stays with its unit
        for l in textwrap.wrap(t, width - (8 if bold else 0)):
            ax.text(
                0.065 if k else 0,
                y,
                l,
                fontsize=size + (1 if bold else 0) + big,
                fontweight="bold" if bold else "normal",
                va="top",
                transform=ax.transAxes,
            )
            y -= step * (1.08 if bold else 1) * (1.45 if big else 1)
        y -= 0.011
    return y


def sample(name, fields, path, words=True):
    """Picture 1: the image, what was found, where to measure, and what it costs. words=False: the three images only, without percentages."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    n = len(fields)
    fig, A = plt.subplots(
        n,
        4,
        figsize=(36, (15.4 if words else 11.6) * n),
        gridspec_kw=dict(width_ratios=[1, 1, 1, 0.82], wspace=0.04, hspace=0.2 if words else 0.28),
        squeeze=False,
    )
    big = 25 if words else 30
    small_print = 16 if words else 22
    if words:
        fig.text(0.125, 0.9, CAVEAT, fontsize=24, color="#b00020", fontweight="bold")
    for (f, P, R), ax in zip(fields, A):
        px = P.px
        W, H = P.s.size
        g = stretch(G(P.d["I"], 0.7), P.X["mask"])
        extra = {}
        E = P.everything()
        cnt = {}
        blank = sum(bool(o.get("blank")) for o in E)
        for a in ax[:3]:
            base(a, P, g)
        bar = 5 if W < 35 else 10 if W < 100 else 100
        ax[0].add_patch(Rectangle((0.04 * W, 0.93 * H), bar, 0.012 * H, color="white", ec="black"))
        ax[0].text(
            0.04 * W + bar / 2,
            0.92 * H,
            f"{bar} um",
            color="white",
            ha="center",
            va="bottom",
            fontsize=19,
            fontweight="bold",
            bbox=dict(fc="black", alpha=0.5, lw=0, pad=2),
        )
        ax[0].set_title(f"{f.replace('_', ' ')}: {'BSD sum' if P.d['q'] else 'SE'}", fontsize=big)
        for o in sorted(E, key=lambda o: -o["area_um2"]):
            if "noise" in o["cls"]:
                continue
            c = name_colour(o["cls"], extra)
            if not o.get("blank"):
                cnt.setdefault(o["cls"], []).append(o["sure"])
            if o["kind"] == "mount":
                continue
            if o["kind"] == "region":
                t = np.zeros((1000, 1000, 4))
                t[o["mask"]] = (*to_rgb(c), 0.33)
                ax[1].imshow(t, extent=(0, W, H, 0), interpolation="nearest")
                continue
            sure = o["sure"] >= 0.8
            thin = P.X["spacing"]["packed"]
            lw = 3.2 if o["kind"] in ("body", "group") else (1.8 if sure else 1.2) if thin else 2.6
            outline(
                ax[1],
                o["mask"],
                px,
                color=c,
                lw=lw,
                ls="-" if sure else (0, (3, 1.2)),
                path_effects=(
                    []
                    if thin or o["kind"] == "line"
                    else [pe.Stroke(linewidth=lw + 1.6, foreground="black", alpha=0.55), pe.Normal()]
                ),
            )
        small = {o["cls"] for o in E if o["kind"] in ("small", "spot", "line", "mount", "void")} | {"matrix piece"}
        rows = sorted(cnt.items(), key=lambda t: (t[0] in small, -len(t[1])))
        rows, more = (rows, []) if len(rows) <= 8 else (rows[:7], rows[7:])
        hand = (
            [
                Line2D(
                    [],
                    [],
                    color=name_colour(c, extra),
                    lw=5,
                    label=(
                        spots(P).replace("spots, ", "spots,\n").replace("them: ", "them:\n")
                        if c == "pore"
                        else counted(c, len(s)) + (f", {100 * np.mean(s):.0f} %" if words else "")
                    ),
                )
                for c, s in rows
            ]
            + (
                [
                    Line2D(
                        [],
                        [],
                        color="white",
                        lw=5,
                        label=f"and {sum(len(s) for _, s in more)} other small marks of {len(more)} kinds",
                    )
                ]
                if more
                else []
            )
            + ([Line2D([], [], color="white", lw=5, label=f"{blank} not named: no element data there")] if blank else [])
        )
        L = ax[1].legend(
            handles=hand,
            loc="upper center" if words else "upper right",
            bbox_to_anchor=(0.5 if words else 1.0, -0.01),
            ncol=2,
            fontsize=small_print,
            frameon=False,
            columnspacing=1.0,
            handlelength=1.4,
        )
        ax[1].set_title("found (dashed: below 80 % sure)" if words else "found (dashed: less sure)", fontsize=big)
        for o in E:
            if o["kind"] == "line" and P.solid:
                outline(ax[2], o["mask"], px, color="#43aa4b", lw=0.7)
        wish = [w for w in P.wishes if w["instrument"] == "AFM"][:3]
        other = [w for w in P.wishes if w["instrument"] != "AFM"][:3]
        C = P.costs
        key = []
        noise = P.d["eds"] and not P.solid
        eds = (
            ""
            if not P.d["eds"]
            else (
                f"Element maps, already taken: {P.eds_s / 60:.0f} min, and they show only noise here. "
                if noise and P.eds_s
                else (
                    f"Element maps, already taken: {P.eds_s / 60:.0f} min. "
                    if P.eds_s
                    else "Element maps, already taken: time not recorded. "
                )
            )
        )
        be = C.get("break_even_approach_s")
        top = 8 if len(P.steps) <= 8 else 4
        if P.steps:
            key += [
                (
                    "",
                    "",
                    f"{eds}AFM time: {P.time:.0f} s"
                    + (f" ({C['single_windows']} places, then one scan)." if P.big else f" ({C['single_windows']} places)."),
                    True,
                ),
                ("", "", verdict(P), True),
                (
                    "",
                    "",
                    f"The move to a new place is not recorded in the files; we assume 30 s. Break-even: {be:.0f} s. With faster moves picking places is cheaper, with slower ones the scan of the rectangle.",
                    False,
                ),
                ("", "", stopped(P), False),
            ]
        else:
            key += [("", "", f"{eds}No AFM data in this field: nothing to compare.", True)]
        for s in P.steps[top:]:
            x, y, w, h = s["box"]
            ax[2].add_patch(Rectangle((x, y), w, h, fill=False, ec="#ffd166", lw=1.5))
        for s in sorted(P.steps[:top], key=lambda s: s["box"][2] * s["box"][3]):
            tag(ax[2], W, s["box"], str(s["n"]), "#ffd166")
        for s in P.steps[:top]:
            key.append((str(s["n"]), "#b8860b", result(s), False))
        if len(P.steps) > top:
            r = P.steps[top:]
            key.append(
                (
                    "",
                    "",
                    f"Places {r[0]['n']} to {r[-1]['n']} (thin boxes): the same questions. All {len(P.steps)} are enlarged and listed in {f}_windows.png.",
                    False,
                )
            )

        def group(W_, letters, colour, ls, text):
            T = {}
            for k, w in zip(letters, W_):
                tag(ax[2], W, w["box"], k, colour[0], ls)
                T.setdefault(text(w), []).append(k)
            for t, k in T.items():
                key.append(("" if len(k) > 1 else k[0], colour[1], (", ".join(k) + ": " if len(k) > 1 else "") + t, False))

        group(
            wish,
            "ABC",
            ("#ff6b6b", "#d62828"),
            "--",
            lambda w: f"AFM, {w['seconds']} s, still wanted: {plain(w['why'])}"
            + (" (not in this data set)" if w["tried"] else ""),
        )
        group(other, "XYZ", ("#7bdff2", "#0077b6"), "-", lambda w: f"{w['instrument']}: {w['why']}")
        ax[2].set_title("where to measure", fontsize=big)
        ax[2].legend(
            handles=[
                Line2D([], [], color="#e0a800", lw=5, label="AFM places, in this order"),
                *([Line2D([], [], color="#ff6b6b", lw=5, ls="--", label="AFM still wanted")] if wish else []),
                *([Line2D([], [], color="#4cc9e8", lw=5, label="another instrument")] if other else []),
                *([Line2D([], [], color="#43aa4b", lw=5, label="scratches, avoided")] if P.solid else []),
            ],
            loc="upper center" if words else "upper left",
            bbox_to_anchor=(0.5 if words else 0.08, -0.01),
            ncol=2 if words else 1,
            fontsize=small_print,
            frameon=False,
            columnspacing=1.0,
            handlelength=1.4,
        )
        if other:
            key.append(
                (
                    "",
                    "",
                    "The time of an EDS spectrum or of a finer SE scan is not recorded in the files, so it is not counted above.",
                    False,
                )
            )
        U = P.unseen()
        elsewhere = len(P.extra) - (U["objects"] if U else 0)
        if U:
            key.append(
                (
                    "",
                    "",
                    f"Empty-looking ground, {U['area_um2']:.0f} um2 measured. Objects that the fast image does not show: {U['objects']}. Per 100 um2: {U['per_100um2']:.0f}, range {U['low']:.0f} to {U['high']:.0f} (95 %)."
                    + (
                        f" {elsewhere} more {'was' if elsewhere == 1 else 'were'} met in windows placed for other reasons."
                        if elsewhere
                        else ""
                    ),
                    False,
                )
            )
        write(ax[3], key) if words else ax[3].remove()
    fig.savefig(path, dpi=70, bbox_inches="tight", facecolor="white")
    plt.close(fig)


KIND = {
    "composition": "#1e88e5",
    "relief, read by AFM": "#d84315",
    "relief, from the BSD slopes": "#fb8c00",
    "scratches: relief (not measured)": "#ffcc80",
    "relief (more or less film)": "#fb8c00",
    "relief, as in measured look-alikes": "#ffd180",
    "composition and relief": "#8e24aa",
    "unclear": "#bdbdbd",
    "neither seen": "#bdbdbd",
}


def evidence(name, fields, path):
    """Picture 2: composition or relief; the answer to a request; BSD height against AFM; what each name rests on."""
    n = len(fields)
    fig = plt.figure(figsize=(36, 13.6 * n))
    if any(f.startswith("polymer") for f, P, R in fields):
        fig.text(0.125, 0.9, CAVEAT, fontsize=24, color="#b00020", fontweight="bold")
    outer = fig.add_gridspec(n, 4, width_ratios=[1, 1, 0.82, 1.0], wspace=0.07, hspace=0.1)
    for row, (f, P, R) in enumerate(fields):
        W, H = P.s.size
        px = P.px
        g = stretch(G(P.d["I"], 0.7), P.X["mask"])
        a = fig.add_subplot(outer[row, 0])
        base(a, P, g)
        n_of = {}
        for o in P.everything():
            if o["kind"] == "line" and P.solid:
                n_of["scratches: relief (not measured)"] = n_of.get("scratches: relief (not measured)", 0) + 1
                outline(a, o["mask"], px, color=KIND["scratches: relief (not measured)"], lw=0.9)
                continue
            if o["kind"] in ("mount", "line", "spot", "group") or o.get("blank") or "noise" in o["cls"] or o.get("zone"):
                continue
            v = (
                ("composition", {})
                if o["kind"] == "region"
                else ("relief" if P.solid else "relief (more or less film)", {}) if o["kind"] == "afm only" else P.contrast(o)
            )
            v = v[0]
            v = (
                "relief, read by AFM"
                if v == "relief" and o["measured"]
                else "relief, from the BSD slopes" if v == "relief" else v
            )
            n_of[v] = n_of.get(v, 0) + 1
            if o["kind"] == "region":
                t = np.zeros((1000, 1000, 4))
                t[o["mask"]] = (*to_rgb(KIND[v]), 0.16 if o["comp"] % 2 else 0.3)
                a.imshow(t, extent=(0, W, H, 0), interpolation="nearest")
            else:
                outline(a, o["mask"], px, color=KIND[v], lw=1.8)
        a.set_title(f"{f.replace('_', ' ')}: what makes the contrast", fontsize=25)
        a.legend(
            handles=[
                Line2D([], [], color=KIND[k], lw=5, label=f"{k}: {v}") for k, v in sorted(n_of.items(), key=lambda t: -t[1])
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.01),
            ncol=2,
            fontsize=15,
            frameon=False,
            columnspacing=1.0,
            handlelength=1.4,
        )
        b = fig.add_subplot(outer[row, 1])
        base(b, P, g)
        r = next((q for q in R if not q["refused"]), None)
        T = []
        if r:
            for k, w in enumerate(r["list"][:5], 1):
                s = w.get("side_um") or max(1.5, 0.03 * W)
                tag(b, W, (w["x_um"] - s / 2, w["y_um"] - s / 2, s, s), str(k), "#ffd166")
                T.append(
                    (
                        str(k),
                        "#b8860b",
                        (
                            f"x {w['x_um']}, y {w['y_um']} um: relief {w['relief_times_median']} x the median, {100 * (w['share_of_material'] or 0):.0f} % of the window is the material, {100 * w['scratched']:.0f} % scratched."
                            if "side_um" in w
                            else f"x {w['x_um']}, y {w['y_um']} um: {w['cls'].replace('in a pore', 'in a very dark spot')}, {100 * w['sure']:.0f} % sure"
                            + (
                                f", {w['height_nm']:+.0f} nm" + (" (AFM)." if w["height_is"] == "AFM" else " (rough, from BSD).")
                                if w["height_nm"] is not None
                                else ", height not known."
                            )
                        )
                        + (f" Next: {w['next']}" if k == 1 else ""),
                        False,
                    )
                )
        b.set_title("answer to a request in words", fontsize=25)
        head = (
            [
                ("", "", f"Request: \"{r['request']}\"", True),
                ("", "", f"Answer: {r['answer']} Evidence: {', '.join(r['list'][0]['evidence'])}.", False),
            ]
            if r
            else []
        )
        c = fig.add_subplot(outer[row, 2])
        lines = (
            head
            + T
            + [
                ("", "", f"Request: \"{q['request']}\"", True) if j == 0 else ("", "", f"Answer: {q['answer']}.", False)
                for q in R
                if q["refused"]
                for j in (0, 1)
            ]
        )
        write(c, lines, 46, 16)
        sub = outer[row, 3].subgridspec(2, 1, height_ratios=[0.62, 0.38], hspace=0.05)
        geo(fig, sub[0], P)
        t = fig.add_subplot(sub[1])
        more = len(P.extra)
        key = [("", "", "What each name rests on, and what the AFM said", True)] + (
            [("", "", f"Counts without the {more} objects that only the AFM showed.", False)] if more else []
        )
        T = {}
        for v in P.table_v:
            T.setdefault(v["family"], []).append(v)
        for fam, V in list(T.items())[:8]:
            n = sum(v["number"] for v in V)
            if fam == "pore":
                key.append(("", "", spots(P) + ".", False))
                continue
            said = "; ".join(v["verdict"] for v in V if v["measured"]) or "not measured"
            said = said.replace("the name is not tested by AFM", "AFM cannot test the name")
            key.append(("", "", f"{counted(fam, n)} ({V[0]['name_rests_on']}): {said}.", False))
        write(t, key, 66, 13, 0.052)
    fig.savefig(path, dpi=70, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def geo(fig, spec, P):
    """BSD height against AFM, in nm: the large scan when there is one, and the windows with the strongest relief."""
    Q = P.geom
    W = Q["windows"]
    p = lambda v: "-" if v is None else f"{v:.2f}"
    if not W:
        a = fig.add_subplot(spec)
        write(
            a,
            [
                (
                    "",
                    "",
                    "Height from the fast images: none. "
                    + (
                        "This field has no quadrant images (BSD), and SE alone gives no height."
                        if P.d["hsaved"] is None
                        else "No window was measured completely, so nothing to compare."
                    ),
                    True,
                )
            ],
            60,
            16,
            0.05,
        )
        return
    num = lambda i: next((v["n"] for v in P.steps if v["box"] == P.maps[i][0]), "?")
    bad = [i for i in range(len(W)) if W[i]["correlation"] < 0.5]
    good = [w["correlation"] for w in W if w["correlation"] >= 0.5]
    O_, L = Q["own"], Q["large_scan"]
    shape = (
        f"The shape follows the AFM in {len(good)} of {len(W)} windows"
        + (f" (correlation {min(good):.2f} to {max(good):.2f})" if good else "")
        + (
            f"; not in window {', '.join(str(num(i)) for i in bad)} ({', '.join(p(W[i]['correlation']) for i in bad)})"
            if bad
            else ""
        )
        + "."
    )
    rest = Q["explained_as_saved_without_the_strongest_window"]
    top = int(np.argmax([w["afm_rms_nm"] ** 2 * P.maps[i][2].sum() for i, w in enumerate(W)]))
    step = next((v for v in P.steps if v["box"] == P.maps[top][0]), None)
    where = P.O[step["target"]]["cls"] if step and step["target"] is not None else f"window {num(top)}"
    rows = [("", "", "Height from the fast images (BSD) against AFM: share explained (1 perfect, 0 none)", True)]
    if L:
        rows.append(("", "", f"ON NEW GROUND: {p(L['explained_with_factor'])}", True))
        rows.append(
            (
                "",
                "",
                f"({L['area_um2']:.0f} um2 of the large scan that no window had measured; our own height from the four quadrants {p(O_['large_scan']['explained_with_factor'])}. The scan is levelled line by line, which leaves stripes.)",
                False,
            )
        )
    rows.append(
        (
            "",
            "",
            ("Inside the windows used: " if L else "In the windows: ")
            + f"{p(Q['explained_as_saved'])} as saved by the instrument, {p(Q['explained_with_factor'])} with a factor from the other windows (ours: {p(O_['explained_as_saved'])} and {p(O_['explained_with_factor'])}).",
            False,
        )
    )
    if rest is not None and rest < 0.2:
        rows.append(
            (
                "",
                "",
                f"Careful: these numbers come from the {where}. The other {len(W) - 1} windows together give {p(rest)}.",
                True,
            )
        )
    rows.append(("", "", shape, False))
    k = sorted(range(len(W)), key=lambda i: -W[i]["afm_rms_nm"])[: 2 if P.wide else 3]
    n = len(k) + bool(P.wide)
    s = spec.subgridspec(3, max(3, n), height_ratios=[1.35, 1, 1], hspace=0.04, wspace=0.05)
    write(fig.add_subplot(s[0, :]), rows, 66, 14, 0.083)
    show = (
        [(P.wide[0], *[x for x in P.wide[1:]], L["factor_from_windows"] if L else 1.0, f"scan {P.big[1] + 1}", True)]
        if P.wide
        else []
    ) + [(*P.maps[i], W[i]["factor_from_other_windows"] or 1.0, f"window {num(i)}", False) for i in k]
    for c, (box, h, ok, r, q, fac, name, line) in enumerate(show):
        ok = np.isfinite(h)
        y, x = np.mgrid[: h.shape[0], : h.shape[1]]
        A = np.c_[x[ok], y[ok], np.ones(ok.sum())]
        B = np.c_[x.ravel(), y.ravel(), np.ones(x.size)]
        lev = lambda z: z - (B @ np.linalg.lstsq(A, z[ok], rcond=None)[0]).reshape(z.shape)
        b0 = 1000 * P.d["hsaved"][r, q]
        b0 = b0 - np.median(b0, 1, keepdims=True) if line else b0
        z1, z2 = lev(fac * G(b0, 1)), lev(G(np.where(ok, h, np.nanmedian(h)), 1))
        m = max(np.percentile(np.abs(z2), 99), 3)
        for j, (z, t) in enumerate(((z1, "BSD"), (z2, "AFM"))):
            e = fig.add_subplot(s[1 + j, c])
            e.imshow(z, cmap="RdBu_r", vmin=-m, vmax=m)
            e.set(xticks=[], yticks=[])
            e.text(
                0.03,
                0.96,
                f"{t}, {name}" if j == 0 else f"{t}, +-{m:.0f} nm",
                transform=e.transAxes,
                va="top",
                fontsize=14,
                fontweight="bold",
                bbox=dict(fc="white", alpha=0.75, lw=0, pad=2),
            )


def windows(fields, out):
    """For a field with many small windows: the part of the image that holds them, enlarged, every box numbered, and the list of the readings."""
    for f, P, R in fields:
        if len(P.steps) <= 8:
            continue
        W, H = P.s.size
        B = np.array([s["box"] for s in P.steps])
        x0, y0 = np.maximum(B[:, :2].min(0) - 1.5, 0)
        x1, y1 = np.minimum((B[:, :2] + B[:, 2:]).max(0) + 1.5, (W, H))
        z = max(x1 - x0, y1 - y0)
        fig, ax = plt.subplots(1, 2, figsize=(34, 17), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.03))
        base(ax[0], P, stretch(G(P.d["I"], 0.5), P.X["mask"]))
        ax[0].set(xlim=(x0, x0 + z), ylim=(y0 + z, y0))
        col = plt.get_cmap("tab20")
        rows = [("", "", f"{f.replace('_', ' ')}: every AFM place, in order", True)]
        used = []
        for s in P.steps:
            x, y, w, h = s["box"]
            c = col((s["n"] - 1) % 20)
            ax[0].add_patch(Rectangle((x, y), w, h, fill=False, ec="black", lw=6))
            ax[0].add_patch(Rectangle((x, y), w, h, fill=False, ec=c, lw=3.5))
            a, b = x + 0.02 * z, y + 0.02 * z
            while any(abs(a - p) < 0.035 * z and abs(b - q) < 0.03 * z for p, q in used) and a < x + w:
                a += 0.036 * z
            while any(abs(a - p) < 0.035 * z and abs(b - q) < 0.03 * z for p, q in used):
                b += 0.031 * z
            used.append((a, b))
            ax[0].text(
                a,
                b,
                str(s["n"]),
                color="black",
                fontsize=24,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(fc=c, ec="black", lw=1, pad=3),
            )
            rows.append((str(s["n"]), "black", result(s), False))
        ax[0].set_title("the part of the image that the AFM covers, enlarged", fontsize=27)
        write(ax[1], rows, 104, 18, 0.0225)
        fig.savefig(out / f"{f}_windows.png", dpi=62, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def plain(t):
    """The plan's short notes in words that need no explanation."""
    import re

    t = re.sub(r"; (\d+) look alike", lambda m: f"; {m.group(1)} similar object" + ("" if m.group(1) == "1" else "s"), t)
    return re.sub(r"\bisland\b", "flat island", re.sub(r"\bbit\b", "raised bit", t))


def verdict(P):
    C = P.costs
    w, h = C["same_places_um"]
    W, H = P.s.size
    t = C["scan_same_places_s"]
    n, p = C["single_windows"], C["single_windows_s"]
    box = f"the rectangle around them ({w:.0f} x {h:.0f} um, {100 * w * h / W / H:.0f} % of the field)"
    return (
        f"The {n} places cost {p} s; one scan of only {box} costs {t} s. "
        + ("Picking places is cheaper." if p < t else "The scan of this rectangle is cheaper.")
        + f" Scanning the whole field would take {C['scan_whole_image_s']} s."
    )


def stopped(P):
    r = P.reason
    extra = r.split("; ", 1)[1] if "; " in r else ""
    parts = [
        (("no AFM reading of " if q.startswith("never") else "readings that do not agree yet for ") + q.split(": ")[1])
        for q in extra.split("; ")
        if ": " in q
    ]
    extra = "; ".join(parts).replace("bit", "raised bit").replace("island", "flat island")
    why = (
        "every kind of object was read twice with the same result, or often enough to see that it varies"
        if r.startswith("families")
        else (
            "the scan has read the rectangle around the places"
            if P.big
            else (
                "one scan of the rectangle would now cost less than more places, but does not fit in the 20 min given"
                if "no longer fits" in r
                else r.split(";")[0]
            )
        )
    )
    return f"Why it stopped: {why}." + (f" Open: {extra}." if extra else "")


def result(s):
    n = len(s["answers"])
    if s["target"] is None and s["why"].startswith("looks"):
        return (
            "Looks empty: is there something that the fast images cannot show? "
            + (f"{s['new']} new object{'s' if s['new'] != 1 else ''} found." if s["new"] else "Nothing new.")
            + (f" {n} known small mark{'s' if n > 1 else ''} read." if n else "")
        )
    if s["target"] is None:
        return f"One scan of the rectangle around these places: {n} more objects read, and {s['new']} that the fast image does not show."
    a = next((r for r in s["answers"] if r["id"] == s["target"] + 1), None)
    t = plain(s["why"])
    t = t[0].upper() + t[1:]
    t += "." if t[-1] not in ".)?" else ""
    name = {"bit": "raised bit", "island": "flat island"}
    if a:
        t += (
            " AFM: "
            + (
                f"{name.get(a['found'], a['found'])}, "
                if a["found"]
                and (a["found"] != a["predicted"] or a["relief"])
                and a["found"] not in (None, "dark defect", "pore")
                else ""
            )
            + (f"{a['height_nm']:+.0f} nm, no more than the roughness" if a["relief"] == "flat" else f"{a['height_nm']:+.0f} nm")
            + ("" if a["softness_z"] is None else ", soft" if a["softness_z"] < -1 else ", not soft")
            + "."
        )
    else:
        t += " No reading: cut by the edge of the AFM data."
    if n - bool(a):
        t += f" {n - bool(a)} other object{'s' if n - bool(a) > 1 else ''} in the window read too."
    return t
