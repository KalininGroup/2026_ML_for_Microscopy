"""Figures for the notebooks, the live display and the PDF."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

import live as V
import pipelines as L

INK, MUTED = "#2b2b2b", "#6b6b6b"
CODES = [0, 1, 2, 3, L.EDGE, L.FIBRE]
CMAP, NORM = ListedColormap([V.COLOURS[c] for c in CODES]), BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5, 8.5, 9.5], 6)
CMAP.set_bad("white")
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False, "savefig.facecolor": "white"})


def labels_on(ax, lab, size, rows=None, title="", network=True, edges=False):
    """Label map. `rows` draws the part that is still to be scanned in white. Edges are drawn as matrix unless asked for."""
    v = lab.astype(float)
    if not edges:
        v[v == L.EDGE] = 0
    if not network:
        v[v == L.FIBRE] = 0                                                           # specks below the limit for a network
    if rows and rows > len(v):
        v = np.vstack([v, np.full((rows - len(v), v.shape[1]), np.nan)])
    ax.imshow(np.ma.masked_invalid(v), origin="lower", extent=[0, size[0], 0, size[1]], cmap=CMAP, norm=NORM, interpolation="nearest")
    ax.set_title(title, loc="left", color=INK)
    for s in ax.spines.values():
        s.set_visible(True)


def map_on(ax, v, size, title, cmap="viridis", bar=None):
    lo, hi = np.nanpercentile(v, [1, 99])
    im = ax.imshow(v, origin="lower", extent=[0, size[0], 0, size[1]], cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_title(title, loc="left", color=INK)
    if bar is not None:
        ax.figure.colorbar(im, ax=ax, shrink=.8, label=bar)


def legend(fig, codes, **kw):
    fig.legend(handles=[Patch(fc=V.COLOURS[c], label=V.NAMES[c]) for c in codes], ncol=len(codes), **kw)


def dashboard(live, u, names=None):
    """What you would look at during the scan: two property maps, the pipelines' answers and how they change with time."""
    names = names or live.use[:2]
    s, m, size = live.scan, live.maps["Forward"], (live.scan.width, live.scan.height)
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.6), layout="constrained")
    map_on(ax[0, 0], m["adhesion"], size, "Adhesion, as measured", bar="nN")
    map_on(ax[1, 0], m["load_slope_early"], size, "Stiffness (loading slope), as measured", bar="slope / k")
    for a, n in zip(ax[:, 1], names):
        labels_on(a, live.results[n, "Forward"]["labels"], size, s.ny, f"{n}: {u['materials'].get(n, '–')} materials, domains {u['domain_area'].get(n, 0):.1f}%\nfibres: {live.verdict(u, n)}",
                  live.verdict(u, n).startswith("network"))
    x = [h["lines"] for h in live.history]
    for n, c, style in zip(names, ("#1f5fa8", "#7a1f5c"), ("-", "--")):
        ax[0, 2].plot(x, [h["domain_area"].get(n, np.nan) for h in live.history], style, lw=2, color=c, label=n)
        ax[1, 2].plot(x, [h["repeat"].get(n, np.nan) for h in live.history], style, lw=2, color=c, label=n)
    ax[0, 2].set_title("Domain area so far (%)", loc="left")
    ax[1, 2].set_title("Agreement of forward and backward scan (ARI)", loc="left")
    ax[1, 2].set_ylim(0, 1)
    top = max([h["domain_area"].get(names[0], 0) for h in live.history] + [1])
    ax[0, 2].set_ylim(0, 1.3 * top)
    done = next((h["lines"] for h in live.history if h["settled"]), None)
    for a in ax[:, 2]:
        a.set(xlabel="scan lines measured", xlim=(0, s.ny))
        a.grid(alpha=.25)
        if done:
            a.axvline(done, color=MUTED, lw=1, ls=":")
            a.text(done, a.get_ylim()[1] * .04, " settled", color=MUTED)
        a.legend(loc="upper right", ncol=2)
    for a in ax[:, :2].ravel():
        a.set(xlabel="x (µm)", ylabel="y (µm)", ylim=(0, size[1]))
    seen = sorted({int(c) for n in names for c in np.unique(live.results[n, "Forward"]["labels"])} - {L.EDGE} - (set() if any(live.verdict(u, n).startswith("network") for n in names) else {L.FIBRE}))
    legend(fig, seen, loc="outside lower center")
    fig.suptitle(f"{s.path.name}   line {u['lines']} of {s.ny}, {u['minutes']:.1f} min", fontsize=13)
    return fig


def all_methods(live, u, codes=(0, 1, 9)):
    """The latest answer of every method side by side."""
    names, size = live.use, (live.scan.width, live.scan.height)
    cols = 6
    fig, ax = plt.subplots(int(np.ceil(len(names) / cols)), cols, figsize=(17, 3.35 * np.ceil(len(names) / cols)), layout="constrained")
    for a in ax.ravel()[len(names):]:
        a.axis("off")
    for a, n in zip(ax.ravel(), names):
        t = []
        if n in u["domain_area"]:
            t.append(f"{u['materials'][n]} mat., {u['domain_area'][n]:.0f}%, ARI {u['repeat'].get(n, np.nan):.2f}")
        if n in u["fibre_area"]:
            t.append(f"fibres {u['fibre_area'][n]:.1f}%, repeat {u['repeat'].get(n + ' fibres', np.nan):.2f}")
        labels_on(a, live.results[n, "Forward"]["labels"], size, live.scan.ny, n + "\n" + "\n".join(t[:2]))
        a.title.set_fontsize(8.5)
        a.set(xticks=[], yticks=[], ylim=(0, size[1]))
    legend(fig, codes, loc="outside lower center")
    return fig


def class_table(live, name):
    """Median properties of every material found by one method."""
    import pandas as pd
    from wavemode import UNITS, part
    r = live.results[name, "Forward"]
    lab, m, rows = r["labels"], part(live.maps["Forward"], len(r["labels"])), {}
    for c in np.unique(lab):
        if c == L.EDGE or (c == L.FIBRE and not live.verdict(live.history[-1], name).startswith("network")):
            continue
        rows[V.NAMES[int(c)]] = {"area (%)": 100 * np.mean(V.phase_only(lab) == c) if c != L.FIBRE else 100 * np.mean(lab == c),
                                 **{f"{q.replace('_', ' ')} ({UNITS[q]})": np.nanmedian(m[q][lab == c]) for q in ("adhesion", "load_slope_early", "dissipation", "release_time", "peak", "unload_slope")}}
    return pd.DataFrame(rows).round(3)
