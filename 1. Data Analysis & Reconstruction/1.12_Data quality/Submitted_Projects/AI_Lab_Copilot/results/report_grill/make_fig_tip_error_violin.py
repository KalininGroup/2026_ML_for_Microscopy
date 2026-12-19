"""Guide figure: tip-shape error per kind of tip on the HELD-OUT set of t13 (copilot/learned/models/t13_free_shape.pt), the network
beside the best round tip, one pair of violins per row of the held-out table.

    conda run -n microhack python results/report_grill/make_fig_tip_error_violin.py [--cache D:/MicroHack_3_ext/report_grill/violin.npz]

Step 1 writes results/track_t/t13_free_shape_heldout_per_window.json: the SAME evaluation as t13_free_shape_heldout.json (same
windows, rebuilt with the same streams and seeds by the code of scratches/t13_free_shape.py; same error functions), with the
per-window values written out instead of only their means. The means are asserted against the stored ones.
Step 2 draws results/report_grill/fig_tip_error_violin.png (log y axis: the errors span 0.01 to about 10 nm).
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import make_fig_tip_gallery as G  # noqa: E402  (also puts scratches/ on the path)

T = G.T
OUT = HERE / "fig_tip_error_violin.png"
PER_WINDOW = G.ROOT / "results/track_t/t13_free_shape_heldout_per_window.json"
DEMO = G.DEMO
ROWS = {                                                   # held-out row: (stream, jobs, family, scene), as T.make_eval with heldout=True
    "lopsided tips, spikes and pillars": (201, 20, "free", "spikes"),
    "pyramid tips (kind never trained), spikes and pillars": (204, 20, "pyramid", "spikes"),
    "round tips, spikes and pillars": (205, 10, "round", "spikes"),
    "lopsided tips, organisers' surfaces": (202, 20, "free", "organisers"),
    "lopsided tips, sparse surfaces": (203, 10, "free", "sparse"),
    "organisers' damaged tips, their surfaces": (207, 10, "organisers", "organisers"),
}
SHORT = {DEMO: "demonstration scene\nnew tips, 128 lines\nafter the alarm",         # order of the guide's held-out table
         "lopsided tips, spikes and pillars": "asymmetric tips\nspikes and pillars",
         "pyramid tips (kind never trained), spikes and pillars": "pyramid tips\n(never trained)",
         "round tips, spikes and pillars": "round tips\nspikes and pillars",
         "lopsided tips, organisers' surfaces": "asymmetric tips\norganisers' surfaces",
         "lopsided tips, sparse surfaces": "asymmetric tips\nsparse surfaces",
         "organisers' damaged tips, their surfaces": "organisers'\ndamaged tips"}


def build(workers):
    sets = {}
    with ProcessPoolExecutor(workers) as ex:
        for name, (stream, n, fam, sc) in ROWS.items():
            res = list(ex.map(G.window_job, [(stream, i, 12, fam, sc) for i in range(n)]))
            sets[name] = {q: np.concatenate([r[0][q] for r in res if len(r[0]["x"])]) for q in ("x", "map", "relief", "px")}
        rows = list(ex.map(G.demo_job, range(800, 830)))
    sets[DEMO] = dict(x=np.stack([r["x"] for r in rows]), map=np.stack([r["map"] for r in rows]).astype(np.float16),
                      relief=np.array([min(r["relief"], 14.0) for r in rows]), px=np.ones(len(rows)))
    G.score(sets)                                          # network: d["err"]
    import torch
    with torch.no_grad():
        for d in sets.values():
            d["round"] = T.best_round(d["T"], d["R"], d["P"]).cpu().numpy()
    return sets


def main():
    cache = Path(sys.argv[sys.argv.index("--cache") + 1]) if "--cache" in sys.argv else None
    if cache and cache.exists():
        z = np.load(cache)
        sets = {name: {"err": z[f"{name}|err"], "round": z[f"{name}|round"]} for name in SHORT}
    else:
        sets = build(max(2, (os.cpu_count() or 4) - 4))
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, **{f"{name}|{q}": d[q] for name, d in sets.items() for q in ("err", "round")})

    held = json.loads(G.HELDOUT.read_text())
    out = {"note": "Same evaluation as t13_free_shape_heldout.json (same windows, rebuilt with the same streams and seeds; same error "
                   "functions of scratches/t13_free_shape.py), with the per-window values written out instead of only their means; not a "
                   "second scoring. Error in nm: mean |drawn - true| after the best sideways shift, both maps cut at the scene's height range. "
                   "network: t13 (copilot/learned/models/t13_free_shape.pt); best_round: lowest error any round tip of the grid reaches "
                   "(fitted to the true tip). Made by results/report_grill/make_fig_tip_error_violin.py.",
           "checkpoint": "copilot/learned/models/t13_free_shape.pt", "digest": held["digest"], "rows": {}}
    for name in SHORT:
        d, ref = sets[name], held[name]
        mine = {"network": float(np.mean(d["err"])), "best_round": float(np.mean(d["round"]))}
        print(f"{name}: n {len(d['err'])}, network {mine['network']:.6f} ({ref['error_nm']['network']:.6f}), "
              f"best round {mine['best_round']:.6f} ({ref['error_nm']['best_round']:.6f})")
        assert len(d["err"]) == ref["n"], name
        for k in mine:
            assert abs(mine[k] - ref["error_nm"][k]) < 1e-4, (name, k, mine[k], ref["error_nm"][k])
        out["rows"][name] = {"n": len(d["err"]), "mean_nm": mine, "network_nm": [round(float(v), 5) for v in d["err"]],
                             "best_round_nm": [round(float(v), 5) for v in d["round"]]}
    PER_WINDOW.write_text(json.dumps(out, indent=1), "utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from copilot.viewer.replay import _font
    from copilot.viewer.session_figure import _BLUE, _INK, _INK2, _LINE
    grey = "#9a9a9a"
    names = list(SHORT)
    lines = ["per row: network median / best round median (nm), share of windows where the network is closer"]
    with matplotlib.rc_context({"font.family": [_font()], "font.size": 12, "text.color": _INK, "text.parse_math": False}):
        fig, ax = plt.subplots(figsize=(10, 4.6), dpi=160)
        fig.set_facecolor("white")
        for k, name in enumerate(names):
            for j, (vals, colour) in enumerate(((sets[name]["err"], _BLUE), (sets[name]["round"], grey))):
                v = np.log10(np.clip(vals, 0.01, None))     # violins in log space: the axis is log
                x = k + (-0.19 if j == 0 else 0.19)
                part = ax.violinplot(v, [x], widths=0.36, showextrema=False, bw_method=0.3)
                for b in part["bodies"]:
                    b.set_facecolor(colour)
                    b.set_edgecolor(colour)
                    b.set_alpha(0.55 if j == 0 else 0.45)
                med = np.median(vals)
                ax.plot([x - 0.11, x + 0.11], [np.log10(med)] * 2, color=_INK, lw=2.0, solid_capstyle="butt")
            a, b = sets[name]["err"], sets[name]["round"]
            lines.append(f"{name}: {np.median(a):.2f} / {np.median(b):.2f}, network closer in {np.mean(a < b):.0%} (n {len(a)})")
        ticks = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
        ax.set_yticks(np.log10(ticks), [f"{t:g}" for t in ticks])
        ax.set_ylim(np.log10(0.008), np.log10(20))
        ax.set_xticks(range(len(names)), [f"{SHORT[n]}\nn = {len(sets[n]['err'])}" for n in names], fontsize=10.5, color=_INK2)
        ax.set_xlim(-0.6, len(names) - 0.4)
        ax.set_ylabel("tip-shape error (nm, log scale)", fontsize=11.5, color=_INK2)
        ax.tick_params(length=0, labelsize=10.5, colors=_INK2)
        ax.grid(True, axis="y", color=_LINE, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        ax.legend(handles=[Patch(color=_BLUE, alpha=0.55, label="network (t13)"), Patch(color=grey, alpha=0.45, label="best round tip"),
                           Line2D([], [], color=_INK, lw=2, label="median")], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=10.5)
        fig.text(0.995, 0.01, "simulated; held-out tips and scenes; errors below 0.01 nm drawn at 0.01", ha="right", va="bottom", fontsize=9, color=_INK2)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(OUT, dpi=160, facecolor="white")
        plt.close(fig)
    print("\n".join(lines))
    print(f"wrote {PER_WINDOW}\nwrote {OUT}")
    from PIL import Image
    with Image.open(OUT) as im:
        assert 1500 <= im.size[0] <= 1700, im.size
    print("all checks passed")


if __name__ == "__main__":
    main()
