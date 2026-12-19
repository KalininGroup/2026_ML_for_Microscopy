"""Track T: figures of the tip-removed image and of the network's maps on double tips (simulation).

    conda run -n microhack --no-capture-output python results/track_t/t3_tip_removed_figure.py <checkpoint.pt>

Examples are chosen by rule from t3_tip_removed.json, not by eye: relief 10-80 nm, change visible, and the ratio
error(network) / error(raw) closest to that class's median over such scans, among scans with enough lines after the
onset. The estimate comes from the window ending in the middle of the shown area. Writes t3_tip_removed.png and
t3_double_tip_maps.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from copilot.contracts import TipParams, render_tip   # noqa: E402
from copilot.learned import data                      # noqa: E402
from copilot.learned.infer import TipEstimator        # noqa: E402
from copilot.official import datasets                 # noqa: E402
from copilot.tip.villarrubia import erode             # noqa: E402

HERE, HALF, INK, MUTED = Path(__file__).resolve().parent, data.KERNEL_HALF, "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": MUTED, "font.family": "sans-serif"})


def estimate(est, job, line=None, c0=None, double=False):
    lab = datasets.label(*job)
    scan = datasets.generate(lab)
    _, tips, _ = datasets._sim()
    sched = tips.tip_schedule(tips.CLASSES[lab["degradation_class"]], lab["onset_line"], **lab["tip_params"])
    px = lab["pixel_size_nm"]
    if line is None:
        line = max(lab["onset_line"] + 110, 127)
    k = est.run(data.prepare(scan["height_trace"], scan["height_retrace"], line, c0)[None].repeat(2, 0), px)["kernel"][0]
    tip = TipParams.from_auburn(sched[line])
    return lab, scan, line, px, k.astype(float), tip, render_tip(tip, px, HALF), render_tip(TipParams(), px, HALF)


def gallery(est, rows):
    names = {1: "Blunting", 2: "Fracture", 4: "Debris", 3: "Double tip"}
    fig, ax = plt.subplots(4, 7, figsize=(14, 8.6), layout="constrained")
    for a, (c, label) in zip(ax, names.items()):
        ok = [r for r in rows if r["cls"] == c and r["vis"] > .3 and 10 <= r["relief"] <= 80
              and 50 <= datasets.label(r["list"], r["entry"])["onset_line"] <= datasets.N - 220]
        med = np.median([r["network"] / r["raw"] for r in ok])
        r = min(ok, key=lambda r: abs(r["network"] / r["raw"] - med))
        lab, scan, line, px, net, tip, true, nominal = estimate(est, (r["list"], r["entry"]), c0=256)
        on = lab["onset_line"]
        img, surf = scan["height_trace"][on:].astype(float), scan["true_surface"][on:].astype(float)
        box = (slice(line - on - 64, line - on + 64), slice(384, 640))
        show = {"raw": img, "nominal": erode(img, nominal, .01), "network": erode(img, net, .01), "true": erode(img, true, .01)}
        dif = {k: (v - surf)[box] for k, v in show.items()}
        dif = {k: np.abs(v - np.median(v)) for k, v in dif.items()}
        lo, hi = np.percentile(surf[box], [.5, 99.5])
        top = max(np.percentile(dif["raw"], 99), 1)
        ext = (0, 256 * px, 128 * px, 0)
        for x, (k, t) in zip(a[:3], (("surf", "true surface"), ("raw", "measured image"), ("network", "network's tip removed"))):
            v = surf[box] if k == "surf" else show[k][box]
            h = x.imshow(v - np.median(v) + np.median(surf[box]), cmap="gray", vmin=lo, vmax=hi, extent=ext, aspect="auto")
            x.set_title(t)
        fig.colorbar(h, ax=a[2], label="height (nm)")
        for x, (k, t) in zip(a[3:], (("raw", "measured"), ("nominal", "nominal tip removed"), ("network", "network's tip removed"), ("true", "true tip removed"))):
            e = x.imshow(dif[k], cmap="Blues", vmin=0, vmax=top, extent=ext, aspect="auto")
            x.set_title(f"{t}\nRMS {np.sqrt(np.mean(dif[k] ** 2)):.2f} nm")
        fig.colorbar(e, ax=a[6], label="|error| (nm)")
        for x in a:
            x.set(xticks=[0, 256 * px], yticks=[0, 128 * px]); x.tick_params(labelsize=7, colors=MUTED)
        a[0].set_ylabel(f"{label}\n{lab['sample_category']}, {px:g} nm/px\nnm", color=INK)
        print(label, r["list"], r["entry"], lab["sample_category"], {k: round(float(np.sqrt(np.mean(v ** 2))), 2) for k, v in dif.items()}, f"class median ratio {med:.2f} (n {len(ok)})")
    fig.suptitle("Removing the estimated tip brings the image closer to the true surface, except for double tips  |  simulation\n"
                 "left: heights; right: distance to the true surface. One scan per class, chosen as typical (median improvement), relief 10-80 nm")
    fig.savefig(HERE / "t3_tip_removed.png", dpi=150)


def doubles(est, rows):
    ok = [r for r in rows if r["cls"] == 3 and r["vis"] > 1 and r["relief"] > r["recess"] + 10
          and datasets.label(r["list"], r["entry"])["onset_line"] <= datasets.N - 150]
    pick = [ok[i] for i in np.random.default_rng(0).choice(len(ok), 20, replace=False)]
    got = []
    for r in pick:
        lab, scan, line, px, net, tip, true, nominal = estimate(est, (r["list"], r["entry"]), c0=256)
        lobe = tip.lobes[0]
        dy, dx = round(lobe.dv_nm / px), round(lobe.du_nm / px)
        if abs(dy) > HALF[0] or abs(dx) > HALF[1]:
            continue
        clip = lambda k, s: max(k[HALF[0] + s * dy, HALF[1] + s * dx], -r["relief"])
        span = clip(true, 1) - clip(nominal, 1)
        got.append(dict(share=(clip(net, 1) - clip(nominal, 1)) / span if span > .5 else np.nan,
                        mirror=(clip(net, -1) - clip(nominal, -1)) / span if span > .5 else np.nan,
                        net=net, true=true, px=px, dx=lobe.du_nm, dy=lobe.dv_nm, relief=r["relief"], kind=lab["sample_category"]))
    got = sorted((g for g in got if np.isfinite(g["share"])), key=lambda g: g["mirror"] - g["share"])   # a blunt blob scores at both places
    for g in got:
        print(f"  {g['kind']:16s} {g['px']:g} nm/px  offset ({g['dx']:.0f}, {g['dy']:.0f}) nm: second apex drawn {g['share']:.2f}, at the mirrored place {g['mirror']:.2f}")
    print(f"double tips n {len(got)}: median share {np.median([g['share'] for g in got]):.2f}, mirrored {np.median([g['mirror'] for g in got]):.2f}")
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.6), layout="constrained")
    for a, g, t in zip(ax.T, (got[0], got[len(got) // 2], got[-1]), ("best", "typical", "worst")):
        z = min(g["relief"], 40)
        w = np.ceil(max(abs(g["dx"]), abs(g["dy"]), 15) * 1.6 / g["px"]) * g["px"]
        for x, k, s in zip(a, ("true", "net"), ("true tip", "network")):
            e = (HALF[1] + .5) * g["px"], (HALF[0] + .5) * g["px"]
            h = x.imshow(np.maximum(g[k], -z), cmap="Blues_r", vmin=-z, vmax=0, extent=(-e[0], e[0], e[1], -e[1]))
            x.plot(g["dx"], g["dy"], "o", ms=11, mfc="none", mec="#eb6834", mew=1.5)
            x.set(xlim=(-w, w), ylim=(min(w, e[1]), -min(w, e[1])), title=f"{t}: {s}" + (f"\ndrawn here {g['share']:.0%}, mirrored {g['mirror']:.0%}" if k == "net" else f"\n{g['kind']}"), xlabel="nm", ylabel="nm")
            fig.colorbar(h, ax=x, label="nm below apex")
    fig.suptitle(f"Double tips: the network's map at the place of the second apex (circle)  |  simulation, {len(got)} random visible cases")
    fig.savefig(HERE / "t3_double_tip_maps.png", dpi=150)


if __name__ == "__main__":
    est = TipEstimator(sys.argv[1])
    rows = json.loads((HERE / "t3_tip_removed.json").read_text())["rows"]
    gallery(est, rows)
    doubles(est, rows)
