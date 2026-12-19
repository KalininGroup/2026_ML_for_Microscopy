"""Draws the two figures in docs/ from the logs in evidence/. Plain matplotlib."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DARK, BLUE, GREY = "#222222", "#1f77b4", "#8c8c8c"
NAMES = {
    "heating": "Heating dims diffraction spots", "shot_noise": "Noise follows the electron count", "damage_any_mode": "Damage is the same in every mode",
    "damage_voltage": "Damage from 200 to 300 kV", "probe_blur": "Energy spread blurs the probe", "haadf_thickness": "Thicker is brighter in dark field",
    "composition_zoom": "Composition is the same at any zoom", "thon_rings": "Thon rings give the defocus", "info_limit": "Energy spread limits TEM detail",
    "lattice_spacing": "Lattice spacing from diffraction", "eels_thickness": "Thickness from energy loss", "z_contrast": "Heavier atoms are brighter",
    "damage_threshold": "Graphene survives 80 kV", "radiolysis_voltage": "Slower beam, faster radiolysis"}


def verdicts(size=(6.5, 4.6)):
    """Every standard experiment on both twins, each scaled so that its law's allowed range runs from 0 to 1."""
    rows = {t: [r for r in map(json.loads, open(ROOT / f"evidence/audits/{t}.jsonl"))] for t in ("original", "repaired")}
    band = {r["law"]: r["band"] for r in rows["original"] if r["kind"] == "proposal"}
    fig, ax = plt.subplots(figsize=size)
    ax.axvspan(0, 1, color="0.9", lw=0)
    for i, law in enumerate(NAMES):
        lo, hi = band[law]
        for twin, dy, style in (("original", -0.16, dict(marker="o", color=DARK, mfc=DARK)), ("repaired", 0.16, dict(marker="s", color=BLUE, mfc="white"))):
            v = [r for r in rows[twin] if r["kind"] == "result" and r["law"] == law]
            x, e = [(r["value"] - lo) / (hi - lo) for r in v], [r["err"] / (hi - lo) for r in v]
            ax.errorbar(x, np.full(len(x), i + dy), xerr=e, ls="none", ms=4.5, lw=0.9, mew=1, **style, label={"original": "TEM-view as supplied", "repaired": "with six small fixes"}[twin] if i == 0 else None)
    ax.axhline(6.5, color="0.6", lw=0.6)
    ax.set_yticks(range(len(NAMES)), NAMES.values())
    ax.set_ylim(len(NAMES) - 0.4, -0.6)
    ax.set_xlim(-1.65, 1.9)
    ax.set_xticks([0, 1], ["lower limit", "upper limit"])
    ax.set_xlabel("Result of each experiment, against the allowed range (grey) fixed in advance")
    ax.legend(loc="lower left", fontsize=8, frameon=False, bbox_to_anchor=(0, 0.12))
    return fig


def consequences(size=(7.2, 2.9)):
    """Left: heating against thickness. Right: the organisers' autofocus example against dose."""
    fig, (a, b) = plt.subplots(1, 2, figsize=size)
    ref = np.loadtxt(ROOT / "twin_referee/data/heating_abtem.csv", delimiter=",", skiprows=1)
    h = json.load(open(ROOT / "evidence/heating_vs_thickness.json"))
    a.axvspan(0.35, 3, color="0.9", lw=0)
    a.axhline(1, color="0.6", lw=0.6)
    a.plot(ref[:, 0], ref[:, 1], color=GREY, lw=1.2, label="full calculation (abTEM)")
    a.plot(h["thickness_nm"], h["original"], "o-", color=DARK, ms=4, lw=0.9, label="TEM-view as supplied")
    a.plot(h["thickness_nm"], h["repaired"], "s-", color=BLUE, mfc="white", ms=4, lw=0.9, label="with six small fixes")
    a.set_xscale("log")
    a.set_xlim(0.35, 95)
    a.set_ylim(0.5, 2.35)
    a.set_xticks([1, 3, 10, 80], ["1", "3", "10", "80"])
    a.minorticks_off()
    a.set_xlabel("Crystal thickness (nm)")
    a.set_ylabel("Spot brightness, hot / cold")
    a.text(1.02, 0.55, "law applies", ha="center", fontsize=7, color="0.35")
    a.legend(fontsize=7, frameon=False, loc="upper left")
    t = json.load(open(ROOT / "evidence/m1/dose_tables.json"))["table"]  # organisers' scorer, seeds 1-10, its own success flag
    for key, label, style in (("original", "as supplied (no noise)", dict(marker="o", color=DARK)), ("noise-only", "with its own noise put back", dict(marker="^", color="#d55e00", mfc="white")),
                              ("repaired", "with six small fixes", dict(marker="s", color=BLUE, mfc="white"))):
        d = sorted(t[key], key=float)
        b.plot([float(x) for x in d], [t[key][x]["n_success"] for x in d], ms=4, lw=0.9, label=label, **style)
    b.set_xscale("log")
    b.set_xticks([0.5, 5, 50, 500, 20000], ["0.5", "5", "50", "500", "20k"])
    b.minorticks_off()
    b.set_ylim(-0.5, 10.8)
    b.set_yticks([0, 5, 10])
    b.set_xlabel("Dose (electrons per square angstrom)")
    b.set_ylabel("Autofocus runs that succeed (of 10)")
    b.legend(fontsize=7, frameon=False, loc="lower right", bbox_to_anchor=(1, 0.1))
    for ax, s in ((a, "a"), (b, "b")):
        ax.text(-0.17, 1.02, s, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout(w_pad=2)
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
    for name, draw in (("verdicts", verdicts), ("consequences", consequences)):
        fig = draw()
        fig.savefig(ROOT / f"docs/{name}.png")
        plt.close(fig)
        print(f"docs/{name}.png")
