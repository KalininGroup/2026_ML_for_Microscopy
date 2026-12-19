"""Figures for Challenge 4 (called by c4x_analyze.py; can also run alone).
Measured quantities are drawn as solid lines/markers, model predictions dashed, estimated
boundaries dotted."""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from afmac.c4x import features  # noqa: E402

C4 = ROOT / "results" / "c4x"
FIG = C4 / "figures"
NM, NN = 1e-9, 1e-9
COL = {"default": "#999999", "A": "#e41a1c", "opfix30": "#ff7f00", "fixed": "#4d4d4d", "B": "#377eb8",
       "C": "#4daf4a", "D": "#984ea3"}


def load(p):
    return json.load(open(p, encoding="utf8"))


def _img(res, ch="Height", k="Trace"):
    return np.array([np.asarray(L["data"][ch][k], float) for L in res["lines"]])


def _flat(h):
    return h - np.nanmedian(h, axis=1, keepdims=True)


def per_line(res, inst):
    out = []
    for L in res["lines"]:
        a = L.get("applied") or {}
        f = features.line_features(L, (a.get("drive_amp") or 0) * inst["m_per_drive_volt"],
                                   (a.get("setpoint_ac") or 0) * inst["amp_invols"], a.get("gain"))
        f["gain"] = a.get("gain")
        f["r"] = ((a.get("setpoint_ac") or 0) * inst["amp_invols"]) / max((a.get("drive_amp") or 1e-9) * inst["m_per_drive_volt"], 1e-15)
        out.append(f)
    return out


def timeline(path, variant, out):
    """Combined figure on one scan-line axis: height, amplitude error, gain, peak force, decisions."""
    m = load(path)
    fr = m["finals"][variant]
    inst = m["instrument"]
    pl = per_line(fr, inst)
    n = len(pl)
    x = np.arange(n)
    fig, ax = plt.subplots(5, 1, figsize=(9, 10), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1, 1, 1]})
    h = _flat(_img(fr)) / NM
    ax[0].imshow(h.T, aspect="auto", cmap="afmhot", origin="lower", extent=[-0.5, n - 0.5, 0, h.shape[1]])
    ax[0].set_ylabel("pixel along line")
    ax[0].set_title(f"{path.stem.replace('_M', '')}: {variant}, measured height (trace), nm", fontsize=10)
    ax[1].plot(x, [f["amp_err"] * 1e12 for f in pl], "o-", ms=3)
    ax[1].set_ylabel("amp. error\nRMS (pm)")
    ax[2].step(x, [f["gain"] for f in pl], where="mid", color="k")
    ax[2].axhline(m["choice"]["gain_ok"], ls=":", color="g", label="highest verified gain (tuning)")
    ax[2].axhline(m["choice"]["ceiling_est"], ls=":", color="r", label="estimated ceiling")
    ax[2].set_ylabel("integral\ngain")
    ax[2].legend(fontsize=7, loc="lower right")
    ax[3].semilogy(x, [max(f["fmax"], 1e-12) / NN for f in pl], "o-", ms=3, color="#e41a1c")
    ax[3].axhline(5, ls="--", color="k", lw=0.8)
    ax[3].set_ylabel("peak force\n(nN)")
    ax[4].set_ylim(0, 1)
    ax[4].set_yticks([])
    for e in fr.get("control", []):
        if e["decision"] != "hold":
            i = e["number"]
            ax[4].axvline(i + 0.5, color="#377eb8", lw=0.8)
            ax[4].text(i + 0.6, 0.1, f"{e['decision']}: {e['reason']}", rotation=90, fontsize=6, va="bottom")
            for a in ax[1:4]:
                a.axvline(i + 0.5, color="#377eb8", lw=0.5, alpha=0.5)
    ax[4].set_ylabel("decisions")
    ax[4].set_xlabel("scan line (a decision after line n acts on line n+1)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def gain_vs_line(paths, out):
    ps = [p for p in paths if p.exists()]
    if not ps:
        return
    fig, axs = plt.subplots(1, len(ps), figsize=(3.2 * len(ps), 3), squeeze=False)
    for ax, p in zip(axs[0], ps):
        m = load(p)
        for v, fr in m["finals"].items():
            g = [(L.get("applied") or {}).get("gain") for L in fr["lines"]]
            ax.step(range(len(g)), g, where="mid", label=v, color=COL.get(v.split("_")[0], "k"),
                    ls="--" if "_" in v else "-")
        ax.axhline(m["choice"]["ceiling_est"], ls=":", color="r", lw=0.8)
        ax.set_title(p.stem.replace("_M", "").replace("_r1", ""), fontsize=9)
        ax.set_xlabel("line")
    axs[0][0].set_ylabel("integral gain")
    axs[0][-1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def images(cond_files, out):
    """Rows: conditions; columns: Truth, default, A, fixed, B height; B amplitude error, force, phase."""
    rows = [c for c in cond_files if c["M"] and c["M"].exists()]
    if not rows:
        return
    cols = ["Truth", "default", "A", "fixed", "B", "B amp. error", "B MaxForce", "B phase"]
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(2.0 * len(cols), 2.0 * len(rows)), squeeze=False)
    for i, c in enumerate(rows):
        m = load(c["M"])
        B = m["finals"].get("B")
        inst = m["instrument"]
        ims = {"Truth": _flat(_img(B, "Truth")) / NM, "B": _flat(_img(B)) / NM,
               "fixed": _flat(_img(m["finals"]["fixed"])) / NM if "fixed" in m["finals"] else None}
        for k in ("default", "A"):
            ims[k] = _flat(_img(load(c[k]))) / NM if c.get(k) and c[k].exists() else None
        sp = np.array([(L["applied"]["setpoint_ac"] * inst["amp_invols"]) for L in B["lines"]])[:, None]
        ims["B amp. error"] = (_img(B, "Amplitude") - sp) * 1e12
        ims["B MaxForce"] = _img(B, "MaxForce") / NN
        ims["B phase"] = _img(B, "Phase")
        lo, hi = np.nanpercentile(ims["Truth"], [1, 99])
        for j, k in enumerate(cols):
            a = axs[i][j]
            a.set_xticks([])
            a.set_yticks([])
            if ims.get(k) is None:
                a.text(0.5, 0.5, "n/a", ha="center")
                continue
            if k in ("Truth", "default", "A", "fixed", "B"):
                a.imshow(ims[k], cmap="afmhot", vmin=lo, vmax=hi, aspect="auto")
            elif k == "B amp. error":
                v = np.nanpercentile(np.abs(ims[k]), 99)
                a.imshow(ims[k], cmap="coolwarm", vmin=-v, vmax=v, aspect="auto")
            elif k == "B MaxForce":
                a.imshow(np.clip(ims[k], 0, 5), cmap="viridis", vmin=0, vmax=5, aspect="auto")
            else:
                a.imshow(ims[k], cmap="twilight", aspect="auto")
            if i == 0:
                a.set_title(k + (" (0-5 nN)" if k == "B MaxForce" else ""), fontsize=8)
        axs[i][0].set_ylabel(c["name"], fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def flat_false_alarm(out):
    a = load(ROOT / "results" / "bench" / "c04_flat_c4.json")
    fa = per_line(a, a["instrument"])
    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    ax[0].plot([f["gain"] for f in fa], "o-", color=COL["A"], label="A (lag1 < -0.15 rule)")
    ax[1].plot([f["amp_err"] * 1e12 for f in fa], "o-", color=COL["A"])
    ax[2].plot([f["lag1"] for f in fa], "o-", color=COL["A"])
    for p in (C4 / "smoke").glob("c04_flat_M*.json"):
        m = load(p)
        for v in ("B", "D"):
            if v in m["finals"]:
                fb = per_line(m["finals"][v], m["instrument"])
                ax[0].plot([f["gain"] for f in fb], "s-", ms=3, color=COL[v], label=v)
                ax[1].plot([f["amp_err"] * 1e12 for f in fb], "s-", ms=3, color=COL[v])
                ax[2].plot([f["lag1"] for f in fb], "s-", ms=3, color=COL[v])
    ax[2].axhline(-0.15, ls="--", color="k", lw=0.8)
    ax[0].set_ylabel("gain")
    ax[1].set_ylabel("amplitude error RMS (pm)")
    ax[2].set_ylabel("lag-1 autocorrelation of error")
    for x in ax:
        x.set_xlabel("final-frame line")
    ax[0].legend(fontsize=7)
    fig.suptitle("Flat sample c04: A cuts the gain on negative lag1 (noise-like error); error rises", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def gain_map(out, out_spec):
    rep = load(C4 / "offline" / "replay.json")
    gm = rep["gain_map"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    for A0, mk in ((15, "o"), (40, "s")):
        xs = [x for x in gm if x["A0_nm"] == A0]
        g = [x["gain"] for x in xs]
        ax[0].semilogy(g, [x["growth"] for x in xs], mk, label=f"A0 {A0} nm")
        ax[1].plot(g, [x["hf"] for x in xs], mk)
        ax[2].semilogy(g, [x["fmax_nN"] for x in xs], mk)
    ax[0].axhline(2, ls="--", color="k", lw=0.8)
    ax[0].set_ylabel("err x K / low-gain reference")
    ax[1].set_ylabel("HF fraction of error power")
    ax[2].set_ylabel("peak force (nN)")
    for x in ax:
        x.set_xlabel("integral gain")
    ax[0].legend(fontsize=7)
    fig.suptitle("AC240 gain map (saved): stable region err = a/K; the boundary is a jump", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    d = load(ROOT / "results" / "map_AC240_gain.json")
    inst = d["instrument"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for L in d["lines"]:
        a = L["applied"]
        if L["number"] in (6, 20, 21, 2):
            sp = a["setpoint_ac"] * inst["amp_invols"]
            e = np.asarray(L["data"]["Amplitude"]["Trace"], float) - sp
            e = e - e.mean()
            p = np.abs(np.fft.rfft(e)) ** 2
            A0 = a["drive_amp"] * inst["m_per_drive_volt"] / NM
            ax.semilogy(np.arange(len(p)) / (2 * len(p)), p / p.sum(), label=f"A0 {A0:.0f} nm, K {a['gain']:.0f}")
    ax.set_xlabel("spatial frequency (cycles / pixel)")
    ax.set_ylabel("normalized error power")
    ax.legend(fontsize=7)
    ax.set_title("Error spectra: stable (A0 15, K 10/30; A0 40, K 20) vs unstable (A0 40, K 30)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_spec, dpi=130)
    plt.close(fig)


def rls_figs(paths, out_ramp, out_frame):
    rep = load(C4 / "offline" / "replay.json")
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for k, v in rep["ramp_rls"].items():
        rows = v["rows"]
        ax.plot([r["gain"] for r in rows], [math.exp(r["y"]) * 1e12 for r in rows], "o-", ms=3, label=k)
        ax.plot([r["gain"] for r in rows], [math.exp(r["pred"]) * 1e12 for r in rows], "--", lw=0.8, color="k")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("integral gain")
    ax.set_ylabel("amplitude error RMS (pm)")
    ax.set_title("A's ramps: measured (markers) vs RLS one-step prediction (dashed)", fontsize=8)
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out_ramp, dpi=130)
    plt.close(fig)
    ps = [p for p in paths if p.exists()]
    if not ps:
        return
    fig, ax = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
    for p in ps:
        m = load(p)
        fr = m["finals"].get("D")
        if not fr:
            continue
        lg = [e for e in fr.get("control", []) if e.get("model")]
        n = [e["number"] for e in lg]
        ax[0].plot(n, [math.exp(e["model"]["pred"]) * 1e12 if e["model"]["pred"] is not None else np.nan for e in lg],
                   "--", lw=0.8)
        ax[0].plot(n, [e["obs"]["amp_err"] * 1e12 for e in lg], "o-", ms=3, label=p.stem.replace("_M", ""))
        ax[1].plot(n, [e["model"]["theta"][1] for e in lg], "-")
        ax[2].plot(n, [e["model"]["z"] if e["model"]["z"] is not None else np.nan for e in lg], "o-", ms=3)
    ax[0].set_ylabel("amp. error (pm)\nmeasured / predicted")
    ax[0].legend(fontsize=6)
    ax[1].set_ylabel("theta1 (log-log slope)")
    ax[2].set_ylabel("standardized\nresidual z")
    ax[2].axhline(3, ls="--", color="k", lw=0.8)
    ax[2].set_xlabel("final-frame line (controller D)")
    fig.tight_layout()
    fig.savefig(out_frame, dpi=130)
    plt.close(fig)


def pareto_and_ablation(rows, out_p, out_a):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for v in ("default", "A", "opfix30", "fixed", "B", "C", "D"):
        rr = [r for r in rows if r["variant"] == v and r["set"] in ("smoke", "dev", "val", "blind")]
        if rr:
            ax.scatter([r["fmax_nN"] for r in rr], [r["fb_nm"] for r in rr], s=14, color=COL[v], label=v, alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(5, ls="--", color="k", lw=0.8)
    ax.set_xlabel("final-image peak force (nN)")
    ax.set_ylabel("feedback error vs dilated Truth (nm)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_p, dpi=130)
    plt.close(fig)
    by = {}
    for r in rows:
        if r["set"] in ("smoke", "dev", "val", "blind"):
            by.setdefault((r["set"], r["cond"]), {})[r["variant"]] = r
    steps = [("default", "opfix30", "operating point\n(A0, r; gain 30)"), ("opfix30", "fixed", "gain selection"),
             ("fixed", "B", "adaptation B"), ("fixed", "C", "adaptation C"), ("fixed", "D", "adaptation D"),
             ("default", "A", "A (all)")]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for j, metric in enumerate(("fb_nm", "fmax_nN")):
        for i, (a, b, lab) in enumerate(steps):
            rat = [v[b][metric] / v[a][metric] for v in by.values() if a in v and b in v and v[a][metric] > 0]
            if rat:
                ax[j].scatter(np.full(len(rat), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(rat)), rat, s=10)
                ax[j].plot([i - 0.3, i + 0.3], [np.median(rat)] * 2, color="k")
        ax[j].set_yscale("log")
        ax[j].axhline(1, color="k", lw=0.6)
        ax[j].set_xticks(range(len(steps)))
        ax[j].set_xticklabels([s[2] for s in steps], fontsize=7, rotation=20)
        ax[j].set_ylabel({"fb_nm": "feedback error ratio", "fmax_nN": "peak force ratio"}[metric])
    fig.suptitle("Where the change comes from: paired ratios per condition (bar = median)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_a, dpi=130)
    plt.close(fig)


def tuning_cost(rows, out):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for v, lab in (("A", "A"), ("B", "shared init (B/C/D)")):
        rr = [r for r in rows if r["variant"] == v and r["set"] in ("smoke", "dev", "val", "blind") and r.get("tuning_lines")]
        ax[0].scatter([r["tuning_lines"] for r in rr], [r["fb_nm"] for r in rr], color=COL[v], label=lab, s=14)
        ax[1].scatter([r["tuning_lines"] for r in rr], [max(r.get("tuning_fmax_nN") or 0.01, 0.01) for r in rr],
                      color=COL[v], s=14)
    ax[0].set_xlabel("tuning lines")
    ax[0].set_ylabel("final feedback error (nm)")
    ax[0].set_yscale("log")
    ax[1].set_xlabel("tuning lines")
    ax[1].set_ylabel("largest tuning-line peak force (nN)")
    ax[1].set_yscale("log")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def make_all(rows):
    FIG.mkdir(parents=True, exist_ok=True)
    import benchmark as bm
    import c4x_benchmark as cb

    def mfile(setn, name):
        for suf in ("_M_r1.json", "_M.json"):
            p = C4 / setn / f"{name}{suf}"
            if p.exists():
                return p
        return None

    flat_false_alarm(FIG / "flat_false_alarm.png")
    gain_map(FIG / "gain_map.png", FIG / "error_spectra.png")
    for setn in ("smoke", "dev", "val", "blind", "dynamic", "repeat"):
        ps = [mfile(setn, c["name"]) for c in cb.conditions(setn)]
        ps = [p for p in ps if p]
        if ps:
            gain_vs_line(ps, FIG / f"gain_vs_line_{setn}.png")
        cf = []
        for c in cb.conditions(setn):
            base = ROOT / "results" / "bench" if setn in ("smoke", "dev") else C4 / setn
            suf = {"A": "_c4", "default": "_default"} if setn in ("smoke", "dev") else {"A": "_A", "default": "_default"}
            cf.append(dict(name=c["name"], M=mfile(setn, c["name"]), A=base / f"{c['name']}{suf['A']}.json",
                           default=base / f"{c['name']}{suf['default']}.json"))
        if setn != "dynamic":
            images(cf, FIG / f"images_{setn}.png")
    rls_figs([p for s in ("smoke", "dev", "val") for p in [mfile(s, c["name"]) for c in cb.conditions(s)] if p],
             FIG / "rls_ramps.png", FIG / "rls_frames_D.png")
    pareto_and_ablation(rows, FIG / "pareto.png", FIG / "ablation.png")
    tuning_cost(rows, FIG / "tuning_cost.png")
    for setn, name, v in (("smoke", "c04_flat", "B"), ("dynamic", "c01_lamellar", "B_low"),
                          ("dynamic", "c06_stiffsoft", "D_rate"), ("smoke", "c03_blazed", "B")):
        p = mfile(setn, name)
        if p and v in load(p)["finals"]:
            timeline(p, v, FIG / f"timeline_{name}_{v}.png")
