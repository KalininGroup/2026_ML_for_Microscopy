"""The video deck: 8 slides (1920x1080), and optionally the final video.

    python scripts/make_deck.py
      -> docs/slides.pdf, docs/slides/slide_NN.png, figures/deck/*.png
    python scripts/make_deck.py --video audio/full.mp3 --out video/mic110.mp4
      -> also the video: audio cut per slide and joined by the team's video kit (--kit, outside this repository),
         with the title slide animated

Numbers are read from results/; the narration is docs/narration.md. Image panels are our own TEM-view simulations
(sim_data/v2, see sim/generate.py). Charts of labelled cases use the public challenge data.
"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from make_slides import print_pdf  # noqa: E402

FIG = ROOT / "figures" / "deck"
OUT = ROOT / "docs" / "slides"
REPO = "github.com/Jesus-OP/tem-sample-instrument-beam"
NAMES = ("Jesús Ortiz Perona · Jorge Reig Calatayud · Carmen Vidal Amorós · Luis Álvarez Mira · Miguel Baeza Sánchez · "
         "José Francisco Cánovas Cerezo")
DARK, INK2, MUTED, CARD, LINE = "#1c2024", "#3a434b", "#6b757d", "#eef1f3", "#dde2e6"
OURS, CLAUDE = "#1f7a5c", "#d9480f"
CLS = {"sample": "#257de0", "instrument": "#f47230", "beam": "#00b894"}
plt.rcParams.update({"font.family": "Calibri", "font.size": 17, "text.color": DARK, "axes.labelcolor": INK2,
                     "axes.edgecolor": MUTED, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True, "savefig.dpi": 200})


# ------------------------------------------------------------------ figures
def panels() -> int:
    """Frames and difference maps of three simulated apoferritin series, without any text."""
    import make_video_assets as va
    from sib.registration import fshift  # noqa: F401  (same registration as the features)

    def save(name, a, cmap, lo, hi):
        rgb = (plt.get_cmap(cmap)(np.clip((a - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
        Image.fromarray(rgb).resize((448, 448), Image.BICUBIC).save(FIG / f"{name}.png")

    for lab, series in (("sample", "s-01341"), ("instrument", "s-00807"), ("beam", va.pick_beam_bio())):
        f, z, _ = va.load(series)
        lo, hi = np.percentile(f, [1, 99])
        for k in range(5):
            save(f"{lab}_f{k}", f[k], "gray", lo, hi)
            save(f"{lab}_z{k}", z[k], "RdBu_r", -4, 4)
    d = np.load(va.SET / "series" / "s-01341.npz")["frames"].astype(float)
    raw = gaussian_filter((d[4] - d[0]) / np.sqrt(d[4] + d[0] + 1), 2) * 4 * np.sqrt(np.pi) / 2
    save("undo_before", raw, "RdBu_r", -4, 4)


def fig_metadata():
    from sib.io import load_cases
    from sib.physics_priors import critical_dose, total_dose
    cases = load_cases()
    rows = [("not labelled", None, MUTED, "o"), ("sample", "sample", CLS["sample"], "o"),
            ("instrument", "instrument", CLS["instrument"], "s"), ("beam", "beam", CLS["beam"], "^")]
    fig, ax = plt.subplots(1, 2, figsize=(8.3, 5.0), sharey=True)
    for a, sp in zip(ax, ("gr", "bio")):
        for y, (_, lab, col, mk) in enumerate(rows):
            g = [c for c in cases if c.specimen == sp and (c.label == lab if lab else c.split == "test")]
            x = [c.kV if sp == "gr" else c.dose_rate for c in g]
            dy = np.linspace(-0.27, 0.27, len(g)) if sp == "gr" and len(g) > 1 else np.zeros(len(g))
            a.plot(x, y + dy, mk, ls="none", ms=11, color=col if lab else "white", mec="white" if lab else col, mew=1.4)
            a.axhline(y, color=LINE, lw=1, zorder=0)
        a.set_ylim(-0.6, 3.75)
        a.tick_params(length=0)
        a.spines["left"].set_visible(False)
    ax[0].set_yticks(range(4))
    ax[0].set_yticklabels([r[0] for r in rows], fontsize=18)
    ax[0].set_xlim(55, 225)
    ax[0].set_xticks([80, 200])
    ax[0].axvline(86, color=INK2, lw=1.4, ls="--")
    ax[0].text(91, 3.48, "knock-on, ~86 kV", fontsize=14, color=INK2)
    ax[0].set_xlabel("voltage (kV)")
    ax[0].set_title("Graphene", loc="left", fontsize=19, weight="bold")
    d = sorted(c.dose_rate for c in cases if c.specimen == "bio")
    lo, hi = max((b - a_, (a_, b)) for a_, b in zip(d, d[1:]) if 0.8 < a_ < 1.5)[1]
    ax[1].axvspan(lo, hi, color="#d5dbdf", zorder=0, lw=0)
    ax[1].axvline(0.5 * critical_dose("bio", 300) / total_dose(1.0), color=INK2, lw=1.4, ls="--")
    ax[1].text(lo * 0.94, 3.48, "no case here", fontsize=14, color=INK2, ha="right")
    ax[1].set_xscale("log")
    ax[1].set_xlim(0.2, 8)
    ax[1].set_xticks([0.3, 1, 3])
    ax[1].set_xticklabels(["0.3", "1", "3"])
    ax[1].minorticks_off()
    ax[1].set_xlabel("dose rate (e⁻/Å²/s)")
    ax[1].set_title("Protein (apoferritin)", loc="left", fontsize=19, weight="bold")
    fig.tight_layout(w_pad=2)
    fig.savefig(FIG / "metadata.png")
    plt.close(fig)


def fig_scores(rows):
    pick = [("Rules, physics first *", "Our rules *", OURS), ("Claude agent v1 prompt * (Sonnet 5.5, 3 runs identical)", "Claude agent *", CLAUDE),
            ("Student CNN, teacher soft labels (P3b, 3 seeds)", "Small neural network", MUTED),
            ("Logistic, synthetic-trained", "Logistic regression", MUTED),
            ("Rules, null test first (before dose principle)", "Our rules, no dose rule", OURS),
            ("Metadata only, no image *", "Metadata only *", MUTED), ("Public baseline (kit)", "Public baseline", MUTED)]
    fig, ax = plt.subplots(figsize=(8.3, 5.0))
    for i, (k, name, col) in enumerate(pick[::-1]):
        r = rows[k]
        ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=5, alpha=0.28, solid_capstyle="round")
        ax.plot(r["final"], i, "o", color=col, ms=14, mec="white", mew=2)
        ax.text(r["final"], i + 0.27, f"{r['final']:.0f}", ha="center", fontsize=18, weight="bold")
    ax.set_yticks(range(len(pick)))
    ax.set_yticklabels([n for _, n, _ in pick[::-1]], fontsize=18, color=DARK)
    ax.set_xlim(25, 101)
    ax.set_ylim(-0.5, len(pick) - 0.2)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=LINE)
    ax.set_xlabel("official score, with 95% bootstrap interval")
    fig.tight_layout()
    fig.savefig(FIG / "scores.png")
    plt.close(fig)


def fig_fails():
    from sib.io import dev_cases
    ch = pd.read_csv(ROOT / "results/raw/feat_challenge.csv").set_index("case")
    fig, ax = plt.subplots(1, 2, figsize=(8.3, 5.0))
    for a, (sp, title) in zip(ax, (("gr", "Graphene: the change stands out"), ("sto", "SrTiO₃ crystal: they overlap"))):
        for c in dev_cases():
            if c.specimen == sp:
                a.plot(range(1, 5), json.loads(ch.loc[c.case, "aux"])["chi_trim"], color=CLS[c.label], lw=2.5, marker="o", ms=9,
                       mec="white", mew=1.5)
        a.set_yscale("log")
        a.set_xticks([1, 2, 3, 4])
        a.grid(axis="y", color=LINE)
        a.set_xlabel("step between frames")
        a.set_title(title, loc="left", fontsize=17, weight="bold")
        a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_ylim(0.7, 70)
    ax[0].set_yticks([1, 10])
    ax[1].set_ylim(20, 200)
    ax[1].set_yticks([20, 50, 100, 200])
    ax[0].set_ylabel("difference left (1 = only noise)")
    ax[0].text(2.75, 37, "detector\ndefect", fontsize=15, color=INK2, ha="right", va="center")
    for lab, col in CLS.items():
        ax[0].plot([], [], color=col, lw=2.5, marker="o", ms=9, label=lab)
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center", fontsize=16)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2)
    fig.savefig(FIG / "fails.png")
    plt.close(fig)


# ------------------------------------------------------------------- slides
CSS = f"""
@page {{ size: 13.3333in 7.5in; margin: 0; }}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
body {{ margin: 0; font-family: Calibri, 'Segoe UI', sans-serif; color: {DARK}; }}
.s {{ position: relative; width: 1280px; height: 720px; overflow: hidden; page-break-after: always; background: #fff; }}
.s.dark {{ background: {DARK}; color: #fff; }}
.s > * {{ position: absolute; }}
h1, .big {{ font-family: Cambria, Georgia, serif; font-weight: 700; margin: 0; }}
h1 {{ left: 58px; top: 38px; width: 1170px; font-size: 45px; line-height: 1.1; }}
.foot {{ left: 58px; right: 58px; bottom: 20px; font-size: 14px; color: {MUTED}; display: flex; justify-content: space-between; }}
.card {{ background: {CARD}; border-radius: 10px; padding: 20px 24px; }}
.big {{ font-size: 62px; line-height: 1; }}
.lab {{ font-size: 22px; line-height: 1.25; color: {INK2}; margin-top: 10px; }}
img {{ display: block; }}
.pill {{ display: inline-block; border-radius: 20px; padding: 3px 0; width: 138px; text-align: center; color: #fff; font-weight: 700; font-size: 20px; }}
"""


def foot(n):
    return f'<div class="foot"><span>MicroSapiens · Challenge 1.10 · Sample, instrument or beam?</span><span>{n}</span></div>'


def title_slide(k: int, F: str) -> str:
    cols = ""
    desc = {"sample": "only the stage moved", "instrument": "astigmatism changed", "beam": "the beam does damage"}
    for j, (lab, col) in enumerate(CLS.items()):
        cols += (f'<div style="position:absolute;left:{j * 232}px;top:0;width:218px"><div style="border-top:6px solid {col};padding-top:8px;'
                 f'font-size:26px;font-weight:700">{lab}</div><div style="font-size:18px;color:#c3cad0;margin-bottom:10px">{desc[lab]}</div>'
                 f'<img src="{F}{lab}_f{k}.png" width="218" style="border-radius:6px"><img src="{F}{lab}_z{k}.png" width="218" '
                 f'style="border-radius:6px;margin-top:12px"></div>')
    return (f'<section class="s dark"><h1 style="top:150px;width:450px;font-size:60px">Sample, instrument or beam?</h1>'
            f'<div style="left:58px;top:372px;width:430px;font-size:26px;line-height:1.3;color:{CARD}">Something changed between five '
            f'microscope frames. What was it?</div>'
            f'<div style="left:540px;top:58px;width:690px;height:560px">{cols}</div>'
            f'<div style="left:540px;top:604px;width:690px;font-size:17px;color:#c3cad0"><b style="color:#fff">Frame {k + 1} of 5</b> · '
            f'top: the image · bottom: change since frame 1, stage move undone · simulated with TEM-view</div>'
            f'<div style="left:58px;top:520px;font-size:20px;color:#ff8a57">Microscopy Hackathon 3 · Challenge 1.10</div>'
            f'<div style="left:58px;bottom:30px;font-size:18px;color:#c3cad0"><b style="color:#fff">Team MicroSapiens</b> &nbsp;{NAMES}</div></section>')


def slides(F: str) -> list[str]:
    rows = {r["name"]: r for r in json.loads((ROOT / "results/scoreboard_dev.json").read_text())}
    meta = json.loads((ROOT / "results/metadata_only.json").read_text())
    fin = lambda k: f"{rows[k]['final']:.1f}"  # noqa: E731
    ours, base = fin("Rules, physics first *"), fin("Public baseline (kit)")
    nodose, agent = fin("Rules, null test first (before dose principle)"), fin("Claude agent v1 prompt * (Sonnet 5.5, 3 runs identical)")
    si = meta["rules, physics first (submitted)"]["sample_vs_instrument_correct_of_20"]
    fig_scores(rows)

    frames = "".join(f'<div style="text-align:center;font-size:19px;color:{INK2}"><img src="{F}instrument_f{k}.png" width="148" '
                     f'style="border-radius:6px;margin-bottom:5px">{2 * k} s</div>' for k in range(5))
    causes = ""
    for j, (lab, d) in enumerate((("sample", "Nothing changed except the stage moves in the log"),
                                  ("instrument", "Focus, astigmatism, drift that is not in the log, or a detector defect"),
                                  ("beam", "The electrons damaged the specimen"))):
        causes += (f'<div class="card" style="position:absolute;left:{j * 396}px;width:372px;height:190px;border-top:8px solid {CLS[lab]}">'
                   f'<div class="big" style="font-size:38px">{lab.capitalize()}</div><div class="lab" style="font-size:23px">{d}</div></div>')
    s2 = (f'<section class="s"><h1>One symptom, three causes</h1>'
          f'<div style="left:58px;top:130px;display:flex;gap:12px">{frames}</div>'
          f'<div class="card" style="left:888px;top:130px;width:334px;height:176px"><div style="font-size:24px;line-height:1.45"><b>Also given</b><br>'
          f'stage log<br>voltage<br>electron dose</div></div>'
          f'<div style="left:58px;top:352px;width:1164px;height:190px">{causes}</div>'
          f'<div style="left:58px;top:580px;font-size:27px"><b>{len(pd.read_csv(ROOT / "results/dev_predictions_rules.csv"))} labelled cases</b> to learn from, '
          f'<b>{len(pd.read_csv(ROOT / "submission/predictions.csv"))} hidden</b> cases to predict</div>{foot(2)}</section>')

    s3 = (f'<section class="s"><h1>Metadata already identify the beam cases</h1>'
          f'<div class="card" style="left:58px;top:140px;width:350px;height:215px"><div class="big" style="color:{OURS};font-size:72px">'
          f'{meta["beam_flagged_and_beam"]} of {meta["beam_total"]}</div><div class="lab">labelled beam cases found from specimen, voltage and dose</div></div>'
          f'<div class="card" style="left:58px;top:375px;width:350px;height:130px"><div class="big" style="font-size:48px">{meta["false_beam"]} pixels</div>'
          f'<div class="lab">read, and {meta["false_beam"]} false alarms</div></div>'
          f'<div style="left:58px;top:535px;width:350px;font-size:24px;line-height:1.3">The images matter for the harder question: <b>sample or instrument?</b></div>'
          f'<img src="{F}metadata.png" style="left:440px;top:130px;width:790px">{foot(3)}</section>')

    steps = [("Known material fact?", "UiO-66 always, gold never", "beam"), ("Defect fixed on the detector?", "while the specimen moves", "instrument"),
             ("Motion missing from the stage log?", "another shift fits much better", "instrument"),
             ("Damaging dose or voltage?", "limits from the literature", "beam"),
             ("Aligned frames equal, up to noise?", "Poisson null test", "sample"), ("None of these?", "something else changed", "instrument")]
    st = "".join(f'<div style="display:flex;align-items:center;background:{CARD};border-radius:10px;height:76px;margin-bottom:10px;padding:0 18px">'
                 f'<span class="big" style="font-size:32px;width:42px;color:{MUTED}">{i}</span><span style="flex:1"><b style="font-size:24px">{q}</b><br>'
                 f'<span style="font-size:18px;color:{INK2}">{d}</span></span><span class="pill" style="background:{PILL[l]}">{l}</span></div>'
                 for i, (q, d, l) in enumerate(steps, 1))
    s4 = (f'<section class="s"><h1>Decide like a microscopist</h1><div style="left:58px;top:126px;width:690px">{st}</div>'
          f'<div style="left:790px;top:126px;width:440px;font-size:24px"><b>Undo the stage move, then compare</b></div>'
          f'<div style="left:790px;top:172px;width:210px;font-size:20px;color:{INK2}"><img src="{F}undo_before.png" width="210" style="border-radius:6px;margin-bottom:8px">before: everything seems to change</div>'
          f'<div style="left:1020px;top:172px;width:210px;font-size:20px;color:{INK2}"><img src="{F}sample_z4.png" width="210" style="border-radius:6px;margin-bottom:8px">after: almost only noise is left</div>'
          f'<div class="card" style="left:790px;top:470px;width:440px;height:160px"><div class="big" style="font-size:50px;color:{OURS}">7,000</div>'
          f'<div class="lab">simulated series set the limits; every answer carries its reason</div></div>{foot(4)}</section>')

    s5 = (f'<section class="s"><h1>Our rules: {ours}, public baseline: {base}</h1>'
          f'<div class="card" style="left:58px;top:140px;width:350px;height:165px"><div class="big" style="color:{OURS}">{ours}</div><div class="lab">score on the 30 labelled cases</div></div>'
          f'<div class="card" style="left:58px;top:322px;width:350px;height:165px"><div class="big" style="color:{OURS}">{si} of 20</div><div class="lab">right on sample vs instrument, where the images decide</div></div>'
          f'<div class="card" style="left:58px;top:504px;width:350px;height:140px"><div class="big" style="font-size:48px">{nodose}</div><div class="lab">without the dose rule*</div></div>'
          f'<img src="{F}scores.png" style="left:440px;top:120px;width:790px">'
          f'<div style="left:470px;top:612px;width:760px;font-size:20px;color:{INK2}">* uses the dose rule, which we added after seeing errors on these same cases</div>{foot(5)}</section>')

    tr = json.loads((ROOT / "results/agent_traces/claude-sonnet-5-5_medium_v2sim_r2_sim/case-011.json").read_text(encoding="utf8"))
    sims, v = [t for t in tr["trace"] if t.get("tool") == "simulate_hypothesis"], tr["verdict"]
    quote = "I simulated an unlogged 3 px drift at frame 3. It gave a better match"
    tail = "so the diagnosis is not certain."
    assert quote in v["rationale"] and tail in v["rationale"]
    bars = ""
    for t in sims:
        mm = next(x for k, x in t["output"].items() if k.startswith("mismatch"))
        best = t is sims[0]
        bars += f'<div style="font-size:22px;margin:12px 0 6px"><b>{html.escape(t["input"]["hypothesis"].replace("_", " "))}</b></div>'
        bars += "".join(f'<div style="display:flex;align-items:center;margin-bottom:6px"><div style="height:26px;width:{m * 560:.0f}px;border-radius:0 5px 5px 0;'
                        f'background:{CLAUDE if best else "#aab3ba"}"></div><span style="font-size:20px;margin-left:10px">{m:.2f}</span></div>' for m in mm)
    code = "".join(f'<div style="margin-bottom:7px">{c}</div>' for c in
                   ("register_to_stage()  null_test()", "frame_of_reference_test()", "spectral_summary()  physics_prior()",
                    f'<span style="color:{CLAUDE};font-weight:700">simulate_hypothesis() × {len(sims)}</span>'))
    s6 = (f'<section class="s"><h1>Claude as the microscopist</h1>'
          f'<div class="card" style="left:58px;top:130px;width:640px;height:512px"><div style="font-size:21px;font-weight:700;color:{INK2};margin-bottom:14px">One real case that our rules got wrong</div>'
          f'<div style="font-family:Consolas,monospace;font-size:20px;white-space:pre">{code}</div>'
          f'<div style="font-size:23px;margin:20px 0;background:#fff;border-radius:8px;padding:12px 16px;border-left:7px solid {CLAUDE}"><b>Verdict: {v["label"]}</b> (correct), {v["artifact_kind"]}, '
          f'from frame {v["onset_frame"]}, confidence {v["confidence"]}</div>'
          f'<div style="font-size:21px;line-height:1.35;font-style:italic;color:{INK2}">“{quote} […] than a 20 nm focus step […] The drift simulation did not reproduce the chi2 spike, {tail}”</div></div>'
          f'<div style="left:740px;top:130px;width:490px"><div style="font-size:23px;font-weight:700">Mismatch with the real series</div>'
          f'<div style="font-size:18px;color:{INK2}">two simulations per hypothesis, lower is better</div>{bars}</div>'
          f'<div class="card" style="left:740px;top:450px;width:235px;height:125px"><div class="big" style="color:{CLAUDE};font-size:54px">{agent}</div><div class="lab">Claude agent</div></div>'
          f'<div class="card" style="left:995px;top:450px;width:235px;height:125px"><div class="big" style="color:{OURS};font-size:54px">{ours}</div><div class="lab">our rules</div></div>'
          f'<div style="left:740px;top:592px;width:490px;font-size:21px">With 30 cases we cannot tell them apart, but Claude explains every case.</div>{foot(6)}</section>')

    pr = pd.read_csv(ROOT / "results/dev_predictions_rules.csv").set_index("case")
    from sib.io import dev_cases
    cr = [c for c in dev_cases() if c.specimen in ("au", "si", "sto") and c.label == "sample"]
    bad = sum(pr.loc[c.case, "origin"] != "sample" for c in cr)
    s7 = (f'<section class="s"><h1>Where it fails: crystals</h1>'
          f'<div class="card" style="left:58px;top:140px;width:350px;height:190px"><div class="big" style="color:{CLAUDE}">{bad} of {len(cr)}</div><div class="lab">unchanged crystals are called “instrument”</div></div>'
          f'<div class="card" style="left:58px;top:348px;width:350px;height:165px"><div class="big">±15</div><div class="lab">points of uncertainty with only 30 cases</div></div>'
          f'<div style="left:58px;top:540px;width:350px;font-size:24px;line-height:1.3">We expect <b>less than 89</b> on the hidden test.</div>'
          f'<img src="{F}fails.png" style="left:440px;top:130px;width:790px">{foot(7)}</section>')

    s8 = (f'<section class="s dark"><h1 style="top:120px;width:740px;font-size:54px">Metadata find the beam. Images decide the rest.</h1>'
          f'<div style="left:58px;top:290px;width:700px;font-size:27px;line-height:1.4;color:{CARD}">Public: code, agent traces, pre-registration and negative results.<br>'
          f'Built with Claude Code, directed by the team.</div>'
          f'<div style="left:58px;top:450px;font-size:30px;font-weight:700;color:#ff8a57">{REPO}</div>'
          f'<div style="left:840px;top:150px;background:#fff;border-radius:14px;padding:18px"><img src="{F}../qr_repo.png" width="330" style="image-rendering:pixelated"></div>'
          f'<div style="left:58px;bottom:30px;font-size:18px;color:#c3cad0"><b style="color:#fff">Team MicroSapiens</b> &nbsp;{NAMES}</div></section>')
    return [title_slide(4, F), s2, s3, s4, s5, s6, s7, s8]


PILL = {"sample": "#1d66b8", "instrument": "#b84a12", "beam": "#007a62"}  # darker class hues: white text needs contrast


def to_png(sl: list[str], tmp: Path, stem: str) -> tuple[Path, list[Path]]:
    h, pdf = tmp / f"{stem}.html", tmp / f"{stem}.pdf"
    h.write_text(f'<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{"".join(sl)}</body></html>', encoding="utf8")
    if print_pdf(h, pdf) != len(sl):
        raise SystemExit(f"{stem}: wrong page count")
    subprocess.run(["pdftoppm", "-r", "144", "-png", str(pdf), str(tmp / stem)], check=True)
    return pdf, sorted(tmp.glob(f"{stem}-*.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, help="narration recording")
    ap.add_argument("--out", type=Path, default=ROOT / "video" / "mic110.mp4")
    ap.add_argument("--kit", type=Path, default=ROOT.parent / "video-kit")
    ap.add_argument("--kit-python", default=sys.executable, help="python with faster-whisper")
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    panels()
    fig_metadata()
    fig_fails()
    F = FIG.as_uri() + "/"
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        pdf, png = to_png(slides(F), tmp, "deck")
        (ROOT / "docs" / "slides.pdf").write_bytes(pdf.read_bytes())
        for i, p in enumerate(png, 1):
            (OUT / f"slide_{i:02d}.png").write_bytes(p.read_bytes())
        print("deck:", len(png), "slides")
        if not a.video:
            return
        # the kit does the audio alignment and the assembly; it only gets our rendered slides instead of its own
        code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import kit; "
                "kit.render_pngs = lambda md, out: sorted(Path(sys.argv[2]).glob('slide_*.png')); "
                "_, real = None, kit.assemble\n"
                "def keep(clips, gap):\n    track, sw = real(clips, gap); Path(sys.argv[5]).write_text(str(sw[0])); return track, sw\n"
                "kit.assemble = keep\n"
                "kit.build_video('', 'docs/narration.md', sys.argv[4], audio=sys.argv[3])")
        base, sw = tmp / "base.mp4", tmp / "switch.txt"
        subprocess.run([a.kit_python, "-X", "utf8", "-c", code, str(a.kit), str(OUT), str(a.video), str(base), str(sw)], check=True, cwd=ROOT)
        t1 = float(sw.read_text())
        _, anim = to_png([title_slide(k, F) for k in range(5)], tmp, "title")
        seq, left, k = [], t1, 0
        while left > 1e-3:
            d = min(1.0 if k % 5 < 4 else 2.0, left)
            seq.append(f"file '{anim[k % 5].as_posix()}'\nduration {d:.3f}")
            left, k = left - d, k + 1
        seq.append(f"file '{anim[(k - 1) % 5].as_posix()}'")
        (tmp / "t.txt").write_text("\n".join(seq), encoding="utf8")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(base), "-f", "concat", "-safe", "0", "-i", str(tmp / "t.txt"), "-filter_complex",
                        f"[1:v]fps=30,format=yuv420p[t];[0:v][t]overlay=enable='lt(t,{t1:.3f})':eof_action=pass,format=yuv420p[v]", "-map", "[v]", "-map", "0:a",
                        "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-c:a", "copy", "-movflags", "+faststart", str(a.out)], check=True)
        print("video:", a.out)


if __name__ == "__main__":
    main()
