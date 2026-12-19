"""Where the submitted method goes wrong: list every wrong answer, group them by what happened, draw each case.

    uv run python -m scripts.experiments.error_analysis

Reads only saved results; changes nothing. Writes reports/error_analysis.md and reports/errors_<case>.png.
The answers are those of the submitted ensemble (config/cv): out of fold on the test (30) and the tuning (600), a
majority vote on the validation (120). The groups are mechanical (true cause, answer, specimen, the rule that
decided); the report does not explain why a group fails. The "what if" counts test candidate changes in memory only;
none is adopted.
"""
from collections import Counter

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from origin.decide import frame_count, gradual, similarity  # noqa: E402
from origin.evidence import pairs  # noqa: E402
from origin.frames import load, move  # noqa: E402
from scripts.experiments.common import RESULTS, SINGLE, SUBMITTED, TEST, TUNING, VALIDATION, datasets  # noqa: E402

RULES = SUBMITTED.order
KIND_WORD = dict(focus="optics", astigmatism="optics", defect="defect", drift="drift")
DOSE = SINGLE.params["dose"]          # the same in all 5 models of the ensemble
DEFECT_SIGMAS = sorted({m.get("decision.defect_sigmas") for m in SUBMITTED.models})


def received_dose(case):
    return float(case["dose_e_per_A2_per_s"]) * float(case["frame_interval_s"]) * 5


def kind_group(kind):
    """The program's kind text, reduced to optics / defect / drift."""
    return next(g for word, g in (("astigmatism", "optics"), ("defect", "defect"), ("drift", "drift")) if word in kind)


def rows_for(name, data, model=SUBMITTED):
    rows = []
    for e in data.evidence:
        k = e["case"]
        v, t, c = model.decide(e, data.cases[k]), data.labels[k], data.cases[k]
        rows.append(dict(set=name, case=k, specimen=c["specimen"], kV=c["kV"], true=t["origin"],
                         true_kind=t.get("kind", ""), true_onset=t.get("onset", ""), pred=v["origin"], kind=v["kind"],
                         onset=v["onset"], sure=v["sure"], rung=v["decided_by"] or "none", answered_by=v["model"],
                         votes=v["votes"], ratios={r: v[r] for r in RULES}, dose_rate=float(c["dose_e_per_A2_per_s"]),
                         received=received_dose(c), counts=int(c["counts_per_px"]),
                         change=gradual(np.array(e["free"])), evidence=e, case_row=c, folder=data.folder))
    return rows


def detail_problem(r):
    """Instrument found: is the kind or the start frame wrong? (synthetic labels only)"""
    if not r["case"].startswith("practice") or not r["true"] == r["pred"] == "instrument":
        return None
    problems = []
    if kind_group(r["kind"]) != KIND_WORD[r["true_kind"]]:
        problems.append("kind")
    if str(r["onset"]) != str(r["true_onset"]):
        problems.append("onset")
    return " and ".join(problems) or None


# mechanical groups: code -> title. The first that fits names the group (failure_mode).
MODES = {
    "D1": "Instrument found, wrong start frame",
    "D2": "Instrument found, wrong kind",
    "G2": "Graphene: instrument fault missed (said sample)",
    "G3": "Graphene: instrument fault read as beam damage",
    "M1": "Other specimens: instrument fault missed (said sample)",
    "M2": "Other specimens: instrument fault read as beam damage",
    "B1": "Beam damage called although the received dose is below what the material tolerates",
    "B2": "Sample read as beam damage",
    "B3": "Beam damage missed (said sample)",
    "B4": "Beam damage read as an instrument fault",
    "F1": "False alarm: sample read as an instrument fault",
}


def failure_mode(r):
    if r["detail"]:
        return "D2" if "kind" in r["detail"] else "D1"
    if r["true"] == "instrument":
        graphene = r["specimen"] == "gr"
        return ("G2" if graphene else "M1") if r["pred"] == "sample" else ("G3" if graphene else "M2")
    tolerated = DOSE["tolerated_e_per_A2"]
    if r["pred"] == "beam" and r["specimen"] in tolerated and r["received"] < tolerated[r["specimen"]]:
        return "B1"
    if r["pred"] == "beam":
        return "B2"
    if r["true"] == "beam":
        return "B3" if r["pred"] == "sample" else "B4"
    return "F1"


def similarity_grid(values, frames):
    grid = np.ones((frames, frames))
    for (i, j), v in zip(pairs(frames), similarity(values)):
        grid[i, j] = grid[j, i] = v
    return grid


def draw(r):
    data = r["folder"]
    if not (data / r["case_row"]["file"]).exists():      # skip a recording whose frames are missing
        return None
    s = load(data, r["case_row"])
    e = r["evidence"]
    n = frame_count(e["free"])
    fig = plt.figure(figsize=(15, 6.4), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15])
    axes = top.subplots(1, 5)
    aligned = [gaussian_filter(move(f, *(-p)), 1) for f, p in zip(s.frames, s.stage_px)]
    lo, hi = np.percentile(aligned, [1, 99])
    for k, (ax, img) in enumerate(zip(axes, aligned)):
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(f"frame {k}", fontsize=10)
        ax.axis("off")
    top.suptitle("frames, stage move undone, smoothed (Gaussian, 1 px) for display", fontsize=10)
    if np.allclose(e["free"], e["smear"]):      # the current method: one transformation per pair, one list
        grids = [("free", "similarity after the best named transformation (shift, blur, astigmatism, smear)")]
    else:
        grids = [("free", "similarity, any small filter (1 - free)"), ("smear", "similarity, smear only (1 - smear)")]
    panels = bottom.subplots(1, len(grids), squeeze=False)[0]
    for ax, (key, label) in zip(panels, grids):
        g = similarity_grid(e[key], n)
        shown = np.clip(g, 0.5, 1)
        ax.imshow(shown, cmap="Blues", vmin=0.5, vmax=1)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{g[i, j]:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if shown[i, j] > 0.8 else "#191919")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xlabel("frame")
        ax.set_ylabel("frame")
        ax.set_title(label + ("  (colour clipped to 0.5-1)" if (g < 0.5).any() else ""), fontsize=10)
    truth = r["true"] + (f", {r['true_kind']} at frame {r['true_onset']}" if r["true_kind"] not in ("", "none")
                         else "")
    said = r["pred"] + (f", {r['kind']} at frame {r['onset']}" if r["pred"] == "instrument" else "")
    fig.suptitle(f"{r['case']} ({r['specimen']}, {r['kV']} kV, {r['counts']} counts/px):  true {truth};  "
                 f"program said {said} ({r['sure']}, rule {r['rung']})", fontsize=11)
    out = RESULTS / f"errors_{r['case']}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out.name


def what_if(rows_by_set, rule):
    """Re-decide with the beam rule left out where `rule` holds. Counts fixed and broken answers per set."""
    without_beam = SUBMITTED.without("beam")
    out = {}
    for name, rows in rows_by_set.items():
        fixed = broke = 0
        for r in rows:
            new = without_beam.decide(r["evidence"], r["case_row"])["origin"] if r["pred"] == "beam" and rule(r) \
                else r["pred"]
            fixed += r["pred"] != r["true"] and new == r["true"]
            broke += r["pred"] == r["true"] and new != r["true"]
        out[name] = (fixed, broke)
    return out


def ratios_text(r):
    return ", ".join(f"{k} {v:.2f}" if abs(v) < 100 else f"{k} {v:.0f}" for k, v in r["ratios"].items())


def main():
    sets = {name: rows_for(name, data) for name, data in datasets().items()}
    flagged = []
    for name in (TEST, VALIDATION):
        for r in sets[name]:
            r["detail"] = detail_problem(r)
            if r["pred"] != r["true"] or r["detail"]:
                r["mode"] = failure_mode(r)
                r["figure"] = draw(r)
                flagged.append(r)
    wrong = [r for r in flagged if r["pred"] != r["true"]]
    details = [r for r in flagged if r["pred"] == r["true"]]

    lines = ["# Where the submitted method goes wrong", "",
             f"Made by `scripts/experiments/error_analysis.py` (config version {SINGLE.get('run.version')}), with "
             "the current method: evidence measured with `[filters] compare = \"parametric\"` (one named "
             "transformation per pair of frames), the six rules " + ", ".join(RULES) + ", and the submitted 5-model "
             f"ensemble (config/cv). {TEST}: the labelled challenge recordings, answered out of fold (labels give "
             f"the cause only). {VALIDATION}: synthetic seeds 21-24, never used for tuning, answered by a majority "
             "vote (labels give cause, kind and start frame). Start frames count from 0.", "",
             "The groups are mechanical (true cause, answer, specimen, the rule that decided). The written "
             "explanations of the earlier version of this report were made for the earlier method and are kept in "
             "`reports/earlier-method/error_analysis.md`; they were not checked again.", "",
             "## Groups", "",
             f"| group | what happens | {TEST} | {VALIDATION} | marked sure | rule that decided |",
             "|---|---|---|---|---|---|"]
    for code, title in MODES.items():
        members = [r for r in flagged if r["mode"] == code]
        if not members:
            continue
        counts = [sum(r["set"] == s for r in members) for s in (TEST, VALIDATION)]
        sure = sum(r["sure"] == "sure" for r in members)
        rules = ", ".join(f"{k} {n}" for k, n in Counter(r["rung"] for r in members).most_common())
        lines.append(f"| {code} | {title} | {counts[0]} | {counts[1]} | {sure} of {len(members)} | {rules} |")
    lines += ["", "G = graphene, M = other specimens, B = beam, F = false alarm (wrong cause); D = right cause, wrong "
              f"detail ({VALIDATION} only).", ""]

    n_val = len(sets[VALIDATION])
    found = sum(r["true"] == r["pred"] == "instrument" for r in sets[VALIDATION])
    sure_counts = {s: (sum(r["sure"] == "sure" for r in sets[s]),
                       sum(r["sure"] == "sure" and r["pred"] != r["true"] for r in sets[s]),
                       sum(r["sure"] != "sure" for r in sets[s]),
                       sum(r["sure"] != "sure" and r["pred"] != r["true"] for r in sets[s]))
                   for s in (TEST, VALIDATION)}
    wrong_val = [r for r in wrong if r["set"] == VALIDATION]
    lines += ["## Summary", "",
              f"- Wrong cause: {sum(r['set'] == TEST for r in wrong)} of {len(sets[TEST])} on the {TEST}, "
              f"{len(wrong_val)} of {n_val} on the {VALIDATION}.",
              f"- Instrument found but kind or start frame wrong: {len(details)} of {found} found instrument faults "
              f"({VALIDATION}).",
              f"- Graphene: {sum(r['specimen'] == 'gr' for r in wrong_val)} of {len(wrong_val)} wrong causes on the "
              f"{VALIDATION} (" + ", ".join(f"{kv} kV: {sum(r['specimen'] == 'gr' and r['kV'] == kv for r in wrong_val)}"
                                            for kv in ("80", "200")) + ").",
              "- Sure vs not sure: " + "; ".join(
                  f"{s}: {sure_counts[s][1]} wrong of {sure_counts[s][0]} 'sure', "
                  f"{sure_counts[s][3]} wrong of {sure_counts[s][2]} 'not sure'" for s in sure_counts) + ". "
              f"So {sum(r['sure'] != 'sure' for r in wrong)} of {len(wrong)} wrong causes were marked 'not sure'; "
              "the 'sure' wrong ones are "
              + (", ".join(f"{r['case']} ({r['mode']})" for r in wrong if r["sure"] == "sure") or "none") + ". "
              f"Of the {len(details)} detail errors, {sum(r['sure'] == 'sure' for r in details)} were marked 'sure'.",
              ""]

    lines += ["## What-if checks (in memory only, nothing adopted)", "",
              "Each row re-decides every recording with the beam rule left out where the condition holds, then "
              "counts answers that become right (fixed) and answers that become wrong (broken).", "",
              f"| condition | {TEST} fixed / broken | {VALIDATION} fixed / broken | {TUNING} fixed / broken |",
              "|---|---|---|---|"]
    tolerated = DOSE["tolerated_e_per_A2"]
    rules = {f"no beam for bio if received dose < tolerated ({tolerated['bio']:g} e/A2)":
             lambda r: r["specimen"] == "bio" and r["received"] < tolerated["bio"],
             "no beam for graphene at 80 kV": lambda r: r["specimen"] == "gr" and r["kV"] == "80"}
    for label, rule in rules.items():
        res = what_if(sets, rule)
        lines.append(f"| {label} | " + " | ".join(f"{a} / {b}" for a, b in res.values()) + " |")
    lines.append("")

    synthetic = sets[VALIDATION] + sets[TUNING]
    lines += ["## Supporting numbers", "",
              f"Received dose (e/A2 over 5 frames), bio, {TUNING} + {VALIDATION} (all 720 synthetic) and {TEST}:", "",
              "| set | bio beam: min | bio not beam: max |", "|---|---|---|"]
    for s, rows in (("720 synthetic", synthetic), (TEST, sets[TEST])):
        bio = [r for r in rows if r["specimen"] == "bio"]
        lines.append(f"| {s} | {min(r['received'] for r in bio if r['true'] == 'beam'):.1f} | "
                     f"{max(r['received'] for r in bio if r['true'] != 'beam'):.1f} |")
    gr = [r for r in synthetic if r["specimen"] == "gr"]
    lines += ["", "Graphene, all 720 synthetic: " + ", ".join(
        f"{kv} kV {o}: {sum(r['kV'] == kv and r['true'] == o for r in gr)}"
        for kv in ("80", "200") for o in ("sample", "instrument", "beam")) + ".", ""]
    col = lambda r: r["evidence"]["defects"]["column"]
    pix = lambda r: r["evidence"]["defects"]["pixel"]
    defect = [r for r in synthetic if r["true_kind"] == "defect"]
    clean = [r for r in synthetic if r["true_kind"] != "defect"]
    limit = DEFECT_SIGMAS[0]
    lines += [f"Defect scores (robust SDs; threshold {', '.join(f'{v:g}' for v in DEFECT_SIGMAS)} in the ensemble), "
              "all 720 synthetic:", "",
              f"| | column: median | column: max | column >= {limit:g} | pixel: max | pixel >= {limit:g} |",
              "|---|---|---|---|---|---|"]
    for label, group in (("labelled defect", defect), ("no defect", clean)):
        lines.append(f"| {label} ({len(group)}) | {np.median([col(r) for r in group]):.1f} | "
                     f"{max(col(r) for r in group):.1f} | {sum(col(r) >= limit for r in group)} | "
                     f"{max(pix(r) for r in group):.1f} | {sum(pix(r) >= limit for r in group)} |")
    lines += ["", "## Every case", "",
              "Ratios are value / threshold (of the model that answered, or for a vote of the first model that gave "
              "the winning answer): 1 or more fires; the first in the order " + ", ".join(RULES) + " decides. Dose "
              "rate in e/A2/s; received dose over 5 frames.", ""]
    for r in flagged:
        truth = r["true"] + (f" ({r['true_kind']}, frame {r['true_onset']})" if r["true_kind"] not in ("", "none")
                             else "")
        said = r["pred"] + (f" ({r['kind']}, frame {r['onset']})" if r["pred"] == "instrument" else
                            f" ({r['kind']})")
        what = "wrong cause" if r["pred"] != r["true"] else f"wrong {r['detail']}"
        votes = f", votes {r['votes']}" if r["votes"] else ""
        lines += [f"### {r['case']} - {r['set']}, {what}, group {r['mode']}", "",
                  f"- {r['specimen']}, {r['kV']} kV, dose rate {r['dose_rate']:g}, received {r['received']:.1f}, "
                  f"{r['counts']} counts/px",
                  f"- true: {truth}; program: {said}, **{r['sure']}**, decided by rule **{r['rung']}** "
                  f"({r['answered_by']}{votes})",
                  f"- ratios: {ratios_text(r)}",
                  f"- gradual change {r['change']:.4f} (beam_change of the single model "
                  f"{SINGLE.get('decision.beam_change')})",
                  f"- figure: {'`reports/' + r['figure'] + '`' if r['figure'] else 'no frames found'}", ""]
    (RESULTS / "error_analysis.md").write_text("\n".join(lines))
    print("\n".join(lines[:45]))


if __name__ == "__main__":
    main()
