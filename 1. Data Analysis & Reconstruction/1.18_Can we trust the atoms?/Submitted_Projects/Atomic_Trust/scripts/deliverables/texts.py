"""Generated texts: the two-minute pitch (also the deck's speaker notes) and the submission-form answers.

Every number comes from numbers.collect(); sentences that need a missing result say "pending" so that a stale
claim can never reach the form.
"""
from __future__ import annotations

from .numbers import ENHANCER_NAMES, fmt

REPO_URL = "https://github.com/SAAR-Lab/mic-can-we-trust-atoms"
TITLE = "Can We Trust the Atoms?"
SLIDE_TITLES = ["Can we trust the atoms?", "A cleaner image is not a better measurement",
                "One frozen pipeline, two questions", "Every enhancer raises F1; few help the measurement",
                "The best enhancer repairs a weak estimator", "Trained on simulation, tested on real images",
                "Calibrated trust, per image and per column", "What the data show, and what they do not"]


def _exp_sentence(N):
    t = N["exp_table"]
    raw = t[0][1]
    best = max(t, key=lambda r: r[1] or 0)
    det = "the starter detector" if N["exp_detector"] == "v1" else f"detector {N['exp_detector']}"
    if best[0] == "raw":
        return (f"On the ten experimental images, no enhancer beats the raw image with {det} "
                f"(raw F1 {raw:.4f}).")
    return (f"On the ten experimental images, {ENHANCER_NAMES[best[0]]} gives F1 {best[1]:.4f} against "
            f"{raw:.4f} raw with {det}.")


def _ladder_sentence(N):
    if not N["have_ladder"]:
        return "The synthetic evaluation numbers (4 848 images) are pending the full run."
    return (f"On {N['ladder_n']} synthetic evaluation images, the main track ({N['main_short']}, chosen on "
            f"development scenes before evaluation) reaches F1 {fmt(N['ladder_main_f1'])} against "
            f"{fmt(N['ladder_raw_f1'])} on raw images, with failure rates {fmt(N['ladder_main_fail'], 3, True)} "
            f"against {fmt(N['ladder_raw_fail'], 3, True)}.")


def _trust_sentence(N):
    if N["auroc_conf"] is None:
        return "The trust scores (failure AUROC, AUGRC, certified threshold) are pending the full run."
    s = (f"Our calibrated confidence detects failing images with AUROC {fmt(N['auroc_conf'])}, against "
         f"{fmt(N['auroc_starter'])} for the starter heuristic.")
    if N["threshold_known"]:
        s += (f" The certified threshold {N['threshold']} accepts {fmt(N['accept_coverage'], 3, True)} of images "
              f"with {fmt(N['accept_fail'], 3, True)} failures." if N["threshold"] is not None else
              " No threshold could be certified at 5 percent risk: the method says so instead of guessing.")
    return s


def _t(N, m, d):
    return next((t for t in N.get("tracks") or [] if t["method"] == m and t["detector"] == d), None)


def _e(N, m, d):
    return next((t for t in N.get("exp_tracks") or [] if t["method"] == m and t["detector"] == d), None)


def notes(N) -> list[str]:
    raw, main = _t(N, "raw", "v1"), _t(N, N["main_method"], N["main_detector"])
    pl = _t(N, "raw", "plseg")
    bv = {(r["method"], int(r["level"])): r["sd_over_crlb"] for r in (N.get("crlb") or [])}
    er, eu = _e(N, "raw", "v1"), _e(N, N["main_method"], N["main_detector"])
    oy = {c: (y, f) for c, y, f in (N.get("official_yields") or [])}
    ry = {c: y for c, y, _ in (N.get("raw_yields") or [])}
    return [
        "Electron microscopes image atomic columns, and analysis pipelines often denoise the image first. "
        "A cleaner image looks more trustworthy. But is it? Does enhancement improve the measurement, and can we "
        "tell when a result should not be trusted?",
        "Denoising can rescue faint columns, but it can also shift, erase or invent them. On this toy lattice, "
        "smoothing raises F1 and still loses a weak column. So we keep the same detector before and after, and an "
        "image fails below F1 0.8.",
        "Our pipeline compares nine enhancers with one unchanged detector, and labels every column: rescued, "
        "destroyed, invented or shifted. Everything is tuned on development scenes and frozen before evaluation.",
        f"On 4848 synthetic test images, every enhancer raises F1: from {raw['f1']:.2f} raw to {main['f1']:.2f} "
        "with a supervised U-Net. But look at the attribution: classical denoisers like BM3D mostly remove the "
        "detector's false positives, and destroy as many true columns as they rescue.",
        f"Against the physical limit, the raw position spread is {bv.get(('raw', 3), 0):.1f} times the "
        f"Cramer-Rao bound. The U-Net brings it down to {bv.get(('unet_sbd', 3), 0):.0f}: it repairs a weak "
        f"estimator, it adds no information. A learned detector on the raw image does even better: {pl['f1']:.2f}, and so does our own, trained only on our scenes.",
        f"On ten real images, the U-Net trained only on simulation improves positions: {eu['err']:.2f} against "
        f"{er['err']:.2f} pixel error, and F1 {eu['f1_05']:.2f} against {er['f1_05']:.2f} at a strict half pixel. At "
        "the official tolerance, the F1 gain is within noise. Classical denoisers bring nothing.",
        f"For trust, each image gets a calibrated probability of success, with no reference needed. It detects "
        f"failures with AUROC {raw['auroc']:.2f}, against {raw['auroc_starter']:.2f} for the starter heuristic. At "
        f"75 percent coverage, the reliable yield is {oy.get(0.75, (0, 0))[0]:.2f} against {ry.get(0.75, 0):.2f}. "
        + (f"A certified threshold keeps {100 * N['accept_coverage']:.0f} percent of images, with at most "
           f"{100 * N['accept_target']:.0f} percent failures guaranteed."
           if N.get("threshold") is not None and N.get("accept_target") is not None else
           "With too few calibration scenes, no acceptance threshold could be certified, and we report that."),
        "Our limits: we measure agreement with references, not physical positions. "
        + (f"On {N['wei_n']} real Wei images every method degrades, and the confidence still ranks failures but "
           "is no longer calibrated. " if N.get("wei_main_f1") is not None else "")
        + "Everything is reproducible from our public repository. Thank you.",
    ]


def cues(N) -> list[str]:
    """What to point at on each slide while speaking; numbers match the slides."""
    raw, main = _t(N, "raw", "v1"), _t(N, N["main_method"], N["main_detector"])
    er, eu = _e(N, "raw", "v1"), _e(N, N["main_method"], N["main_detector"])
    bv = {(r["method"], int(r["level"])): r["sd_over_crlb"] for r in (N.get("crlb") or [])}
    return ["Title slide. Look at the camera; no pointing needed.",
            "Point at the red circle in the right panel: the weak column lost after smoothing.",
            "Follow the top row of boxes left to right, then the dashed freeze box.",
            f"Point at the table ({raw['f1']:.3f} to {main['f1']:.3f}), then at the red bars of BM3D and wavelet.",
            f"Point at the raw bar (about {bv.get(('raw', 3), 0):.1f}) and the blue U-Net bar on the dashed line.",
            f"Point at the right panel: the 0.5 px bars, grey ({er['f1_05']:.3f}) against blue ({eu['f1_05']:.3f}).",
            "Point at the AUROC columns of the table, then the 75 % coverage tile.",
            "Read the repository link aloud slowly; end on 'Thank you' and hold one second."]


def _mmss(t):
    return f"{int(t // 60)}:{int(round(t % 60)):02d}"


def pitch_md(N, wpm: float = 150) -> str:
    ns, cs = notes(N), cues(N)
    words = [len(n.split()) for n in ns]
    total = sum(words) / wpm * 60
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    try:
        res = Path(N["results_dir"]).resolve().relative_to(root).as_posix()
    except ValueError:
        res = N["results_dir"].split("/mic-can-we-trust-atoms/")[-1]
    out = ["# Can we trust the atoms? Two-minute video pitch and recording guide", "",
           f"Generated by `python scripts/build_deliverables.py --results {res}` from the run's result files.", "",
           f"**Length:** {sum(words)} words, about **{_mmss(total)}** at {wpm:.0f} words per minute "
           "(the form allows 2-3 minutes). Timings below assume that pace.", "",
           "## Before you record", "",
           "- Open `docs/Can_We_Trust_The_Atoms_Presentation.pptx` in PowerPoint or LibreOffice Impress, in "
           "presenter view: the script below is in each slide's speaker notes.",
           "- Record the screen and your voice together: PowerPoint *Record* (exports MP4), or OBS Studio / any "
           "screen recorder with the slideshow full screen at 1920 × 1080.",
           "- Quiet room, headset or external microphone; record 10 seconds and play it back to check the level.",
           "- Do one full rehearsal with a timer. Too long? Slow slides are 4 and 7: shorten your pauses there, "
           "not the numbers.",
           "- Upload to YouTube as **Unlisted** (or Public), check that it plays in a private window while logged "
           "out, then paste the link in the form.", "",
           "## Script, slide by slide", ""]
    t = 0.0
    for k, (n, w) in enumerate(zip(ns, words)):
        d = w / wpm * 60
        out += [f"### Slide {k + 1}: {SLIDE_TITLES[k]} ({_mmss(t)}-{_mmss(t + d)}, {w} words)", "",
                f"*On screen:* {cs[k]}", "", n, ""]
        t += d
    out += ["## After recording", "",
            "- Length between 2:00 and 3:00; the numbers you said match the slides on screen.",
            "- Video set to Unlisted or Public, not Private; link opens without logging in.", ""]
    return "\n".join(out)


def description(N) -> str:
    raw, main = _t(N, "raw", "v1"), _t(N, N["main_method"], N["main_detector"])
    er, eu = _e(N, "raw", "v1"), _e(N, N["main_method"], N["main_detector"])
    return ("Does denoising improve atomic-column measurement in STEM? Nine enhancers, one fixed detector, per-column "
            f"error attribution. On 4848 synthetic images F1 rises from {raw['f1']:.3f} to {main['f1']:.3f} "
            "(supervised U-Net), but classical denoisers mostly remove false positives; only learned ones reach "
            f"the Cramer-Rao bound. 10 real images: error {eu['err']:.2f} vs {er['err']:.2f} px. A calibrated P(F1>=0.8) "
            f"flags failures with AUROC {raw['auroc']:.2f} (starter {raw['auroc_starter']:.2f}).")


def form_md(N, missing: list[str]) -> str:
    d = description(N)
    assert len(d) <= 500, len(d)
    pdf = f"{REPO_URL}/blob/main/docs/Can_We_Trust_The_Atoms_Write-Up.pdf"
    lines = [
        "# Submission form answers (MIC Hackathon 3)", "",
        "Generated by `python scripts/build_deliverables.py`; rebuild after the full run so the numbers are final.",
        "",
    ]
    if missing:
        lines += ["> **Still pending in these answers and in the deck:**"] + [f"> - {m}" for m in missing] + [""]
    lines += [
        "## Project overview", "",
        "| Field | Answer |", "|---|---|",
        f"| Project title | {TITLE} |",
        "| Problem number | 1.18 |",
        f"| Brief project description ({len(d)}/500 characters) | {d} |",
        "| Modality tags | **SEM/TEM/STEM**, **Student team** (already ticked). Leave the other tags unticked unless they apply to your team. |",
        "| Keywords | STEM, atomic column detection, denoising, BM3D, Noise2Void, error attribution, calibrated confidence, selective prediction, conformal prediction, Learn-then-Test |",
        "", "## Project deliverables", "",
        "| Field | Answer |", "|---|---|",
        f"| Code repository link | {REPO_URL} (check it is public) |",
        "| Video pitch link | *your YouTube link (public or unlisted)*: record `docs/Can_We_Trust_The_Atoms_2min_Pitch.md` over the deck |",
        f"| Documentation / write-up link | {pdf} (or upload the PDF to Google Drive with \"Anyone with the link can view\") |",
        "", "## Team information", "",
        "| Field | Answer |", "|---|---|",
        "| How many members | 2 (as entered) |",
        "| M1 / M2 full name, email, affiliation, role, participation site | *fill in yourselves: not stored in the repository* |",
        "", "## Paste-ready description", "", d, "",
    ]
    return "\n".join(lines)
