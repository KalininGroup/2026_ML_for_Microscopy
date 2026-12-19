"""Plain-language explanations shown in the window and the report. No measuring happens here."""
from __future__ import annotations

import numpy as np

# kind -> (what it is, how the program decides, what else it could be)
FLAG_EXPLAIN = {
    "gap": ("A stretch where the basal lamina is interrupted.",
            "Two traced pieces face each other and no band is visible in the image between them, or the band is "
            "lost inside a trace and (if a detector was used) the detector sees nothing there either.",
            "A tangential cut, a fold in the section, low contrast, or a stretch that was simply not marked."),
    "uncertain_gap": ("A stretch inside a traced membrane where no boundary could be made out on either side.",
                      "Neither a dark membrane line nor a step in brightness was found over at least the minimum gap length.",
                      "Most often poor contrast or an oblique cut. Treat as 'not measurable here', not as a break."),
    "thinning": ("The lamina is clearly thinner here than in the rest of the image.",
                 "Thickness stays below the thinning ratio of the reference thickness, and outside the normal spread, "
                 "over at least the minimum run length.",
                 "The blood-air barrier is naturally thin where epithelial and endothelial laminae fuse."),
    "thickening": ("The lamina is clearly thicker here than in the rest of the image.",
                   "Thickness stays above the thickening ratio of the reference thickness, and outside the normal "
                   "spread, over at least the minimum run length.",
                   "An oblique cut makes any membrane look thicker. So does a boundary set on the wrong structure."),
    "branching": ("The traced lamina splits into two or more arms. This is usually normal anatomy.",
                  "Three or more centre lines meet at one point after short side spurs are removed.",
                  "Epithelial and endothelial laminae separating at the edge of the thin barrier, which is normal. "
                  "Also an annotation that touches a neighbouring structure."),
    "infolding": ("The lamina bends sharply or runs a wavy course here. Often this is just the curve around a capillary.",
                  "The path is much longer than the straight line between its ends over a short window, or it turns "
                  "sharply within a short distance.",
                  "The natural curve around a capillary, or a hand-drawn trace that wobbles."),
    "deposit": ("A compact, very dark mass sitting inside the band.",
                "A blob clearly darker than the band interior, at least the minimum size in both directions, with at "
                "least half of it lying between the two boundaries.",
                "A grazed organelle or vesicle of the neighbouring cell, a stain precipitate, or a dark cell process."),
    "multilayer": ("Three or more basal laminae run in parallel (multilamination).",
                   "A line drawn across the membrane meets three or more separately traced bands within the search "
                   "distance, over at least the minimum run length.",
                   "Laminae of different neighbouring structures that happen to lie close. Two parallel bands are "
                   "normal where epithelial and endothelial laminae are not fused, and are not flagged. Arms that "
                   "join this trace at a branch point are not counted as layers."),
    "lamellation": ("The lamina splits into strands that run apart and join again.",
                    "Two or more traced strands leave one branch point and meet again at another (or loop back) within "
                    "the set length. It only sees strands that were marked separately.",
                    "Two neighbouring laminae that touch twice, or a hole left in a hand-painted band."),
    "reduplication": ("An extra dark line runs inside the band, as if the lamina were doubled.",
                      "A dark line stronger than the threshold lies between the two boundaries over the minimum run length.",
                      "A clearly visible lamina densa (the rule fires on it in the demo picture), a cell process or collagen "
                      "fibril caught inside a wide band, or a band drawn across two structures."),
}

GLOSSARY = """HOW TO USE
 1  Open an image, a stack folder, or saved work.
 2  Mark the lamina: use the annotation in the file, press Detect (once a model is installed), or paint a
    rough band along it. The band only tells the program where to look.
 3  Measure. The program follows the two edges of the band on the original image.
 4  Review. Click a flag to jump to it; click anywhere on a trace to see how the thickness was read there.
 5  'PDF report' gives one document with the numbers, the flagged sites and the papers you saved in the
    literature side bar. 'Export all' adds tables, masks and an HTML report. 'Save work' lets you carry on later.

WHAT THE COLOURS MEAN
 yellow band        where you (or the file, or the detector) said the lamina runs
 blue to red line   apparent thickness, thin to thick (scale at the top left of the image)
 dashed grey line   traced, but the edges could not be made out, so no thickness is given
 green lines        the two measured edges (visible when zoomed in)
 cyan fill          the pixel-level segmentation between the measured edges ("segmentation" box)
 circles            flagged sites; the colour tells the type (see the Flags tab)

WORDS
 Basal lamina       the thin layer under epithelial and endothelial cells: lamina rara (pale, next to
                    the cell) plus lamina densa (darker core). The fibroreticular lamina is not measured.
 Apparent thickness distance between the two edges in the plane of the section. A membrane cut at a slant
                    looks thicker than it is. In a stack the program can correct for this.
 Spread in image    how far the median thickness moves when other stretches of this image are sampled.
                    It is not a statement about accuracy.
 Continuity         intact length divided by intact length plus gap length. 'At most' counts only clear
                    gaps; 'at least' also counts every unclear stretch as a gap. The truth lies between.
 Unclear stretch    a traced stretch where no edge could be seen. Hidden in the Flags list unless ticked.
 Reference          the thickness that thickening and thinning are judged against (box at the top). Left
                    empty, it is the image's own median, so an evenly thick or thin image raises neither.
 Harmonic mean      a thickness average that weights thin places more, as diffusion across the barrier does.
 Tortuosity         path length divided by the straight distance; 1 means straight.
 Group (Patterns)   stretches of membrane that look alike by the numbers. Experimental; not a diagnosis.
 *                  experimental: deposit, multilamination, reduplication and lamellation. The rules work on
                    made-up test images but have not been confirmed on real tissue. Settings can switch them
                    off. Lamina rara / densa and tilt correction in stacks stay off until switched on there.

LIMITS
 Research use only. No number here has been compared with expert measurements, and no flag has been
 confirmed by a pathologist. See the README for what was checked.
"""


EXPERIMENTAL_NOTE = "* Experimental: tested on synthetic images only. 'None found' means not found by this rule, not absent."


def metric_table(res) -> list[tuple[str, str, str, str]]:
    """The results as rows of (section, metric, result, how it is defined here)."""
    s, p = res.summary, res.params
    f = lambda v, unit="", nd=0: "n/a" if v is None or not np.isfinite(v) else f"{v:.{nd}f}{unit}"
    ref = f(s.get("thickness_reference_nm"), " nm")
    ref_word = f"your reference, {ref}" if s.get("reference_given") else f"this image's median, {ref}"

    def sites(kind, experimental=False):
        if experimental and not p.experimental_flags:
            return "switched off (Settings)"
        fl = [x for x in res.flags if x.kind == kind]
        if not fl:
            return "none found"
        length = sum(x.length_nm for x in fl if x.s1_nm > x.s0_nm)
        return f"{len(fl)} site{'s' if len(fl) != 1 else ''}" + (f", {length / 1e3:.2f} µm in all" if length else "")

    per10 = s.get("gaps_per_10um")
    gaps = f"{s['n_gaps']}" + (f"  ({per10:.2f} per 10 µm = {10 * per10:.1f} per 100 µm)" if per10 is not None and np.isfinite(per10) else "")
    rows = [
        ("Thickness", "Median", f(s["thickness_median_nm"], " nm"), "Edge-to-edge distance in the section plane."),
        ("Thickness", "Spread in this image", f"{f(s.get('thickness_median_ci_low_nm'))} to {f(s.get('thickness_median_ci_high_nm'), ' nm')}",
         f"Median variation across {s.get('n_independent_windows', 0)} stretches. Not accuracy."),
        ("Thickness", "Typical range", f"{f(s['thickness_p10_nm'])} to {f(s['thickness_p90_nm'], ' nm')}", "10th to 90th percentile."),
        ("Thickness", "Harmonic mean", f(s["thickness_harmonic_mean_nm"], " nm"), "Average weighted towards thin places."),
    ]
    if s.get("layers_attempted"):
        rows += [("Thickness", "Lamina rara, each side*", f(s["rara_nm_median"], " nm"), f"Pale layer beside each membrane; resolved on {f(s['layers_resolved_pct'], ' %')} of the length."),
                 ("Thickness", "Lamina densa*", f(s["densa_nm_median"], " nm"), "Dark core between the pale layers.")]
    rows += [
        ("Features", "Thickening", sites("thickening"), f"≥ {p.thick_ratio:g} × reference ({ref_word}) for ≥ {p.thickness_run_nm:g} nm."),
        ("Features", "Thinning", sites("thinning"), f"≤ {p.thin_ratio:g} × reference ({ref_word}) for ≥ {p.thickness_run_nm:g} nm."),
        ("Features", "Continuity", f"at least {f(s['continuity_lower_bound_pct'], ' %')}, at most {f(s['continuity_pct'], ' %')}",
         "Intact / (intact + gaps). 'At least' counts unclear stretches as gaps."),
        ("Features", "Gaps", gaps, "No band between two facing trace ends."),
        ("Features", "Unclear stretches", f"{s['n_possible_gaps']}", f"Traced, but no edges seen for ≥ {p.min_gap_nm:g} nm."),
        ("Features", "Reduplication*", sites("reduplication", True), f"Second dark line inside the band for ≥ {p.redup_run_nm:g} nm."),
        ("Features", "Multilamination*", sites("multilayer", True), f"≥ {p.layer_flag_count} parallel bands within {p.layer_search_nm:g} nm."),
        ("Features", "Lamellation*", sites("lamellation", True), f"Strands that split and rejoin within {p.lamellation_max_nm / 1e3:g} µm."),
        ("Features", "Infolding (curved stretch)", sites("infolding"), "Sharp turn or wavy course. Often a normal capillary curve."),
        ("Features", "Deposit*", sites("deposit", True), "Compact, very dark mass, at least half inside the band."),
        ("Features", "Branch point", sites("branching"), "Three or more arms meet. Usually normal."),
        ("What was measured", "Membrane traced", f"{f(s['traced_length_um'], ' µm', 1)} in {s['n_traces']} traces", "Total centre-line length."),
        ("What was measured", "Edges found on", f"{f(s['measured_fraction_pct'], ' %')} of the trace", "Share of trace with both edges seen (thickness measured only there)."),
        ("What was measured", "Lamina marked by", res.source or "not recorded", "Source of the yellow band."),
        ("What was measured", "Lamina looks like", "grey band between cell membranes" if s.get("appearance") == "between_lines" else "single dark band",
         "Sets how edges are read (change in Settings)."),
    ]
    return rows


def _fin(v):
    return v is not None and np.isfinite(v)


def trust_notes(s: dict, px_nm: float) -> list[tuple[str, str]]:
    """(level, sentence) pairs: level is 'good', 'care' or 'poor'."""
    out = []
    mf = s.get("measured_fraction_pct", 0.0)
    if mf >= 60:
        out.append(("good", f"Edges found on {mf:.0f} % of the trace."))
    elif mf >= 30:
        out.append(("care", f"Edges found on only {mf:.0f} % of the trace; thickness describes that part."))
    else:
        out.append(("poor", f"Edges found on only {mf:.0f} % of the trace; thickness is rough."))
    med = s.get("thickness_median_nm")
    if _fin(med):
        if med < 4 * px_nm:
            out.append(("poor", f"Lamina is ~{med / px_nm:.1f} px wide; thickness is coarse."))
        elif med < 8 * px_nm:
            out.append(("care", f"Lamina is ~{med / px_nm:.0f} px wide; 1 px = {100 * px_nm / med:.0f} % of thickness."))
        else:
            out.append(("good", f"Lamina is ~{med / px_nm:.0f} px wide: enough resolution."))
    n = s.get("n_independent_windows", 0)
    if n and n < 10:
        out.append(("care", f"Only {n} stretches measured; median is uncertain."))
    lo, hi = s.get("continuity_lower_bound_pct"), s.get("continuity_pct")
    if _fin(lo) and _fin(hi) and hi - lo > 15:
        out.append(("care", f"Continuity {lo:.0f}–{hi:.0f} %: many unclear stretches."))
    if s.get("traced_length_um", 0) < 5:
        out.append(("care", "Under 5 µm traced; gap rates are unstable."))
    if s.get("appearance") == "dark_band":
        out.append(("care", "Single dark band: width read at half depth, less precise."))
    return out


def next_step(has_image: bool, has_px: bool, has_mask: bool, has_result: bool, has_detector: bool, n_flags: int) -> str:
    if not has_image:
        return "Step 1: open an image or a stack folder, or press Demo to see an example."
    if not has_px:
        return "This file has no scale. Type the pixel size in nm before going on."
    if not has_mask:
        how = "press Detect, or " if has_detector else ""
        return f"Step 2: mark the basal lamina. {how.capitalize()}choose 'Paint lamina' and draw a rough band along it."
    if not has_result:
        return "Step 3: press Measure."
    if n_flags:
        return ("Step 4: review. Click a row in the Flags tab to jump to it, or click on a coloured trace to see how "
                "the thickness was read there. Then Export.")
    return "Measured. Click on a coloured trace to see how the thickness was read there, then Export."


def explain_flag(f) -> str:
    what, how, other = FLAG_EXPLAIN.get(f.kind, ("", "", ""))
    if f.kind in ("deposit", "multilayer", "reduplication", "lamellation"):
        what = "EXPERIMENTAL RULE, shown to work only on made-up images. " + what
    return (f"WHAT   {what}\nHERE   {f.note} Confidence: {f.confidence}.\nRULE   {how}\n"
            f"COULD ALSO BE   {other}")
