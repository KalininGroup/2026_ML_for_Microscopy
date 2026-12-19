"""Writing results to disk: tables (CSV), a findings file (JSON) with literature queries, and an HTML report."""
from __future__ import annotations

import base64
import datetime
import html
import io
import json
import os

import numpy as np
import pandas as pd

from . import __version__
from .analysis import FLAG_KINDS, FLAG_LABEL, ImageResult
from .explain import EXPERIMENTAL_NOTE, FLAG_EXPLAIN, trust_notes
from .render import flag_thumbnail, overview
from .segment import refined_mask, segmentation_stats

DISCLAIMER = ("Research use only. Not a diagnostic device. Flags are candidates for expert review. Thickness is "
              "apparent thickness in the section plane unless marked as tilt-corrected.")

# What each pattern is called in the literature, as search text for a semantic paper search.
QUERIES = {
    "gap": ["basement membrane discontinuity gaps electron microscopy {organ} injury",
            "alveolar basement membrane disruption denudation ultrastructure repair"],
    "thickening": ["basement membrane thickening ultrastructure {organ} morphometry",
                   "alveolar capillary basement membrane thickening diabetes fibrosis electron microscopy"],
    "thinning": ["basement membrane thinning attenuation ultrastructure {organ}",
                 "thin basement membrane collagen IV defect electron microscopy"],
    "multilayer": ["basement membrane multilamination multilayering capillary chronic antibody-mediated rejection",
                   "peritubular or alveolar capillary basement membrane multilayering thrombotic microangiopathy",
                   "buried basal lamina mural incorporation idiopathic pulmonary fibrosis ultrastructure"],
    "reduplication": ["basement membrane reduplication duplication lamina densa ultrastructure {organ}",
                      "repeated endothelial injury basal lamina reduplication electron microscopy"],
    "branching": ["basement membrane branching splitting lamina densa ultrastructure",
                  "fusion of epithelial and endothelial basement membranes blood-air barrier"],
    "infolding": ["basement membrane infolding wrinkling folding alveolar collapse electron microscopy",
                  "alveolar septal folding basal lamina pleating collapse induration"],
    "lamellation": ["basement membrane lamellation splitting lamina densa basket-weave ultrastructure {organ}",
                    "lamina densa splitting into strands reticulation electron microscopy"],
    "deposit": ["electron-dense deposits basement membrane ultrastructure {organ}",
                "immune complex deposits alveolar capillary basement membrane electron microscopy"],
}


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, np.ndarray):
        return [_clean(x) for x in v.tolist()]
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def findings(res: ImageResult, discovery=None, volume=None, reviewed: dict | None = None, papers=None) -> dict:
    """Everything a later step (a person or a literature-search agent) needs, with the settings that made it."""
    reviewed = reviewed or {}
    organ = res.organ or "tissue"
    s = res.summary
    patterns = []
    for kind in FLAG_KINDS:
        fl = [f for f in res.flags if f.kind == kind and reviewed.get(f.id, "") != "rejected"]
        if not fl or kind == "uncertain_gap":
            continue
        lengths = [f.length_nm for f in fl if f.length_nm > 0]
        patterns.append({
            "pattern": FLAG_LABEL[kind], "kind": kind, "count": len(fl),
            "confirmed_by_reviewer": sum(1 for f in fl if reviewed.get(f.id) == "accepted"),
            "per_10um": round(len(fl) / max(s["traced_length_um"] / 10.0, 1e-9), 2),
            "median_extent_nm": round(float(np.median(lengths)), 1) if lengths else None,
            "meaning": FLAG_EXPLAIN[kind][0], "rule": FLAG_EXPLAIN[kind][1], "could_also_be": FLAG_EXPLAIN[kind][2],
            "examples": [f.note for f in fl[:3]],
            "literature_queries": [q.format(organ=organ) for q in QUERIES.get(kind, [])],
        })
    out = {
        "tool": f"LaminaScope {__version__}", "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "disclaimer": DISCLAIMER,
        "image": {"name": res.name, "organ": res.organ, "sample": res.sample, "pixel_size_nm": res.px_nm,
                  "shape": list(res.shape), "mask_source": res.source},
        "measurements": _clean({k: v for k, v in s.items() if not isinstance(v, (list, dict))}),
        "trust": [{"level": lv, "note": txt} for lv, txt in trust_notes(s, res.px_nm)],
        "patterns": patterns,
        "literature_saved_by_user": [p.to_dict() for p in (papers or [])],
        "parameters": res.params.to_dict(),
        "caveats": [
            "Thickness is the distance between the two boundaries of the band in the section plane. Oblique "
            "sectioning makes it larger than the true thickness.",
            f"Structures smaller than about {2 * res.px_nm:.0f} nm (two pixels) cannot be sized at this magnification.",
            "An 'unclear stretch' is a stretch where no edge was seen; it may be a real interruption, a "
            "tangential cut or poor contrast. Continuity is therefore given with a lower bound.",
            "Flags come from fixed rules with adjustable thresholds; none has been validated against expert labels.",
        ],
    }
    if discovery is not None and discovery.n_clusters:
        out["discovered_groups"] = _clean({"n_groups": discovery.n_clusters, "silhouette": discovery.silhouette,
                                           "note": discovery.note, "groups": discovery.clusters,
                                           "n_outlier_windows": int(discovery.windows["outlier"].sum())})
    if volume is not None:
        hide = () if res.params.show_tilt_correction else ("thickness_corrected_median_nm", "tilt_median_deg")
        out["volume"] = _clean({k: v for k, v in volume.summary.items() if k != "gap_runs" and k not in hide})
        out["volume"]["gap_runs"] = _clean(volume.summary.get("gap_runs", []))
    out["literature_search"] = {
        "how": "Give this file to an assistant that has the Valency MCP server (https://mcp.valency.io/) connected. "
               "For each pattern, run semantic_search_papers with the queries listed, then find_similar_papers and "
               "get_citing_papers on the best hits. Quote only papers the search returned, with DOI. Treat links "
               "between a measured pattern and a disease mechanism as hypotheses.",
        "prompt": _prompt(out["image"], out["measurements"], patterns),
    }
    return out


def _prompt(image, m, patterns) -> str:
    m = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in m.items()}
    lines = [f"An electron micrograph of {image['organ'] or 'tissue'} (sample {image['sample'] or 'n/a'}) was measured "
             f"with LaminaScope. Basal lamina: median apparent thickness {m.get('thickness_median_nm')} nm "
             f"(10th-90th percentile {m.get('thickness_p10_nm')}-{m.get('thickness_p90_nm')} nm), continuity "
             f"{m.get('continuity_pct')} % (lower bound {m.get('continuity_lower_bound_pct')} %), "
             f"{m.get('gaps_per_10um')} gaps per 10 um over {m.get('traced_length_um')} um traced.", "Patterns flagged:"]
    for p in patterns:
        lines.append(f"- {p['pattern']}: {p['count']} sites ({p['per_10um']} per 10 um). Search: " + " | ".join(p["literature_queries"]))
    lines.append("Using the Valency tools, find published work on what each pattern means for basement membrane injury "
                 "or remodelling, and reported normal thickness for this tissue. Cite DOIs. Separate what the papers "
                 "show from what is only suggested, and say when nothing relevant was found.")
    return "\n".join(lines)


def _png_b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _fmt(v, unit="", nd=0):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.{nd}f}{unit}"


def measurement_rows(res: ImageResult) -> list[tuple[str, str]]:
    """The headline numbers as (what, value) pairs, shared by the HTML and the PDF report."""
    s = res.summary
    rows = [
        ("Pixel size", _fmt(res.px_nm, " nm", 2)), ("Membrane traced", _fmt(s["traced_length_um"], " µm", 1)),
        ("Share of the trace with a measured thickness", _fmt(s["measured_fraction_pct"], " %")),
        ("Apparent thickness, median", _fmt(s["thickness_median_nm"], " nm") +
         f" (spread within the image {_fmt(s.get('thickness_median_ci_low_nm'))} to {_fmt(s.get('thickness_median_ci_high_nm'), ' nm')}, "
         f"from {s.get('n_independent_windows', 0)} stretches; not a statement of accuracy)"),
        ("Apparent thickness, 10th to 90th percentile", f"{_fmt(s['thickness_p10_nm'])} to {_fmt(s['thickness_p90_nm'], ' nm')}"),
        ("Harmonic mean thickness", _fmt(s["thickness_harmonic_mean_nm"], " nm")),
        ("Continuity", f"at least {_fmt(s['continuity_lower_bound_pct'], ' %', 1)} (every unclear stretch counted as a gap), "
                       f"at most {_fmt(s['continuity_pct'], ' %', 1)} (clear gaps only)"),
        ("Gaps", f"{s['n_gaps']} ({_fmt(s['gaps_per_10um'], '', 2)} per 10 µm), plus {s['n_possible_gaps']} unclear stretches"),
        ("Thickening / thinning judged against", f"{_fmt(s['thickness_reference_nm'], ' nm')} "
         + ("(reference entered by the user)" if s.get("reference_given") else "(this image's own median)")),
    ]
    if s["layers_attempted"]:
        rows += [("Lamina rara (each side), median (experimental)", _fmt(s["rara_nm_median"], " nm")),
                 ("Lamina densa, median (experimental)", _fmt(s["densa_nm_median"], " nm")),
                 ("Share of measured length where the layers were resolved", _fmt(s["layers_resolved_pct"], " %"))]
    return rows


def html_report(image: np.ndarray, res: ImageResult, discovery=None, volume=None, reviewed: dict | None = None,
                max_thumbs: int = 24, papers=None) -> str:
    reviewed = reviewed or {}
    s = res.summary
    e = html.escape
    rows = measurement_rows(res)
    parts = [f"""<!doctype html><html><head><meta charset="utf-8"><title>LaminaScope report: {e(res.name)}</title>
<style>body{{font:14px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:32px auto;max-width:1100px;color:#1c1c1e}}
h1{{font-size:22px}}h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse}}td,th{{padding:4px 12px 4px 0;text-align:left;vertical-align:top}}th{{color:#555;font-weight:600}}
.note{{background:#fff7e0;border-left:4px solid #e0a800;padding:8px 12px;margin:12px 0}}
.thumb{{display:inline-block;width:228px;margin:0 8px 14px 0;vertical-align:top;font-size:12px}}.thumb img{{border:1px solid #999}}
img.ov{{max-width:100%;border:1px solid #999}}small{{color:#666}}</style></head><body>
<h1>Basal lamina report: {e(res.name)}</h1>
<p><small>LaminaScope {__version__} · {datetime.datetime.now():%Y-%m-%d %H:%M} · organ: {e(res.organ or 'not given')} · sample: {e(res.sample or 'not given')} · mask from: {e(res.source or 'not recorded')}</small></p>
<div class="note">{e(DISCLAIMER)}</div>
<h2>Measurements</h2><table>""" + "".join(f"<tr><th>{e(k)}</th><td>{e(v)}</td></tr>" for k, v in rows) + "</table>"]
    colour = {"good": "#1a7f37", "care": "#9a6700", "poor": "#b42318"}
    parts.append("<h2>How far to trust these numbers</h2><ul>" + "".join(
        f'<li><b style="color:{colour[lv]}">{lv}</b>: {e(txt)}</li>' for lv, txt in trust_notes(s, res.px_nm)) + "</ul>")
    parts.append(f'<h2>Overview</h2><p><small>Trace colour: apparent thickness from blue (thin) to red (thick). '
                 f'Dashed grey: traced but not measured. Circles: flagged sites.</small></p>'
                 f'<img class="ov" src="data:image/png;base64,{_png_b64(overview(image, res))}">')
    parts.append("<h2>Flagged sites</h2><table><tr><th>Pattern</th><th>Sites</th><th>Accepted / rejected in review</th></tr>")
    for kind in FLAG_KINDS:
        fl = [f for f in res.flags if f.kind == kind]
        if fl:
            acc = sum(1 for f in fl if reviewed.get(f.id) == "accepted")
            rej = sum(1 for f in fl if reviewed.get(f.id) == "rejected")
            parts.append(f"<tr><td>{e(FLAG_LABEL[kind])}</td><td>{len(fl)}</td><td>{acc} / {rej}</td></tr>")
    parts.append("</table><p><small>" + e(EXPERIMENTAL_NOTE) + "</small></p><p>")
    shown = [f for f in res.flags if f.kind != "uncertain_gap" and reviewed.get(f.id) != "rejected"][:max_thumbs]
    for f in shown:
        parts.append(f'<div class="thumb"><img src="data:image/png;base64,{_png_b64(flag_thumbnail(image, res, f))}">'
                     f'<br><b>{e(FLAG_LABEL[f.kind])}</b> #{f.id} · {e(f.confidence)} confidence<br>{e(f.note)}</div>')
    parts.append("</p>")
    if volume is not None:
        v = volume.summary
        tilt_rows = ""
        if res.params.show_tilt_correction:
            tilt_rows = (f"<tr><th>Thickness, tilt-corrected (experimental)</th><td>{_fmt(v['thickness_corrected_median_nm'], ' nm')}</td></tr>"
                         f"<tr><th>Median tilt against the cutting direction (experimental)</th><td>{_fmt(v['tilt_median_deg'], '°')}</td></tr>")
        parts.append(f"<h2>Stack ({v['n_slices']} slices, {_fmt(v['z_spacing_nm'], ' nm')} apart)</h2><table>"
                     f"<tr><th>Apparent thickness, median over all slices</th><td>{_fmt(v['thickness_apparent_median_nm'], ' nm')}</td></tr>" + tilt_rows +
                     f"<tr><th>Membrane area</th><td>{_fmt(v['membrane_area_um2'], ' µm²', 2)}</td></tr>"
                     f"<tr><th>Unresolved stretches seen in one slice only / in two or more / confirmed as gaps</th><td>{v['n_gaps_single_slice']} / {v['n_gaps_persistent']} / {v['n_gaps_confirmed']}</td></tr>"
                     f"<tr><th>Share of all points with a measured thickness</th><td>{_fmt(v['measured_fraction_pct'], ' %')}</td></tr></table>")
    if discovery is not None and discovery.n_clusters:
        parts.append(f"<h2>Groups found without supervision</h2><p>{e(discovery.note)}</p><table><tr><th>Group</th><th>Windows</th><th>Median thickness</th><th>Compared with the rest</th></tr>")
        for c in discovery.clusters:
            parts.append(f"<tr><td>{c['id'] + 1}</td><td>{c['n']} ({c['share_pct']:.0f} %)</td><td>{c['thickness_median_nm']:.0f} nm</td><td>{e(c['description'])}</td></tr>")
        parts.append("</table>")
    if papers:
        parts.append("<h2>Literature saved during review</h2><p><small>Found with the Valency paper search. These are "
                     "the papers the search returned; whether they apply to this tissue is for the reader to judge.</small></p><ol>")
        for p in papers:
            link = f' <a href="{e(p.link())}">{e(p.link())}</a>' if p.link() else ""
            parts.append(f"<li>{e(p.cite())}{link}<br><small>found by: {e(p.found_by)}</small></li>")
        parts.append("</ol>")
    parts.append("<h2>What each flag means</h2><table><tr><th>Flag</th><th>What it is</th><th>Could also be</th></tr>" + "".join(
        f"<tr><td>{e(FLAG_LABEL[k])}</td><td>{e(FLAG_EXPLAIN[k][0])}</td><td>{e(FLAG_EXPLAIN[k][2])}</td></tr>"
        for k in FLAG_KINDS if any(f.kind == k for f in res.flags)) + "</table>")
    parts.append("<h2>How to read this</h2><ul>" + "".join(f"<li>{e(c)}</li>" for c in findings(res)["caveats"]) + "</ul></body></html>")
    return "".join(parts)


def export_all(folder: str, image: np.ndarray, res: ImageResult, discovery=None, volume=None,
               reviewed: dict | None = None, band_mask: np.ndarray | None = None, papers=None,
               reviewed_all: dict | None = None) -> dict:
    """``reviewed``: verdicts for the flags of ``res`` by flag id. ``reviewed_all``: verdicts by (slice, flag id),
    used for the flag table of a stack."""
    os.makedirs(folder, exist_ok=True)
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in res.name) or "image"
    out = {}
    sites = volume.sites if volume is not None else res.sites
    if volume is not None and not res.params.show_tilt_correction:
        sites = sites.drop(columns=[c for c in ("tilt_deg", "thickness_corrected_nm") if c in sites.columns])
    flags = volume.flags if volume is not None else res.flags
    out["sites"] = os.path.join(folder, f"{stem}_sites.csv")
    sites.to_csv(out["sites"], index=False)
    fl = pd.DataFrame([dict(f.to_dict(), review=((reviewed_all or {}).get((f.slice, f.id), "") if volume is not None
                                                  else (reviewed or {}).get(f.id, ""))) for f in flags])
    out["flags"] = os.path.join(folder, f"{stem}_flags.csv")
    fl.to_csv(out["flags"], index=False)
    out["findings"] = os.path.join(folder, f"{stem}_findings.json")
    with open(out["findings"], "w") as f:
        fd = findings(res, discovery, volume, reviewed, papers)
        if res.ribbons:
            seg = refined_mask(res)
            fd["segmentation"] = _clean(segmentation_stats(seg, res.px_nm))
            from PIL import Image
            out["segmentation"] = os.path.join(folder, f"{stem}_segmentation.png")
            Image.fromarray(seg).save(out["segmentation"])
            out["overlay"] = os.path.join(folder, f"{stem}_overlay.png")
            overview(image, res, width=min(image.shape[1], 2048)).save(out["overlay"])
        if band_mask is not None:
            from PIL import Image
            out["band"] = os.path.join(folder, f"{stem}_band.png")
            Image.fromarray((band_mask > 0).astype(np.uint8) * 255).save(out["band"])
        json.dump(fd, f, indent=1)
    if discovery is not None and len(discovery.windows):
        out["windows"] = os.path.join(folder, f"{stem}_pattern_windows.csv")
        discovery.windows.to_csv(out["windows"], index=False)
    from .pdf import pdf_report
    out["pdf"] = os.path.join(folder, f"{stem}_report.pdf")
    pdf_report(out["pdf"], image, res, discovery, volume, reviewed, papers)
    out["report"] = os.path.join(folder, f"{stem}_report.html")
    with open(out["report"], "w") as f:
        f.write(html_report(image, res, discovery, volume, reviewed, papers=papers))
    return out
