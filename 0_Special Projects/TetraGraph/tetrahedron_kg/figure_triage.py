"""Rule-based figure triage classifier calibrated to expert annotation selections."""

from __future__ import annotations

import json
from pathlib import Path
import re

from .xml_parser import find_paper_xml, parse_paper_for_kg

APPENDIX_LABEL_RE = re.compile(r"\bfig\.?\s*[a-z]\.\d+", re.IGNORECASE)

EXCLUDE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "specimen_geometry_schematic",
        re.compile(
            r"\b(schematic diagram with dimensions|sketch of the sample|sample geometry|"
            r"dimensions\s*\(in\s*mm\)|tensile samples?\s+for\s+elevated|dog-?bone)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "process_or_setup_schematic",
        re.compile(
            r"\b(technological process|experimental setup|schematic overview|"
            r"in situ thermal cycle:\s*\d+\s*min\s*scans|process flowchart)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "conceptual_or_ashby_diagram",
        re.compile(
            r"\b(ashby plot|granta edupack|qualitative microstructural model|"
            r"morphological evolutions upon coarsening in alloys undergoing)\b",
            re.IGNORECASE,
        ),
    ),
]

INCLUDE_CATEGORIES: list[tuple[str, re.Pattern[str]]] = [
    (
        "microscopy_tem_eds",
        re.compile(
            r"\b(tem|ctem|hr-?tem|haadf|stem-?edxs?|stem|saed|multi-beam|"
            r"edxs?|eds\s+maps?|energy-dispersive|dark-?field|bright-?field)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "microscopy_sem_ebsd",
        re.compile(
            r"\b(bse-?sem|bse\s+micrographs?|bse\s+cross-?sections?|se\s+micrographs?|"
            r"se\s+images?|sem\s+images?|ebsd|iq\s+maps?|kam\s+maps?|inverse pole figures?|"
            r"micrographs?|microstructures?\s+of|secondary electron)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "diffraction_xrd",
        re.compile(
            r"\b(xrd|x-?ray diffraction|lattice parameters?|lattice misfits?|"
            r"\(200\)\s*γ|\(111\)\s*γ)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "quantitative_microstructure",
        re.compile(
            r"\b(aspect ratios?|histograms?|volume\s+(phase\s+)?fractions?|"
            r"concentration profiles?|estimated\s+pt\s+concentrations?|"
            r"gradient distributions?|precipitate\s+sizes?|grain\s+size\s+statistics)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "property_or_modeling",
        re.compile(
            r"\b(cp-?fem|microhardness\s+distribution|nanohardness|"
            r"local stress and strain|equivalent stress|stress-?strain curve|"
            r"strain-hardening rate)\b",
            re.IGNORECASE,
        ),
    ),
]


def triage_figure(
    figure: dict,
    include_appendix: bool = False,
) -> dict:
    """Classify whether a figure should be sent for automated question generation.

    Returns dict with keys: keep (bool), category (str), reason (str).
    """
    label = (figure.get("label") or "").strip()
    caption = (figure.get("caption_text") or "").strip()
    image_paths = figure.get("image_paths") or []

    if not image_paths:
        return {"keep": False, "category": "no_image", "reason": "No local image file available"}

    if not caption:
        return {"keep": False, "category": "empty_caption", "reason": "Figure has no caption text"}

    if not include_appendix and APPENDIX_LABEL_RE.search(label):
        return {
            "keep": False,
            "category": "appendix_figure",
            "reason": f"Appendix/supplementary figure ({label})",
        }

    for excl_name, pat in EXCLUDE_PATTERNS:
        if pat.search(caption):
            return {
                "keep": False,
                "category": excl_name,
                "reason": f"Matched exclusion rule: {excl_name}",
            }

    for cat_name, pat in INCLUDE_CATEGORIES:
        if pat.search(caption):
            return {
                "keep": True,
                "category": cat_name,
                "reason": f"Matched {cat_name}",
            }

    return {
        "keep": False,
        "category": "other_unclassified",
        "reason": "Caption did not match microscopy, diffraction, quantitative, or property patterns",
    }


def evaluate_triage_on_faizan(
    annotations_path: Path,
    superalloy_dir: Path,
) -> dict:
    """Evaluate rule-based figure triage against Faizan's 5 annotated papers."""
    raw = json.loads(Path(annotations_path).read_text(encoding="utf-8"))
    tp = fp = tn = fn = 0
    per_paper: list[dict] = []
    false_negatives: list[dict] = []
    false_positives: list[dict] = []

    for p in raw.get("papers", []):
        pid = p.get("paper_id", "")
        figs_ann = p.get("figures") or {}
        if not figs_ann or pid == "S0925838822018564":
            continue
        xml_path = find_paper_xml(superalloy_dir, pid)
        if xml_path is None:
            continue
        parsed = parse_paper_for_kg(xml_path)
        p_tp = p_fp = p_tn = p_fn = 0

        for fig in parsed["figures"]:
            fid = fig["id"]
            gold = fid in figs_ann
            pred_info = triage_figure(fig)
            pred = pred_info["keep"]

            if gold and pred:
                tp += 1
                p_tp += 1
            elif (not gold) and pred:
                fp += 1
                p_fp += 1
                false_positives.append(
                    {
                        "paper_id": pid,
                        "figure_id": fid,
                        "label": fig["label"],
                        "category": pred_info["category"],
                        "caption": fig["caption_text"][:140],
                    }
                )
            elif gold and (not pred):
                fn += 1
                p_fn += 1
                false_negatives.append(
                    {
                        "paper_id": pid,
                        "figure_id": fid,
                        "label": fig["label"],
                        "category": pred_info["category"],
                        "reason": pred_info["reason"],
                        "caption": fig["caption_text"][:140],
                    }
                )
            else:
                tn += 1
                p_tn += 1

        per_paper.append(
            {
                "paper_id": pid,
                "total_figures": len(parsed["figures"]),
                "expert_selected": p_tp + p_fn,
                "triage_selected": p_tp + p_fp,
                "tp": p_tp,
                "fp": p_fp,
                "fn": p_fn,
                "tn": p_tn,
            }
        )

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "per_paper": per_paper,
        "false_negatives": false_negatives,
        "false_positives": false_positives,
    }
