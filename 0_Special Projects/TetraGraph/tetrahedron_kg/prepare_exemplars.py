"""Clean expert annotations and build the few-shot exemplar bank."""

from __future__ import annotations

import json
from pathlib import Path
import re

from .xml_parser import find_paper_xml, parse_paper_for_kg

PLACEHOLDER_QUESTIONS = {"q1", "q2", "q3"}


def classify_question_archetype(question: str) -> tuple[str, str]:
    """Classify an expert question into one of the 6 observed archetypes and PSPP link."""
    ql = question.lower()

    if any(
        k in ql
        for k in (
            "criterion",
            "leave out",
            "limit its",
            "oriented near",
            "section cuts",
            "told apart",
            "statistically significant",
            "matter for estimating",
            "affect the composition profile measured",
        )
    ):
        return "Method_Critique", "Characterization -> Structure"

    if any(
        k in ql
        for k in (
            "what chemical evidence",
            "what diffraction evidence",
            "backed by a measured",
            "inferred from",
            "what does the kam evidence show",
        )
    ):
        return "Evidence_Verification", "Characterization -> Structure -> Mechanism"

    if any(
        k in ql
        for k in (
            "ductility",
            "strength",
            "stronger",
            "hardness",
            "flow stress",
            "fracture strain",
            "stress/strain localization",
            "slip transmission",
            "thermal expansion",
        )
    ):
        return "Structure->Property", "Structure -> Property"

    if any(
        k in ql
        for k in (
            "habit plane",
            "orientation relationship",
            "lattice misfit",
            "vegard",
            "coherent, semicoherent",
            "mean free path",
            "misorientation",
        )
    ):
        return "Quantitative_Crystallography", "Structure -> Structure"

    if any(
        k in ql
        for k in (
            "why does",
            "why do",
            "why are",
            "driven by",
            "what drives",
            "interface-controlled",
            "where does the difference come from",
            "which two processes control",
        )
    ):
        return "Mechanistic_Why", "Structure -> Mechanism"

    return "Processing->Structure", "Processing -> Structure"


def _normalize_q(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def build_exemplars(
    annotations_path: Path,
    superalloy_dir: Path,
    output_path: Path,
) -> dict:
    """Clean Faizan's expert annotations and join with local XML figure context."""
    raw = json.loads(Path(annotations_path).read_text(encoding="utf-8"))
    exemplars: list[dict] = []
    papers_summary: list[dict] = []

    for paper_rec in raw.get("papers", []):
        paper_id = paper_rec.get("paper_id", "")
        figs_ann = paper_rec.get("figures") or {}
        if not figs_ann:
            continue

        # Filter out placeholder test entries (e.g. Q1/Q2/Q3)
        non_placeholder_figs: dict[str, list[dict]] = {}
        for fid, fval in figs_ann.items():
            valid_pairs = []
            for qa in fval.get("qa_pairs", []):
                q = (qa.get("question") or "").strip()
                h = (qa.get("hint") or "").strip()
                if q and _normalize_q(q) not in PLACEHOLDER_QUESTIONS:
                    valid_pairs.append({"question": q, "hint": h})
            if valid_pairs:
                non_placeholder_figs[fid] = valid_pairs

        if not non_placeholder_figs:
            continue

        xml_path = find_paper_xml(superalloy_dir, paper_id)
        if xml_path is None:
            raise FileNotFoundError(f"Could not find XML for {paper_id} under {superalloy_dir}")
        parsed = parse_paper_for_kg(xml_path)
        fig_map = {f["id"]: f for f in parsed["figures"]}

        # Deduplicate identical questions within the same paper, preferring the figure
        # with more referencing paragraphs (e.g., S0925838824044591 fig0010 over fig0005).
        seen_q_to_best: dict[str, tuple[int, str, dict]] = {}
        ordered_figs = list(non_placeholder_figs.keys())
        for fid in ordered_figs:
            finfo = fig_map.get(fid, {})
            score = len(finfo.get("referencing_paragraphs", []))
            for qa in non_placeholder_figs[fid]:
                qn = _normalize_q(qa["question"])
                prev = seen_q_to_best.get(qn)
                if prev is None or score > prev[0]:
                    seen_q_to_best[qn] = (score, fid, qa)

        kept_by_fig: dict[str, list[dict]] = {fid: [] for fid in ordered_figs}
        for _qn, (_score, best_fid, qa) in seen_q_to_best.items():
            kept_by_fig[best_fid].append(qa)

        paper_q_count = 0
        paper_fig_count = 0
        for fid in ordered_figs:
            qas = kept_by_fig.get(fid, [])
            if not qas:
                continue
            finfo = fig_map.get(fid)
            if not finfo:
                continue
            paper_fig_count += 1
            enriched_qas = []
            for qa in qas:
                archetype, link = classify_question_archetype(qa["question"])
                enriched_qas.append(
                    {
                        "question": qa["question"],
                        "hint": qa["hint"],
                        "archetype": archetype,
                        "tetrahedron_link": link,
                    }
                )
                paper_q_count += 1

            exemplars.append(
                {
                    "paper_id": paper_id,
                    "doi": parsed["metadata"]["doi"],
                    "journal": parsed["metadata"]["journal"],
                    "paper_title": parsed["metadata"]["title"],
                    "annotator": paper_rec.get("annotator") or "Faizan Hijazi",
                    "figure_id": fid,
                    "figure_label": finfo["label"],
                    "caption_text": finfo["caption_text"],
                    "image_paths": finfo["image_paths"],
                    "section_headings": finfo["section_headings"],
                    "referencing_paragraphs": finfo["referencing_paragraphs"],
                    "questions": enriched_qas,
                }
            )

        papers_summary.append(
            {
                "paper_id": paper_id,
                "title": parsed["metadata"]["title"],
                "annotated_figures": paper_fig_count,
                "unique_questions": paper_q_count,
            }
        )

    archetype_counts: dict[str, int] = {}
    for ex in exemplars:
        for q in ex["questions"]:
            archetype_counts[q["archetype"]] = archetype_counts.get(q["archetype"], 0) + 1

    result = {
        "source_annotations": str(annotations_path),
        "paper_count": len(papers_summary),
        "figure_count": len(exemplars),
        "question_count": sum(len(ex["questions"]) for ex in exemplars),
        "archetype_counts": archetype_counts,
        "papers": papers_summary,
        "exemplars": exemplars,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result
