"""Leave-One-Paper-Out (LOPO) evaluation of automated question generation vs. expert questions."""

from __future__ import annotations

import json
from pathlib import Path
import re

from .llm_client import ClaudeClient
from .question_generator import generate_questions_for_paper
from .xml_parser import find_paper_xml, parse_paper_for_kg

TOKEN_RE = re.compile(r"[a-z0-9γδσ]+", re.IGNORECASE)
STOPWORDS = {
    "the", "and", "for", "with", "how", "what", "why", "does", "that", "this",
    "from", "are", "was", "were", "into", "between", "about", "which", "they",
}


def _toks(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall((text or "").lower()) if len(t) > 2 and t not in STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def run_lopo_eval(
    exemplars_path: Path,
    superalloy_dir: Path,
    output_path: Path,
    client: ClaudeClient,
    k_exemplars: int = 4,
) -> dict:
    """Hold out 1 of Faizan's 5 papers at a time and evaluate auto-generated vs. expert questions."""
    ex_data = json.loads(Path(exemplars_path).read_text(encoding="utf-8"))
    all_exemplars = ex_data.get("exemplars", [])
    paper_ids = [p["paper_id"] for p in ex_data.get("papers", [])]

    per_paper: list[dict] = []
    all_best_overlaps: list[float] = []
    all_arch_recalls: list[float] = []

    for held_out_pid in paper_ids:
        xml_path = find_paper_xml(superalloy_dir, held_out_pid)
        if xml_path is None:
            continue
        parsed = parse_paper_for_kg(xml_path)
        gen = generate_questions_for_paper(
            parsed_paper=parsed,
            exemplars=all_exemplars,
            client=client,
            k_exemplars=k_exemplars,
            exclude_paper_id=held_out_pid,
        )

        expert_figs = [ex for ex in all_exemplars if ex["paper_id"] == held_out_pid]
        expert_qs = [q for ex in expert_figs for q in ex["questions"]]
        gen_qs = [q for f in gen["figures"] for q in f["questions"]]

        best_overlaps: list[float] = []
        for eq in expert_qs:
            et = _toks(eq["question"])
            best = max((_jaccard(et, _toks(gq["question"])) for gq in gen_qs), default=0.0)
            best_overlaps.append(best)
            all_best_overlaps.append(best)

        expert_archs = {q["archetype"] for q in expert_qs}
        gen_archs = {q["archetype"] for q in gen_qs}
        arch_recall = len(expert_archs & gen_archs) / len(expert_archs) if expert_archs else 0.0
        all_arch_recalls.append(arch_recall)

        per_paper.append(
            {
                "paper_id": held_out_pid,
                "expert_question_count": len(expert_qs),
                "generated_question_count": len(gen_qs),
                "triaged_in_figures": gen["triaged_in_figures"],
                "total_figures": gen["total_figures"],
                "mean_best_token_jaccard": round(
                    sum(best_overlaps) / len(best_overlaps) if best_overlaps else 0.0, 4
                ),
                "expert_archetypes": sorted(expert_archs),
                "generated_archetypes": sorted(gen_archs),
                "archetype_recall": round(arch_recall, 4),
            }
        )

    summary = {
        "papers_evaluated": len(per_paper),
        "mean_best_token_jaccard": round(
            sum(all_best_overlaps) / len(all_best_overlaps) if all_best_overlaps else 0.0, 4
        ),
        "mean_archetype_recall": round(
            sum(all_arch_recalls) / len(all_arch_recalls) if all_arch_recalls else 0.0, 4
        ),
        "per_paper": per_paper,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
