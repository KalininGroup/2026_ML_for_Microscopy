"""Automated expert-style Materials Tetrahedron question generator using few-shot exemplars."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import re

from .figure_triage import triage_figure
from .llm_client import ClaudeClient

TOKEN_RE = re.compile(r"[a-z0-9γδσ]+", re.IGNORECASE)
STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "have", "has", "been", "into", "after", "during", "between", "showing",
    "shown", "figure", "fig", "sample", "samples", "different", "under", "about",
}

QUESTION_GEN_SYSTEM_PROMPT = """You are a senior metallurgy and microscopy domain expert creating benchmark questions to build a Materials Tetrahedron Knowledge Graph (Material -> Processing -> Structure -> Mechanism -> Property -> Performance, verified by Characterization).

Given a figure image, its caption, and the paper paragraphs referencing it, generate 1 to 3 high-value, technical questions in the exact style of the provided expert exemplars.

Rules:
1. Prefer compound multi-hop questions that link an observable microstructural/diffraction/property feature to its processing cause, physical mechanism, or property consequence (e.g. "How does X control Y, and why does that matter for Z?").
2. Cover diverse archetypes from:
   - Processing->Structure
   - Mechanistic_Why
   - Structure->Property
   - Quantitative_Crystallography
   - Evidence_Verification
   - Method_Critique
3. Be specific to the alloy, phases, heat treatments, and characterization techniques in this figure/paper. Never ask generic questions like "What does Fig. 1 show?".
4. Return JSON ONLY in this exact format:
{
  "questions": [
    {
      "question": "Specific, compound technical question?",
      "archetype": "one of the 6 archetypes above",
      "tetrahedron_link": "e.g. Processing -> Structure -> Property",
      "rationale": "brief 1-sentence justification",
      "answer_hint": "where in the paper/figure the answer is located"
    }
  ]
}"""


def _tokens(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall((text or "").lower()) if len(t) > 2 and t not in STOPWORDS}


def select_exemplars(
    target_figure: dict,
    exemplars: list[dict],
    k: int = 4,
    exclude_paper_id: str | None = None,
) -> list[dict]:
    """Select k topically relevant and archetype-diverse expert exemplars."""
    ref_text = " ".join(r.get("text", "") for r in target_figure.get("referencing_paragraphs", [])[:2])
    target_toks = _tokens(f"{target_figure.get('caption_text', '')} {ref_text}")

    scored: list[tuple[float, dict]] = []
    for ex in exemplars:
        if exclude_paper_id and ex.get("paper_id") == exclude_paper_id:
            continue
        ex_ref = " ".join(r.get("text", "") for r in ex.get("referencing_paragraphs", [])[:1])
        ex_toks = _tokens(f"{ex.get('caption_text', '')} {ex_ref}")
        inter = len(target_toks & ex_toks)
        denom = (len(target_toks) + len(ex_toks)) or 1
        sim = (2.0 * inter) / denom
        scored.append((sim, ex))

    scored.sort(key=lambda x: x[0], reverse=True)

    selected: list[dict] = []
    seen_archetypes: set[str] = set()
    # First pass: maximize archetype diversity among top candidates
    for _sim, ex in scored:
        ex_archs = {q.get("archetype", "") for q in ex.get("questions", [])}
        if not (ex_archs & seen_archetypes) or len(selected) == 0:
            selected.append(ex)
            seen_archetypes.update(ex_archs)
            if len(selected) >= k:
                return selected

    # Second pass: fill remaining slots by pure similarity
    selected_ids = {(e["paper_id"], e["figure_id"]) for e in selected}
    for _sim, ex in scored:
        key = (ex["paper_id"], ex["figure_id"])
        if key not in selected_ids:
            selected.append(ex)
            selected_ids.add(key)
            if len(selected) >= k:
                break
    return selected


def _format_exemplars_block(exemplars: list[dict]) -> str:
    blocks: list[str] = []
    for idx, ex in enumerate(exemplars, 1):
        qs = "\n".join(
            f"  - [{q.get('archetype', '')}] {q['question']}"
            for q in ex.get("questions", [])[:3]
        )
        blocks.append(
            f"Exemplar {idx} ({ex.get('figure_label', '')} from {ex.get('paper_id', '')}):\n"
            f"Caption: {ex.get('caption_text', '')[:320]}\n"
            f"Expert Questions:\n{qs}"
        )
    return "\n\n".join(blocks)


def generate_questions_for_paper(
    parsed_paper: dict,
    exemplars: list[dict],
    client: ClaudeClient,
    k_exemplars: int = 4,
    include_all_figures: bool = False,
    exclude_paper_id: str | None = None,
    q_workers: int = 4,
) -> dict:
    """Run rule-based triage + parallel Claude Vision few-shot question generation for a paper."""
    paper_id = parsed_paper["metadata"]["paper_id"]
    paper_title = parsed_paper["metadata"]["title"]
    figures = parsed_paper.get("figures", [])
    figure_outputs: list[dict | None] = [None] * len(figures)
    kept_indices: list[tuple[int, dict, dict]] = []
    warnings: list[str] = []

    for idx, fig in enumerate(figures):
        triage = triage_figure(fig)
        if (not include_all_figures) and (not triage["keep"]):
            figure_outputs[idx] = {
                "figure_id": fig["id"],
                "figure_label": fig["label"],
                "triage": triage,
                "questions": [],
            }
        else:
            kept_indices.append((idx, fig, triage))

    def _run_fig(fig: dict, triage: dict) -> list[dict]:
        chosen_exemplars = select_exemplars(
            fig,
            exemplars,
            k=k_exemplars,
            exclude_paper_id=exclude_paper_id or paper_id,
        )
        refs_snippet = "\n\n".join(
            f"[{r['section_heading']}] {r['text'][:700]}"
            for r in fig.get("referencing_paragraphs", [])[:3]
        ) or "(No explicit body cross-references found.)"

        user_prompt = (
            f"Paper Title: {paper_title}\n"
            f"Target Figure: {fig['label']} (category: {triage['category']})\n"
            f"Figure Caption:\n{fig['caption_text']}\n\n"
            f"Referencing Paragraphs:\n{refs_snippet}\n\n"
            f"--- Expert Exemplars (match this depth and style) ---\n"
            f"{_format_exemplars_block(chosen_exemplars)}\n\n"
            f"Generate 1 to 3 expert-style questions for {fig['label']} as JSON."
        )

        resp = client.complete_json(
            system_prompt=QUESTION_GEN_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            image_paths=fig.get("image_paths", []),
            max_tokens=4096,
            temperature=0.2,
            task_name="question_gen",
        )
        return resp.get("questions", []) if isinstance(resp, dict) else []

    raw_by_idx: dict[int, list[dict]] = {}
    if kept_indices:
        with ThreadPoolExecutor(max_workers=max(1, q_workers)) as pool:
            futs = {
                pool.submit(_run_fig, fig, triage): (idx, fig, triage)
                for idx, fig, triage in kept_indices
            }
            for fut in as_completed(futs):
                idx, fig, triage = futs[fut]
                try:
                    raw_by_idx[idx] = fut.result()
                except Exception as exc:
                    warnings.append(f"{fig['label']} question_gen: {exc}")
                    raw_by_idx[idx] = []

    seen_qs: set[str] = set()
    for idx, fig, triage in kept_indices:
        cleaned_qs: list[dict] = []
        for q_item in raw_by_idx.get(idx, []):
            if not isinstance(q_item, dict):
                continue
            q_text = re.sub(r"\s+", " ", str(q_item.get("question") or "")).strip()
            q_norm = q_text.lower()
            if len(q_text) < 15 or q_norm in seen_qs:
                continue
            seen_qs.add(q_norm)
            cleaned_qs.append(
                {
                    "question": q_text,
                    "archetype": str(q_item.get("archetype") or "Processing->Structure"),
                    "tetrahedron_link": str(q_item.get("tetrahedron_link") or "Processing -> Structure"),
                    "rationale": str(q_item.get("rationale") or ""),
                    "answer_hint": str(q_item.get("answer_hint") or ""),
                }
            )
        figure_outputs[idx] = {
            "figure_id": fig["id"],
            "figure_label": fig["label"],
            "triage": triage,
            "questions": cleaned_qs,
        }

    final_figures = [f for f in figure_outputs if f is not None]
    return {
        "paper_id": paper_id,
        "title": paper_title,
        "doi": parsed_paper["metadata"]["doi"],
        "total_figures": len(figures),
        "triaged_in_figures": sum(1 for f in final_figures if f["triage"]["keep"] or include_all_figures),
        "generated_question_count": sum(len(f["questions"]) for f in final_figures),
        "warnings": warnings,
        "figures": final_figures,
    }
