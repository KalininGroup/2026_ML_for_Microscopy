"""Grounded VLM/LLM question answerer using figure image, captions index, and top sections."""

from __future__ import annotations

import re

from .llm_client import ClaudeClient

TOKEN_RE = re.compile(r"[a-z0-9γδσ]+", re.IGNORECASE)

QA_SYSTEM_PROMPT = """You are a rigorous materials science researcher answering a specific technical question about a superalloy paper and its figures.

Rules:
1. Ground your answer strictly in the provided figure image, figure caption, referencing paragraphs, all-figure caption index, and paper sections.
2. Include exact quantitative values, units, temperatures, durations, cooling rates, phases, and characterization conditions whenever stated in the paper.
3. If the paper does NOT contain sufficient evidence to answer the question (or only partially answers it), set "answerable": false (or explain clearly in "missing_info"). NEVER invent measurements or values not in the paper.
4. Return JSON ONLY in this exact format:
{
  "answerable": true,
  "answer": "Concise, quantitative, scientifically rigorous answer.",
  "evidence_quotes": ["short verbatim or near-verbatim evidence phrases from the paper"],
  "evidence_sections": ["section headings used"],
  "experimental_protocol_details": {
    "processing_parameters": ["e.g. solution treatment 1100 C for 4 h, slow cool -5 C/min"],
    "characterization_setup": ["e.g. EBSD-KAM map, STEM-EDXS, CTEM-DF along [001] zone axis"]
  },
  "missing_info": ""
}"""


def _rank_sections(
    sections: list[dict],
    question: str,
    hint: str,
    target_section_ids: set[str],
    max_chars: int = 10000,
) -> list[dict]:
    """Select the most relevant sections for answering a question within a character budget."""
    q_toks = set(TOKEN_RE.findall(f"{question} {hint}".lower()))
    hint_l = (hint or "").lower()

    scored: list[tuple[float, dict]] = []
    for sec in sections:
        text = sec.get("text") or ""
        if not text.strip():
            continue
        heading = sec.get("heading", "")
        sec_toks = set(TOKEN_RE.findall(f"{heading} {text[:2500]}".lower()))
        overlap = len(q_toks & sec_toks)
        bonus = 0.0
        if sec.get("id") in target_section_ids:
            bonus += 5.0
        if sec.get("label") and sec["label"].lower() in hint_l:
            bonus += 8.0
        if any(k in heading.lower() for k in ("discussion", "result", "method", "experimental")):
            bonus += 1.0
        scored.append((overlap + bonus, sec))

    scored.sort(key=lambda x: x[0], reverse=True)
    chosen: list[dict] = []
    used = 0
    for _score, sec in scored:
        snippet = sec["text"][:3200]
        if used + len(snippet) > max_chars and chosen:
            break
        chosen.append({"heading": sec["heading"], "text": snippet})
        used += len(snippet)
    return chosen


def answer_question(
    parsed_paper: dict,
    figure: dict,
    question: str,
    client: ClaudeClient,
    hint: str = "",
) -> dict:
    """Answer a question grounded in the figure image, all figure captions, and top paper sections."""
    all_captions = "\n".join(
        f"- {f['label']}: {f['caption_text'][:280]}"
        for f in parsed_paper.get("figures", [])
        if f.get("caption_text")
    )

    refs_text = "\n\n".join(
        f"[{r['section_heading']}] {r['text']}"
        for r in figure.get("referencing_paragraphs", [])[:5]
    ) or "(No explicit body references to this figure.)"

    top_secs = _rank_sections(
        parsed_paper.get("sections", []),
        question=question,
        hint=hint,
        target_section_ids=set(figure.get("section_ids", [])),
    )
    secs_text = "\n\n".join(f"### {s['heading']}\n{s['text']}" for s in top_secs)

    user_prompt = (
        f"Paper: {parsed_paper['metadata']['title']} (DOI: {parsed_paper['metadata']['doi']})\n"
        f"Abstract:\n{parsed_paper.get('abstract', '')[:1200]}\n\n"
        f"Target Figure: {figure['label']}\n"
        f"Target Figure Caption:\n{figure.get('caption_text', '')}\n\n"
        f"Paragraphs Referencing {figure['label']}:\n{refs_text}\n\n"
        f"All Figure Captions in Paper (for cross-figure context):\n{all_captions}\n\n"
        f"Relevant Paper Sections:\n{secs_text}\n\n"
        f"Question: {question}\n"
        + (f"Annotator Hint: {hint}\n" if hint else "")
        + "\nReturn grounded JSON answer."
    )

    resp = client.complete_json(
        system_prompt=QA_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        image_paths=figure.get("image_paths", []),
        max_tokens=4096,
        temperature=0.0,
        task_name="qa_answer",
    )

    if not isinstance(resp, dict):
        return {
            "answerable": False,
            "answer": "",
            "evidence_quotes": [],
            "evidence_sections": [],
            "experimental_protocol_details": {},
            "missing_info": "Malformed response from model",
        }

    return {
        "answerable": bool(resp.get("answerable", False)),
        "answer": str(resp.get("answer") or "").strip(),
        "evidence_quotes": list(resp.get("evidence_quotes") or []),
        "evidence_sections": list(resp.get("evidence_sections") or []),
        "experimental_protocol_details": resp.get("experimental_protocol_details") or {},
        "missing_info": str(resp.get("missing_info") or "").strip(),
    }
