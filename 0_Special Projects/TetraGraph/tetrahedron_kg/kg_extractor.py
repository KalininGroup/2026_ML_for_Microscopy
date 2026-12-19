"""Two-pass GraphReasoning-inspired Materials Tetrahedron KG triplet extractor."""

from __future__ import annotations

import json

from .llm_client import ClaudeClient

NODE_TYPES = (
    "Material",
    "Processing",
    "Structure",
    "Property",
    "Performance",
    "Characterization",
    "Mechanism",
)

NODE_TYPE_SET = set(NODE_TYPES)

KG_EXTRACT_SYSTEM_PROMPT = f"""You are a materials science ontology engineer building a Materials Tetrahedron Knowledge Graph from grounded question-answer pairs on superalloy microscopy papers.

Allowed node types (use ONLY these exact strings):
{", ".join(NODE_TYPES)}

Extract 3 to 8 high-signal, directed triplets capturing:
- Material --(undergoes)--> Processing (include temperatures, times, cooling rates, pressure in node_attrs)
- Processing --(produces / controls / alters)--> Structure (include size, morphology, misfit, vol% in node_attrs)
- Structure --(governed_by / driven_by)--> Mechanism
- Structure --(controls / enhances / degrades)--> Property (include numeric values & units in node_attrs)
- Property --(determines)--> Performance
- Characterization --(observes / quantifies / proves)--> Structure or Property (include technique, zone axis, mode in node_attrs)

Return JSON ONLY in this exact format:
{{
  "triplets": [
    {{
      "node_1": "concise canonical concept name",
      "node_1_type": "one of the 7 allowed types",
      "node_1_attrs": {{"optional_quantitative_key": {{"value": 1100, "unit": "°C"}}}},
      "edge": "concise_directed_verb_phrase",
      "node_2": "concise canonical concept name",
      "node_2_type": "one of the 7 allowed types",
      "node_2_attrs": {{}},
      "direction_effect": "e.g. increases / promotes discrete morphology / reduces",
      "quantitative_context": {{"optional_condition": "value with unit"}}
    }}
  ]
}}"""

KG_REFINE_SYSTEM_PROMPT = f"""You are a materials science ontology normalizer.
Refine the provided triplets so that:
1. Node names use standard, concise materials science labels (e.g., "γ′ precipitate", "M6C carbide", "Σ3 twin boundary", "EBSD-KAM").
2. Every node_1_type and node_2_type is strictly one of: {", ".join(NODE_TYPES)}.
3. Quantitative parameters (temperatures, cooling rates, durations, lattice misfits, grain/precipitate sizes, hardness/stress values) are preserved in node_1_attrs, node_2_attrs, or quantitative_context.
4. Vague, redundant, or unsupported triplets are removed.
Return JSON ONLY in the same {{"triplets": [...]}} format."""


def _sanitize_triplet(raw: dict) -> dict | None:
    if not isinstance(raw, dict):
        return None
    n1 = str(raw.get("node_1") or "").strip()
    n2 = str(raw.get("node_2") or "").strip()
    edge = str(raw.get("edge") or "").strip()
    t1 = str(raw.get("node_1_type") or "Structure").strip()
    t2 = str(raw.get("node_2_type") or "Structure").strip()
    if not n1 or not n2 or not edge:
        return None
    if t1 not in NODE_TYPE_SET:
        t1 = "Structure"
    if t2 not in NODE_TYPE_SET:
        t2 = "Structure"
    return {
        "node_1": n1,
        "node_1_type": t1,
        "node_1_attrs": raw.get("node_1_attrs") if isinstance(raw.get("node_1_attrs"), dict) else {},
        "edge": edge,
        "node_2": n2,
        "node_2_type": t2,
        "node_2_attrs": raw.get("node_2_attrs") if isinstance(raw.get("node_2_attrs"), dict) else {},
        "direction_effect": str(raw.get("direction_effect") or "").strip(),
        "quantitative_context": (
            raw.get("quantitative_context") if isinstance(raw.get("quantitative_context"), dict) else {}
        ),
    }


def extract_triplets_from_qa(
    paper_meta: dict,
    figure: dict,
    question: str,
    qa_result: dict,
    client: ClaudeClient,
    question_source: str = "auto",
    refine: bool = True,
) -> list[dict]:
    """Extract and optionally refine Materials Tetrahedron triplets from a grounded QA pair."""
    if not qa_result.get("answerable") or not qa_result.get("answer"):
        return []

    context = (
        f"Paper: {paper_meta.get('title', '')} ({paper_meta.get('paper_id', '')})\n"
        f"Figure: {figure.get('label', figure.get('id', ''))}\n"
        f"Figure Caption: {figure.get('caption_text', '')[:600]}\n"
        f"Question: {question}\n"
        f"Grounded Answer: {qa_result.get('answer', '')}\n"
        f"Experimental Protocol Details: {json.dumps(qa_result.get('experimental_protocol_details', {}), ensure_ascii=False)}\n"
        f"Evidence Sections: {', '.join(qa_result.get('evidence_sections', []))}"
    )

    pass1 = client.complete_json(
        system_prompt=KG_EXTRACT_SYSTEM_PROMPT,
        user_prompt=f"Context:\n{context}\n\nExtract typed Materials Tetrahedron triplets as JSON.",
        max_tokens=4096,
        temperature=0.0,
        task_name="kg_extract",
    )
    raw_triplets = pass1.get("triplets", []) if isinstance(pass1, dict) else (pass1 if isinstance(pass1, list) else [])

    if refine and raw_triplets:
        pass2 = client.complete_json(
            system_prompt=KG_REFINE_SYSTEM_PROMPT,
            user_prompt=(
                f"Source Context:\n{context}\n\n"
                f"Initial Triplets:\n{json.dumps({'triplets': raw_triplets}, ensure_ascii=False)}\n\n"
                f"Return normalized triplets JSON."
            ),
            max_tokens=4096,
            temperature=0.0,
            task_name="kg_refine",
        )
        if isinstance(pass2, dict) and isinstance(pass2.get("triplets"), list):
            raw_triplets = pass2["triplets"]

    provenance = {
        "paper_id": paper_meta.get("paper_id", ""),
        "doi": paper_meta.get("doi", ""),
        "figure_id": figure.get("id", ""),
        "figure_label": figure.get("label", ""),
        "question_source": question_source,
        "question": question,
        "answer": qa_result.get("answer", ""),
        "evidence_sections": qa_result.get("evidence_sections", []),
        "evidence_quotes": qa_result.get("evidence_quotes", []),
    }

    out: list[dict] = []
    for item in raw_triplets:
        clean = _sanitize_triplet(item)
        if clean:
            clean["provenance"] = provenance
            out.append(clean)
    return out
