"""Multi-hop PSPP and experimental-protocol query engine over the Materials Tetrahedron KG."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re

from .llm_client import ClaudeClient, extract_json_from_text

TOKEN_RE = re.compile(r"[a-z0-9γδσ]+", re.IGNORECASE)
STOPWORDS = {
    "the", "and", "for", "with", "how", "what", "why", "does", "perform", "experiment",
    "observe", "certain", "property", "structure", "phenomenon", "material", "alloy",
    "superalloy", "from", "that", "this", "which", "into", "between", "about", "what",
    "when", "where", "should", "used", "explain", "compare", "different", "reported",
    "corpus", "exact", "their", "these", "those", "does", "than", "only", "across",
}

TAXONOMY_RELATIONS = {"is_variant_of", "processed_by"}


def _tokens(text: str) -> set[str]:
    norm = (text or "").lower().replace("γ′", "gamma_prime").replace("γ'", "gamma_prime")
    norm = norm.replace("γ″", "gamma_double_prime").replace("γ\"", "gamma_double_prime")
    norm = norm.replace("δ", "delta").replace("σ3′", "sigma3_prime").replace("σ3", "sigma3")
    norm = norm.replace("™", "").replace("®", "")
    return {t for t in TOKEN_RE.findall(norm) if len(t) > 1 and t not in STOPWORDS}


def _edge_text_blob(edge: dict, node_map: dict[str, dict]) -> str:
    s_node = node_map.get(edge["source"], {})
    t_node = node_map.get(edge["target"], {})
    parts = [
        s_node.get("label", ""),
        " ".join(s_node.get("aliases", [])),
        json.dumps(s_node.get("attributes", {}), ensure_ascii=False),
        edge.get("label", edge.get("relation", "")),
        t_node.get("label", ""),
        " ".join(t_node.get("aliases", [])),
        json.dumps(t_node.get("attributes", {}), ensure_ascii=False),
        edge.get("direction_effect", ""),
        json.dumps(edge.get("quantitative_context", {}), ensure_ascii=False),
    ]
    for p in edge.get("provenance", [])[:3]:
        parts.append(p.get("question", ""))
        parts.append(p.get("answer", "")[:500])
    return " ".join(parts)


def _build_idf_map(edges: list[dict], node_map: dict[str, dict]) -> tuple[dict[str, float], list[set[str]]]:
    df: Counter[str] = Counter()
    edge_toks: list[set[str]] = []
    for e in edges:
        toks = _tokens(_edge_text_blob(e, node_map))
        edge_toks.append(toks)
        for t in toks:
            df[t] += 1
    n_edges = len(edges)
    idf = {t: math.log((n_edges + 1.0) / (cnt + 1.0)) + 1.0 for t, cnt in df.items()}
    return idf, edge_toks


def _build_multihop_chains(top_edges: list[dict], node_map: dict[str, dict], limit: int = 15) -> list[dict]:
    """Stitch directed 2-hop and 3-hop PSPP chains (A -> B -> C) across top retrieved edges."""
    out_by_src: dict[str, list[dict]] = {}
    for e in top_edges:
        if e.get("relation") in TAXONOMY_RELATIONS:
            continue
        out_by_src.setdefault(e["source"], []).append(e)

    chains: list[dict] = []
    seen_sigs: set[tuple[str, str, str]] = set()
    for e1 in top_edges:
        if e1.get("relation") in TAXONOMY_RELATIONS:
            continue
        mid = e1["target"]
        for e2 in out_by_src.get(mid, []):
            if e2["target"] == e1["source"]:
                continue
            sig = (e1["source"], mid, e2["target"])
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            n1 = node_map.get(e1["source"], {})
            n2 = node_map.get(mid, {})
            n3 = node_map.get(e2["target"], {})
            p1 = {p.get("paper_id", "") for p in e1.get("provenance", [])}
            p2 = {p.get("paper_id", "") for p in e2.get("provenance", [])}
            shared_papers = sorted((p1 & p2) - {""})
            chains.append(
                {
                    "chain": (
                        f"[{n1.get('type','')}] {n1.get('label', e1['source'])} "
                        f"--({e1['relation']})--> [{n2.get('type','')}] {n2.get('label', mid)} "
                        f"--({e2['relation']})--> [{n3.get('type','')}] {n3.get('label', e2['target'])}"
                    ),
                    "shared_papers": shared_papers,
                    "quantitative_context": {
                        **(e1.get("quantitative_context") or {}),
                        **(e2.get("quantitative_context") or {}),
                    },
                }
            )
            if len(chains) >= limit:
                return chains
    return chains


def query_kg(
    kg: dict,
    question: str,
    mode: str = "transfer",
    target_material: str | None = None,
    client: ClaudeClient | None = None,
    max_hops: int = 2,
    target_words: int | None = None,
) -> dict:
    """Query the KG using IDF-weighted edge retrieval and paper-coherent multi-hop expansion."""
    nodes = kg.get("nodes", [])
    edges = kg.get("edges", [])
    node_map = {n["id"]: n for n in nodes}

    # Check material presence if explicitly provided
    material_nodes = [n for n in nodes if n.get("type") == "Material"]
    matched_materials: list[dict] = []
    if target_material:
        tm_l = target_material.lower().replace("™", "").replace("®", "")
        tm_toks = _tokens(target_material)
        for mn in material_nodes:
            names = [mn["label"].lower()] + [a.lower() for a in mn.get("aliases", [])]
            base_alloy = str((mn.get("attributes") or {}).get("base_alloy") or "").lower()
            if base_alloy:
                names.append(base_alloy)
            names = [nm.replace("™", "").replace("®", "") for nm in names]
            if any(tm_l in nm or nm in tm_l for nm in names if nm):
                matched_materials.append(mn)
            elif tm_toks and tm_toks.issubset(_tokens(" ".join(names))):
                matched_materials.append(mn)

        if not matched_materials and mode == "strict":
            abstain_res: dict = {
                "question": question,
                "mode": mode,
                "material_in_graph": False,
                "abstained": True,
                "message": f"Material '{target_material}' is not present in the knowledge graph (strict mode).",
                "matched_nodes": [],
                "processing_protocols": [],
                "characterization_protocols": [],
                "multihop_chains": [],
                "evidence_pack": [],
                "paths": [],
            }
            if client is not None:
                raw_abs = client.complete_text(
                    system_prompt=(
                        "You are a materials science experimentalist. The requested material is NOT in the "
                        "Knowledge Graph. First explicitly state that the corpus/KG contains no data for this "
                        "material (strict abstention, never invent corpus citations or corpus numbers). Then, "
                        "under a clearly labeled section '[General Context — Not from KG]', provide brief, "
                        "helpful metallurgical and characterization guidance framed as general principles."
                    ),
                    user_prompt=f"Target Material (absent from KG): {target_material}\nQuestion: {question}",
                    max_tokens=1600,
                    task_name="kg_strict_abstain",
                )
                abstain_res["synthesized_answer"] = {
                    "answer": raw_abs,
                    "in_graph": False,
                    "recommended_processing": [],
                    "recommended_characterization": [],
                }
            return abstain_res

    q_toks = _tokens(question)
    mat_toks = _tokens(target_material or "")
    idf, edge_toks = _build_idf_map(edges, node_map)

    # 1. IDF-weighted scoring over all scientific edges
    scored_edges: list[tuple[float, int, dict]] = []
    for idx, e in enumerate(edges):
        if e.get("relation") in TAXONOMY_RELATIONS:
            continue
        etoks = edge_toks[idx]
        overlap_q = q_toks & etoks
        if not overlap_q and not (mat_toks & etoks):
            continue
        score = sum(idf.get(t, 1.0) for t in overlap_q)
        if mat_toks:
            score += 4.0 * sum(idf.get(t, 1.0) for t in (mat_toks & etoks))
        # Small tie-breaker for node-label hits & support count
        s_lbl_toks = _tokens(node_map.get(e["source"], {}).get("label", ""))
        t_lbl_toks = _tokens(node_map.get(e["target"], {}).get("label", ""))
        score += 1.5 * len(q_toks & (s_lbl_toks | t_lbl_toks))
        score += min(e.get("support_count", 1), 5) * 0.15
        scored_edges.append((score, idx, e))

    scored_edges.sort(key=lambda x: x[0], reverse=True)
    top_direct = scored_edges[:20]

    # Identify top-3 coherent papers from the top direct hits
    paper_scores: Counter[str] = Counter()
    for sc, _idx, e in top_direct[:12]:
        for p in e.get("provenance", []):
            pid = p.get("paper_id", "")
            if pid:
                paper_scores[pid] += sc
    top_papers = {pid for pid, _ in paper_scores.most_common(3)}

    # 2. Paper-coherent 1-hop expansion around endpoints of top-15 direct edges
    endpoint_ids: set[str] = set()
    for _sc, _idx, e in top_direct[:15]:
        endpoint_ids.add(e["source"])
        endpoint_ids.add(e["target"])
    for mn in matched_materials[:4]:
        endpoint_ids.add(mn["id"])

    selected_map: dict[tuple[str, str, str], tuple[float, dict]] = {}
    for sc, _idx, e in top_direct:
        selected_map[(e["source"], e["target"], e["relation"])] = (sc, e)

    if max_hops >= 2 and endpoint_ids:
        for idx, e in enumerate(edges):
            if e.get("relation") in TAXONOMY_RELATIONS:
                continue
            if e["source"] not in endpoint_ids and e["target"] not in endpoint_ids:
                continue
            ekey = (e["source"], e["target"], e["relation"])
            if ekey in selected_map:
                continue
            e_papers = {p.get("paper_id", "") for p in e.get("provenance", [])}
            s_type = node_map.get(e["source"], {}).get("type", "")
            t_type = node_map.get(e["target"], {}).get("type", "")
            in_top_paper = bool(e_papers & top_papers)
            etoks = edge_toks[idx]
            has_q_overlap = bool(q_toks & etoks)
            is_protocol_edge = s_type in ("Processing", "Characterization") or t_type in ("Processing", "Characterization")

            if in_top_paper or (has_q_overlap and is_protocol_edge):
                base_sc = sum(idf.get(t, 1.0) for t in (q_toks & etoks))
                if in_top_paper:
                    base_sc += 2.5
                if is_protocol_edge:
                    base_sc += 1.0
                selected_map[ekey] = (base_sc, e)

    ranked_selected = sorted(selected_map.values(), key=lambda x: x[0], reverse=True)
    top_edges = [e for _sc, e in ranked_selected[:30]]

    # 3. Collect seed nodes, protocols, chains, and deduplicated evidence pack
    visited_nodes: set[str] = set()
    for e in top_edges:
        visited_nodes.add(e["source"])
        visited_nodes.add(e["target"])
    for mn in matched_materials[:4]:
        visited_nodes.add(mn["id"])

    processing_protocols = [
        {
            "label": node_map[nid]["label"],
            "attributes": node_map[nid].get("attributes", {}),
            "papers": node_map[nid].get("papers", []),
        }
        for nid in visited_nodes
        if nid in node_map and node_map[nid]["type"] == "Processing"
    ][:15]

    characterization_protocols = [
        {
            "label": node_map[nid]["label"],
            "attributes": node_map[nid].get("attributes", {}),
            "papers": node_map[nid].get("papers", []),
        }
        for nid in visited_nodes
        if nid in node_map and node_map[nid]["type"] == "Characterization"
    ][:15]

    multihop_chains = _build_multihop_chains(top_edges, node_map, limit=15)

    # Deduplicated high-signal evidence pack (sorted by provenance overlap with question)
    seen_answers: set[str] = set()
    prov_candidates: list[tuple[float, dict]] = []
    for sc, e in ranked_selected[:30]:
        for p in e.get("provenance", []):
            ans = (p.get("answer") or "").strip()
            if not ans:
                continue
            sig = f"{p.get('paper_id', '')}::{ans[:100]}"
            if sig in seen_answers:
                continue
            seen_answers.add(sig)
            p_toks = _tokens(f"{p.get('question', '')} {ans}")
            psc = sc + sum(idf.get(t, 1.0) for t in (q_toks & p_toks))
            prov_candidates.append(
                (
                    psc,
                    {
                        "paper_id": p.get("paper_id", ""),
                        "figure_label": p.get("figure_label", ""),
                        "evidence_sections": p.get("evidence_sections", []),
                        "question": p.get("question", ""),
                        "answer": ans,
                    },
                )
            )
    prov_candidates.sort(key=lambda x: x[0], reverse=True)
    evidence_pack = [p for _sc, p in prov_candidates[:10]]

    formatted_paths = []
    for e in top_edges:
        s_node = node_map.get(e["source"], {})
        t_node = node_map.get(e["target"], {})
        provs = e.get("provenance", [])
        formatted_paths.append(
            {
                "source": s_node.get("label", e["source"]),
                "source_type": s_node.get("type", ""),
                "relation": e["relation"],
                "target": t_node.get("label", e["target"]),
                "target_type": t_node.get("type", ""),
                "direction_effect": e.get("direction_effect", ""),
                "quantitative_context": e.get("quantitative_context", {}),
                "papers": sorted({p.get("paper_id", "") for p in provs if p.get("paper_id")}),
                "figures": sorted({p.get("figure_label", "") for p in provs if p.get("figure_label")}),
            }
        )

    matched_nodes_summary = []
    for nid in list(visited_nodes)[:12]:
        if nid in node_map:
            nd = node_map[nid]
            matched_nodes_summary.append({"id": nd["id"], "label": nd["label"], "type": nd["type"]})

    material_in_graph = True if not target_material else bool(matched_materials)
    disclosure = ""
    if target_material and not material_in_graph:
        disclosure = (
            f"Note: '{target_material}' is not directly present in the KG. "
            f"Showing analogous protocols and PSPP paths from related superalloys in the graph."
        )

    compact_context = {
        "disclosure": disclosure or "Target material/topic is in the KG.",
        "processing_protocols": processing_protocols[:10],
        "characterization_protocols": characterization_protocols[:10],
        "multihop_chains": multihop_chains[:12],
        "evidence_pack": evidence_pack,
        "paths": formatted_paths[:20],
    }
    ctx_json = json.dumps(compact_context, indent=2, ensure_ascii=False)

    result = {
        "question": question,
        "mode": mode,
        "material_in_graph": material_in_graph,
        "abstained": False,
        "disclosure": disclosure,
        "matched_nodes": matched_nodes_summary,
        "processing_protocols": processing_protocols,
        "characterization_protocols": characterization_protocols,
        "multihop_chains": multihop_chains,
        "evidence_pack": evidence_pack,
        "paths": formatted_paths,
        "context_stats": {
            "kg_context_chars": len(ctx_json),
            "est_kg_context_tokens": max(1, len(ctx_json) // 4),
        },
    }

    if client is not None:
        len_rule = (
            f"5. Keep the `answer` field concise and tightly focused at roughly {target_words} words "
            f"(~{max(100, target_words - 30)}–{target_words + 30} words) to match baseline answer length.\n"
            if target_words
            else ""
        )
        raw_synth = client.complete_text(
            system_prompt=(
                "You are a senior metallurgy and microscopy expert answering a technical question using a "
                "Materials Tetrahedron Knowledge Graph (KG).\n"
                "Rules:\n"
                "1. Ground every corpus claim, numeric value (temperatures, durations, cooling rates, misfits, "
                "dimensions, cycles), processing step, and characterization setup in the retrieved KG paths, "
                "multihop_chains, and evidence_pack, citing `(paper_id, Fig. X)` inline.\n"
                "2. Build an explicit multi-hop causal chain (Processing -> Structure -> Mechanism -> Property/Performance) "
                "and give concrete, actionable experimental & characterization parameters from the KG.\n"
                "3. If Disclosure notes an unseen alloy OR if a specific sub-detail is missing from the KG, state "
                "transparently what is NOT in the KG, then provide clearly labeled `[General Context — Not from KG]` "
                "guidance so the answer stays both strictly honest and experimentally actionable.\n"
                "4. Return raw JSON ONLY (no markdown fences) with keys: answer, in_graph, "
                "recommended_processing (list of strings), recommended_characterization (list of strings).\n"
                + len_rule
            ),
            user_prompt=(
                f"Question: {question}\n"
                f"Retrieved KG Context (complete, untruncated):\n{ctx_json}"
            ),
            max_tokens=4096,
            temperature=0.0,
            task_name="kg_query_synth",
        )
        try:
            synth = extract_json_from_text(raw_synth)
        except Exception:
            synth = {
                "answer": raw_synth,
                "in_graph": material_in_graph,
                "recommended_processing": [],
                "recommended_characterization": [],
            }
        result["synthesized_answer"] = synth

    return result


def load_kg(kg_json_path: Path) -> dict:
    return json.loads(Path(kg_json_path).read_text(encoding="utf-8"))
