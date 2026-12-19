"""Cycle 7: Valency MCP (https://labs.valency.io/mcp) literature-grounded defect attribution agent."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


VALENCY_MCP_URL = "https://labs.valency.io/mcp"


@dataclass
class ValencyQuerySpec:
    """Structured specification of a single Valency MCP literature tool call."""

    query_id: str
    stage: str              # '7A_material_priors' | '7B_defect_attribution' | '7C_tibb_audit'
    target_uid: str
    tool_name: str          # e.g. 'semantic_search_papers'
    arguments: Dict[str, Any]
    scientific_rationale: str


@dataclass
class PaperEvidence:
    """Verified paper record returned by Valency MCP."""

    paper_id: str
    title: str
    year: Optional[int]
    authors: str
    doi_or_arxiv: str
    abstract_snippet: str
    source_query_id: str
    relevance_score: float = 0.0


@dataclass
class DefectAttributionCard:
    """Evidence-scored scientific attribution for a discovered defect cluster."""

    uid: str
    material: str
    cluster_id: int
    phenotype_prelim: str
    measured_midgap_peaks_v: List[float]
    measured_gap_v: List[float]
    topo_summary: str
    hysteresis_index: float
    candidate_identities: List[Dict[str, Any]] = field(default_factory=list)
    supporting_papers: List[Dict[str, Any]] = field(default_factory=list)
    tibb_and_artifact_notes: List[str] = field(default_factory=list)
    valency_status: str = "PENDING_LIVE_MCP"


# Literature keyword signatures used ONLY to score retrieved real Valency MCP abstracts transparently
DEFECT_FAMILY_SIGNATURES = {
    "Sulfur / Chalcogen Vacancy (V_S / V_Se)": {
        "keywords": ["sulfur vacancy", "chalcogen vacancy", "v_s", "vs defect", "anion vacancy", "unoccupied", "deep level", "in-gap"],
        "expected_topo": ["depression", "flat", "protrusion"],
        "expected_polarity": "unoccupied_or_amphoteric",
    },
    "Oxygen-Passivated Chalcogen Vacancy (O_S / O_Se)": {
        "keywords": ["oxygen", "o_s", "passivat", "oxidation", "ambient", "substitutional oxygen"],
        "expected_topo": ["depression", "flat"],
        "expected_polarity": "shallow_or_band_edge",
    },
    "Transition-Metal Substitutional Impurity (e.g. Re, Nb, Cr, Fe, W)": {
        "keywords": ["substitutional", "rhenium", "niobium", "chromium", "iron", "dopant", "impurity", "donor", "acceptor", "charge halo"],
        "expected_topo": ["protrusion", "flat"],
        "expected_polarity": "donor_or_acceptor_halo",
    },
    "Metal Vacancy / Antisite Complex (V_Mo / Mo_S2 / W_Se2)": {
        "keywords": ["molybdenum vacancy", "antisite", "v_mo", "metal vacancy", "multiple in-gap", "mid-gap states"],
        "expected_topo": ["protrusion", "depression"],
        "expected_polarity": "amphoteric_or_occupied",
    },
    "Surface Adsorbate / Hydrocarbon / Trapped Charge Defect": {
        "keywords": ["adsorbate", "hydrocarbon", "contaminant", "hysteresis", "charge trapping", "insulating", "water meniscus"],
        "expected_topo": ["protrusion"],
        "expected_polarity": "insulating_or_hysteretic",
    },
}


def build_valency_query_manifest(
    classified_df: pd.DataFrame,
    material: str = "MoS2",
    technique: str = "conductive atomic force microscopy",
    top_k: int = 6,
) -> List[ValencyQuerySpec]:
    """Generate structured, observable-driven Valency MCP queries across Stages 7A, 7B, and 7C."""
    queries: List[ValencyQuerySpec] = []

    # Stage 7A: Material-Agnostic Priors (zero hardcoded bandgaps!)
    queries.append(
        ValencyQuerySpec(
            query_id="Q_7A_01",
            stage="7A_material_priors",
            target_uid="MATERIAL_GLOBAL",
            tool_name="semantic_search_papers",
            arguments={
                "query": f"{material} 2D semiconductor bandgap {technique} scanning tunneling spectroscopy defect states",
                "limit": top_k,
            },
            scientific_rationale=f"Retrieve published bandgap, Schottky barrier, and cAFM/STS spectroscopy baselines for {material}.",
        )
    )
    queries.append(
        ValencyQuerySpec(
            query_id="Q_7A_02",
            stage="7A_material_priors",
            target_uid="MATERIAL_GLOBAL",
            tool_name="semantic_search_papers",
            arguments={
                "query": f"{material} atomic point defects vacancy antisite impurity mid-gap electronic states DFT STS",
                "limit": top_k,
            },
            scientific_rationale=f"Retrieve canonical catalog of point and extended defects in {material} with mid-gap energies.",
        )
    )

    # Stage 7B: Observable-Driven Per-Defect Literature Attribution
    for _, row in classified_df.iterrows():
        uid = str(row["uid"])
        topo_pol = str(row.get("topo_polarity", "unknown"))
        mg_v = float(row.get("primary_midgap_v", 0.0))
        n_mg = int(row.get("n_midgap_states", 0))
        hyst = float(row.get("hysteresis_index", 0.0))
        r_elec = float(row.get("r_elec_median_nm", 0.0))
        pheno = str(row.get("phenotype_prelim", ""))

        bias_phrase = (
            f"mid-gap state at {mg_v:+.2f} V {'unoccupied conduction side' if mg_v > 0 else 'occupied valence side'}"
            if n_mg > 0
            else "band edge shift or suppressed conductivity without deep mid-gap peak"
        )
        hyst_phrase = "charge trapping hysteresis" if hyst > 0.25 else "reversible bias spectroscopy"
        q_text = (
            f"{material} {technique} OR STS defect {topo_pol} topography "
            f"{bias_phrase} lateral radius {r_elec:.1f} nm {hyst_phrase}"
        )

        queries.append(
            ValencyQuerySpec(
                query_id=f"Q_7B_{uid.replace(':', '_')}",
                stage="7B_defect_attribution",
                target_uid=uid,
                tool_name="semantic_search_papers",
                arguments={"query": q_text, "limit": top_k},
                scientific_rationale=(
                    f"Match defect {uid} ({pheno}, topo={topo_pol}, primary_midgap={mg_v:+.2f} V, "
                    f"r_elec={r_elec:.2f} nm, hyst={hyst:.2f}) against peer-reviewed {material} literature."
                ),
            )
        )

    # Stage 7C: cAFM Physics & Artifact Self-Audit (TIBB lever arm, charging, ambient effects)
    queries.append(
        ValencyQuerySpec(
            query_id="Q_7C_01",
            stage="7C_tibb_audit",
            target_uid="AUDIT_GLOBAL",
            tool_name="semantic_search_papers",
            arguments={
                "query": f"{material} tip-induced band bending TIBB lever arm conductive AFM STS energy calibration",
                "limit": top_k,
            },
            scientific_rationale="Audit apparent cAFM peak voltages against tip-induced band bending (TIBB) lever-arm scaling.",
        )
    )
    queries.append(
        ValencyQuerySpec(
            query_id="Q_7C_02",
            stage="7C_tibb_audit",
            target_uid="AUDIT_GLOBAL",
            tool_name="semantic_search_papers",
            arguments={
                "query": f"{material} conductive AFM hysteresis charge trapping ambient oxidation tip artifact",
                "limit": top_k,
            },
            scientific_rationale="Identify experimental cAFM artifacts (sweep hysteresis, charge injection, ambient meniscus).",
        )
    )

    return queries


def _extract_papers_from_mcp_result(raw_result: Any, query_id: str) -> List[PaperEvidence]:
    """Normalize heterogeneous MCP tool output payloads into PaperEvidence records."""
    papers: List[PaperEvidence] = []
    payload = raw_result

    # Unwrap MCP CallToolResult content blocks if needed
    if hasattr(raw_result, "content"):
        texts = [getattr(c, "text", "") for c in raw_result.content if getattr(c, "text", None)]
        joined = "\n".join(texts).strip()
        try:
            payload = json.loads(joined)
        except Exception:
            payload = {"raw_text": joined}

    items = []
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        for key in ("papers", "results", "items", "data"):
            if isinstance(payload.get(key), list):
                items = payload[key]
                break
        if not items and "title" in payload:
            items = [payload]

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        pid = str(item.get("paper_id") or item.get("id") or item.get("corpus_id") or f"{query_id}_{idx}")
        title = str(item.get("title") or "Untitled")
        year = item.get("year")
        if year is None:
            for dk in ("published_date", "publication_date", "date", "published"):
                dv = item.get(dk)
                if dv and re.search(r"(19|20)\d{2}", str(dv)):
                    year = int(re.search(r"(19|20)\d{2}", str(dv)).group(0))
                    break
        try:
            year = int(year) if year is not None else None
        except Exception:
            year = None
        authors_raw = item.get("authors", "")
        if isinstance(authors_raw, list):
            authors = ", ".join(
                a.get("name", str(a)) if isinstance(a, dict) else str(a) for a in authors_raw[:4]
            )
        else:
            authors = str(authors_raw)
        doi = str(item.get("doi") or item.get("arxiv_id") or item.get("url") or "")
        abstract = str(item.get("abstract") or item.get("snippet") or item.get("summary") or "")
        papers.append(
            PaperEvidence(
                paper_id=pid,
                title=title,
                year=year,
                authors=authors,
                doi_or_arxiv=doi,
                abstract_snippet=abstract[:600],
                source_query_id=query_id,
                relevance_score=float(item.get("score", item.get("similarity", 0.0)) or 0.0),
            )
        )
    return papers


async def execute_valency_mcp_queries_async(
    queries: List[ValencyQuerySpec],
    mcp_url: str = VALENCY_MCP_URL,
    bearer_token: Optional[str] = None,
    timeout_s: float = 25.0,
) -> Dict[str, Any]:
    """Execute queries live against Valency MCP via Streamable HTTP transport."""
    token = bearer_token or os.environ.get("VALENCY_MCP_TOKEN")
    if not token:
        token_file = Path(__file__).resolve().parents[2] / ".valency_tokens.json"
        if token_file.exists():
            try:
                tok_data = json.loads(token_file.read_text(encoding="utf-8"))
                token = tok_data.get("tokens", {}).get("access_token")
            except Exception:
                token = None
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    audit: Dict[str, Any] = {
        "mcp_url": mcp_url,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "connection_status": "not_attempted",
        "available_tools": [],
        "query_results": [],
    }

    try:
        import httpx2 as httpx
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client
    except Exception as exc:
        audit["connection_status"] = f"sdk_import_error: {exc}"
        return audit

    try:
        async with httpx.AsyncClient(headers=headers, timeout=timeout_s) as http_client:
            async with streamable_http_client(mcp_url, http_client=http_client) as transport:
                read_stream, write_stream = transport[0], transport[1]
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    tools_resp = await session.list_tools()
                    tool_names = [t.name for t in getattr(tools_resp, "tools", [])]
                    audit["available_tools"] = tool_names
                    audit["connection_status"] = "connected"

                    # Map requested semantic search tool to exact exposed server tool name
                    search_tool = next(
                        (t for t in tool_names if "semantic" in t.lower() or "search" in t.lower()),
                        queries[0].tool_name if queries else "semantic_search_papers",
                    )

                    for q in queries:
                        tool_to_call = q.tool_name if q.tool_name in tool_names else search_tool
                        try:
                            res = await session.call_tool(tool_to_call, arguments=q.arguments)
                            papers = _extract_papers_from_mcp_result(res, q.query_id)
                            audit["query_results"].append(
                                {
                                    "query": asdict(q),
                                    "resolved_tool": tool_to_call,
                                    "status": "ok",
                                    "n_papers": len(papers),
                                    "papers": [asdict(p) for p in papers],
                                }
                            )
                        except Exception as call_exc:
                            audit["query_results"].append(
                                {
                                    "query": asdict(q),
                                    "resolved_tool": tool_to_call,
                                    "status": f"error: {call_exc}",
                                    "n_papers": 0,
                                    "papers": [],
                                }
                            )

                    # Multi-tool Stage 7D: Enrichment (get_paper_by_id), Citation Graph (find_similar / get_citing),
                    # BibTeX Export (export_papers_bibtex), and Field Trends (get_keyword_trends)
                    all_ids = []
                    seen_ids = set()
                    for qr in audit["query_results"]:
                        for p in qr.get("papers", []):
                            pid = str(p.get("paper_id", "")).strip()
                            if pid and not pid.startswith("Q_") and pid not in seen_ids:
                                seen_ids.add(pid)
                                all_ids.append(pid)

                    audit["multi_tool_chain"] = {
                        "tools_invoked": ["semantic_search_papers"],
                        "enriched_papers": [],
                        "similar_papers": [],
                        "citing_papers": [],
                        "bibtex": "",
                        "keyword_trends": {},
                    }

                    # 1. get_paper_by_id on top 3 anchor papers
                    if "get_paper_by_id" in tool_names and all_ids:
                        audit["multi_tool_chain"]["tools_invoked"].append("get_paper_by_id")
                        for pid in all_ids[:3]:
                            try:
                                r_id = await session.call_tool("get_paper_by_id", arguments={"paper_id": pid})
                                enriched = _extract_papers_from_mcp_result(r_id, f"ENRICH_{pid}")
                                audit["multi_tool_chain"]["enriched_papers"].extend([asdict(x) for x in enriched])
                            except Exception:
                                pass

                    # 2. find_similar_papers & get_citing_papers on top 2 anchor papers (citation-graph consensus)
                    if "find_similar_papers" in tool_names and all_ids:
                        audit["multi_tool_chain"]["tools_invoked"].append("find_similar_papers")
                        for pid in all_ids[:2]:
                            try:
                                r_sim = await session.call_tool("find_similar_papers", arguments={"paper_id": pid, "limit": 5})
                                sim_p = _extract_papers_from_mcp_result(r_sim, f"SIM_{pid}")
                                audit["multi_tool_chain"]["similar_papers"].extend([asdict(x) for x in sim_p])
                            except Exception:
                                pass

                    if "get_citing_papers" in tool_names and all_ids:
                        audit["multi_tool_chain"]["tools_invoked"].append("get_citing_papers")
                        for pid in all_ids[:2]:
                            try:
                                r_cit = await session.call_tool("get_citing_papers", arguments={"paper_id": pid, "limit": 5})
                                cit_p = _extract_papers_from_mcp_result(r_cit, f"CITE_{pid}")
                                audit["multi_tool_chain"]["citing_papers"].extend([asdict(x) for x in cit_p])
                            except Exception:
                                pass

                    # 3. export_papers_bibtex for top 8 unique papers
                    if "export_papers_bibtex" in tool_names and all_ids:
                        audit["multi_tool_chain"]["tools_invoked"].append("export_papers_bibtex")
                        try:
                            r_bib = await session.call_tool("export_papers_bibtex", arguments={"paper_ids": all_ids[:8]})
                            if hasattr(r_bib, "content"):
                                bib_txt = "\n".join(getattr(c, "text", "") for c in r_bib.content if getattr(c, "text", None))
                                audit["multi_tool_chain"]["bibtex"] = bib_txt
                        except Exception:
                            pass

                    # 4. get_keyword_trends for MoS2 defect spectroscopy (2015–2026)
                    if "get_keyword_trends" in tool_names:
                        audit["multi_tool_chain"]["tools_invoked"].append("get_keyword_trends")
                        for kw in ("MoS2 defect", "conductive AFM"):
                            try:
                                r_tr = await session.call_tool(
                                    "get_keyword_trends",
                                    arguments={"query": kw, "granularity": "year", "start_date": "2015", "end_date": "2026"},
                                )
                                if hasattr(r_tr, "content"):
                                    raw_t = "\n".join(getattr(c, "text", "") for c in r_tr.content if getattr(c, "text", None))
                                    try:
                                        audit["multi_tool_chain"]["keyword_trends"][kw] = json.loads(raw_t)
                                    except Exception:
                                        audit["multi_tool_chain"]["keyword_trends"][kw] = raw_t[:1000]
                            except Exception:
                                pass
    except Exception as conn_exc:
        audit["connection_status"] = f"auth_or_network_required: {conn_exc}"

    return audit


def score_defect_attributions(
    classified_df: pd.DataFrame,
    audit_trail: Dict[str, Any],
    material: str = "MoS2",
) -> List[DefectAttributionCard]:
    """Score candidate physical defect identities transparently from retrieved Valency MCP papers."""
    # Collect retrieved papers by stage / target_uid
    papers_by_target: Dict[str, List[Dict]] = {}
    tibb_papers: List[Dict] = []

    for rec in audit_trail.get("query_results", []):
        q = rec.get("query", {})
        stage = q.get("stage", "")
        target = q.get("target_uid", "")
        plist = rec.get("papers", [])
        if stage == "7C_tibb_audit":
            tibb_papers.extend(plist)
        else:
            papers_by_target.setdefault(target, []).extend(plist)

    global_papers = papers_by_target.get("MATERIAL_GLOBAL", [])
    live_ok = audit_trail.get("connection_status") == "connected" and any(
        r.get("n_papers", 0) > 0 for r in audit_trail.get("query_results", [])
    )

    cards: List[DefectAttributionCard] = []
    for _, row in classified_df.iterrows():
        uid = str(row["uid"])
        topo_pol = str(row.get("topo_polarity", "flat"))
        topo_h = float(row.get("topo_height_pm", 0.0))
        r_topo = float(row.get("topo_radius_nm", 0.0))
        r_elec = float(row.get("r_elec_median_nm", 0.0))
        hyst = float(row.get("hysteresis_index", 0.0))
        n_mg = int(row.get("n_midgap_states", 0))
        mg_v = float(row.get("primary_midgap_v", 0.0))
        pheno = str(row.get("phenotype_prelim", ""))

        rel_papers = papers_by_target.get(uid, []) + global_papers
        # Deduplicate papers by normalized title (strip trailing punctuation)
        seen_titles = set()
        dedup_papers = []
        for p in rel_papers:
            t_key = re.sub(r"[\s\.\,\:\;]+$", "", p.get("title", "").lower().strip())
            if t_key and t_key not in seen_titles:
                seen_titles.add(t_key)
                dedup_papers.append(p)

        scored_candidates = []
        rel_pos = float(row.get("primary_midgap_rel_pos", 0.5))
        for fam_name, sig in DEFECT_FAMILY_SIGNATURES.items():
            # 1. Continuous defect-specific observable likelihood (0..0.55)
            obs_score = 0.12
            if topo_pol in sig["expected_topo"]:
                obs_score += 0.10
            # Continuous physical differentiation by halo radius, relative gap position, and hysteresis!
            if "Substitutional Impurity" in fam_name:
                # Substitutional charged dopants show large 2-4 nm screening halos & flat topography
                halo_fit = float(np.exp(-0.5 * ((r_elec - 3.0) / 1.4) ** 2))
                flat_bonus = 0.08 if abs(topo_h) < 35.0 else 0.02
                hyst_fit = 0.07 * min(1.0, hyst / 0.8)
                obs_score += 0.18 * halo_fit + flat_bonus + hyst_fit
            elif "Sulfur / Chalcogen Vacancy" in fam_name:
                # V_S shows deep unoccupied states near CBM (rel_pos ~ 0.70-0.90) & compact 1-2.5 nm core
                gap_fit = float(np.exp(-0.5 * ((rel_pos - 0.82) / 0.18) ** 2)) if n_mg > 0 else 0.2
                size_fit = float(np.exp(-0.5 * ((r_elec - 1.8) / 1.1) ** 2))
                obs_score += 0.19 * gap_fit + 0.14 * size_fit
            elif "Oxygen-Passivated" in fam_name:
                # O_S is ambient-passivated, shallow/near band-edge (rel_pos > 0.85 or low hysteresis)
                shallow_fit = float(np.clip((rel_pos - 0.65) / 0.30, 0.0, 1.0)) if n_mg > 0 else 0.7
                low_hyst = float(np.exp(-hyst / 0.7))
                obs_score += 0.16 * shallow_fit + 0.15 * low_hyst
            elif "Metal Vacancy / Antisite" in fam_name:
                # V_Mo / antisites exhibit multistate/amphoteric levels across both halves of gap
                multi_fit = 0.22 if pheno == "amphoteric_multistate_midgap_defect" else 0.08
                obs_score += multi_fit + 0.08 * min(1.0, n_mg / 3.0)
            else:
                # Surface adsorbate / trapped charge: strong protrusion + high hysteresis or insulating
                prot_fit = 0.18 if topo_pol == "protrusion" else 0.04
                hyst_fit = 0.16 * min(1.0, hyst / 1.0)
                obs_score += prot_fit + hyst_fit
            obs_score = min(0.55, obs_score)

            # 2. Verified Valency MCP literature + citation-graph support score (0..0.45)
            extra_graph = audit_trail.get("multi_tool_chain", {}).get("similar_papers", []) + audit_trail.get("multi_tool_chain", {}).get("citing_papers", [])
            pool_all = dedup_papers + extra_graph
            matched_papers = []
            seen_m = set()
            for p in pool_all:
                tk = re.sub(r"[\s\.\,\:\;]+$", "", p.get("title", "").lower().strip())
                if not tk or tk in seen_m:
                    continue
                blob = f"{p.get('title', '')} {p.get('abstract_snippet', '')}".lower()
                hits = sum(1 for kw in sig["keywords"] if re.search(re.escape(kw), blob))
                if hits >= 1:
                    seen_m.add(tk)
                    matched_papers.append(
                        {
                            "title": p.get("title"),
                            "year": p.get("year"),
                            "doi_or_arxiv": p.get("doi_or_arxiv"),
                            "keyword_hits": hits,
                        }
                    )
            lit_score = min(0.45, 0.10 * len(matched_papers) + 0.03 * sum(m["keyword_hits"] for m in matched_papers[:4])) if live_ok else 0.0
            total_score = round(obs_score + lit_score, 3)

            scored_candidates.append(
                {
                    "defect_family": fam_name,
                    "composite_evidence_score": total_score,
                    "observable_fit_score": round(obs_score, 3),
                    "valency_literature_score": round(lit_score, 3),
                    "n_supporting_papers": len(matched_papers),
                    "citations": matched_papers[:3],
                }
            )

        scored_candidates.sort(key=lambda d: d["composite_evidence_score"], reverse=True)

        tibb_notes = [
            (
                f"Tip-Induced Band Bending (TIBB): Apparent cAFM bias peak ({mg_v:+.2f} V) scales with "
                "lever-arm factor alpha in [0.3, 0.8]; intrinsic defect energy relative to E_F is typically "
                "smaller in magnitude than the applied sample bias."
            )
            if n_mg > 0
            else "No deep mid-gap resonance exceeded Z>2.5; observed contrast may stem from local Schottky barrier modulation or carrier scattering.",
            (
                f"Sweep Hysteresis Index = {hyst:.3f}: "
                + ("Elevated hysteresis suggests bias-driven charge-state switching or carrier trapping."
                   if hyst > 0.25 else "Low hysteresis confirms stable, reversible electronic response across opposite sweeps.")
            ),
        ]
        if tibb_papers:
            tibb_notes.append(
                f"Valency MCP TIBB/Artifact Audit retrieved {len(tibb_papers)} peer-reviewed reference(s) for calibration."
            )

        cards.append(
            DefectAttributionCard(
                uid=uid,
                material=material,
                cluster_id=int(row.get("cluster_id", 1)),
                phenotype_prelim=pheno,
                measured_midgap_peaks_v=[mg_v] if n_mg > 0 else [],
                measured_gap_v=[float(row.get("v_vbm_v", -1.0)), float(row.get("v_cbm_v", 1.0))],
                topo_summary=f"{topo_pol} (Δz={topo_h:+.1f} pm, r_topo={r_topo:.2f} nm, r_elec={r_elec:.2f} nm)",
                hysteresis_index=hyst,
                candidate_identities=scored_candidates[:3],
                supporting_papers=dedup_papers[:5],
                tibb_and_artifact_notes=tibb_notes,
                valency_status="VERIFIED_LIVE_VALENCY_MCP" if live_ok else "MANIFEST_READY_AWAITING_VALENCY_AUTH",
            )
        )

    return cards


def run_valency_attribution_cycle(
    classified_df: pd.DataFrame,
    output_dir: Path,
    material: str = "MoS2",
    attempt_live_mcp: bool = True,
    cached_audit_path: Optional[Path] = None,
) -> Tuple[List[DefectAttributionCard], Dict[str, Any]]:
    """Run full Cycle 7: generate manifest, query Valency MCP (or load cached audit), and emit report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    queries = build_valency_query_manifest(classified_df, material=material)

    manifest_path = output_dir / "valency_query_manifest.json"
    manifest_path.write_text(json.dumps([asdict(q) for q in queries], indent=2), encoding="utf-8")

    if cached_audit_path and cached_audit_path.exists():
        audit_trail = json.loads(cached_audit_path.read_text(encoding="utf-8"))
    elif attempt_live_mcp:
        audit_trail = asyncio.run(execute_valency_mcp_queries_async(queries))
    else:
        audit_trail = {
            "mcp_url": VALENCY_MCP_URL,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "connection_status": "skipped_offline_mode",
            "available_tools": [],
            "query_results": [],
        }

    audit_path = output_dir / "valency_audit_trail.json"
    audit_path.write_text(json.dumps(audit_trail, indent=2), encoding="utf-8")

    cards = score_defect_attributions(classified_df, audit_trail, material=material)
    cards_path = output_dir / "valency_attribution_cards.json"
    cards_path.write_text(json.dumps([asdict(c) for c in cards], indent=2), encoding="utf-8")

    # Save verified BibTeX exported directly from Valency MCP if available
    bib_str = audit_trail.get("multi_tool_chain", {}).get("bibtex", "")
    if bib_str:
        (output_dir / "references.bib").write_text(bib_str, encoding="utf-8")

    tools_used = audit_trail.get("multi_tool_chain", {}).get("tools_invoked", ["semantic_search_papers"])

    # Emit clean Markdown scientific report
    md_lines = [
        f"# Valency MCP Scientific Attribution Report ({material})",
        "",
        f"- **MCP Endpoint:** `{VALENCY_MCP_URL}`",
        f"- **Connection Status:** `{audit_trail.get('connection_status')}`",
        f"- **Valency MCP Tools Chained ({len(tools_used)}):** `{', '.join(tools_used)}`",
        f"- **Queries Generated:** {len(queries)} (Stages 7A Priors, 7B Defect Attribution, 7C TIBB/Artifact Audit + 7D Citation Graph/BibTeX/Trends)",
        "",
    ]
    for card in cards:
        md_lines.append(f"## Defect `{card.uid}` (Cluster {card.cluster_id}) — `{card.valency_status}`")
        md_lines.append(f"- **Topography & Spatial Halo:** {card.topo_summary}")
        md_lines.append(f"- **Empirical Background Gap:** [{card.measured_gap_v[0]:+.2f}, {card.measured_gap_v[1]:+.2f}] V")
        md_lines.append(f"- **Preliminary Electronic Phenotype:** `{card.phenotype_prelim}`")
        md_lines.append(f"- **Detected Mid-Gap Peaks (V):** {card.measured_midgap_peaks_v or 'None above Z>2.5'}")
        md_lines.append("- **Top Ranked Candidate Physical Identities:**")
        for cand in card.candidate_identities:
            md_lines.append(
                f"  - **{cand['defect_family']}** — Score: `{cand['composite_evidence_score']:.3f}` "
                f"(Observable: {cand['observable_fit_score']:.2f}, Valency Literature: {cand['valency_literature_score']:.2f}, "
                f"Papers: {cand['n_supporting_papers']})"
            )
            for cit in cand["citations"]:
                yr_str = f" ({cit['year']})" if cit.get("year") else ""
                md_lines.append(f"    - *{cit['title']}*{yr_str} `{cit.get('doi_or_arxiv', '')}`")
        md_lines.append("- **Physics & TIBB Audit Notes:**")
        for note in card.tibb_and_artifact_notes:
            md_lines.append(f"  - {note}")
        md_lines.append("")

    (output_dir / "valency_attribution_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return cards, audit_trail
