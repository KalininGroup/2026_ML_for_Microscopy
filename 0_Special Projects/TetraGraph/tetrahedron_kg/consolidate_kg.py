"""Processing-preserving entity consolidation for the Materials Tetrahedron KG."""

from __future__ import annotations

import re

from .kg_builder import make_node_id, normalize_relation

# Pure lexical synonyms per node type (zero scientific information loss)
EXACT_SYNONYMS: dict[str, dict[str, str]] = {
    "Characterization": {
        "ebsd-kam mapping": "EBSD-KAM",
        "ebsd kam map": "EBSD-KAM",
        "ebsd-kam map": "EBSD-KAM",
        "kam mapping": "EBSD-KAM",
        "kam map": "EBSD-KAM",
        "ebsd-ipf map": "EBSD-IPF",
        "ebsd ipf mapping": "EBSD-IPF",
        "ebsd ipf map": "EBSD-IPF",
        "ipf map": "EBSD-IPF",
        "ebsd-gnd mapping": "EBSD-GND",
        "ebsd gnd map": "EBSD-GND",
        "sem imaging": "SEM",
        "sem observation": "SEM",
        "sem characterization": "SEM",
        "scanning electron microscopy": "SEM",
        "sem bse imaging": "BSE-SEM",
        "bse-sem imaging": "BSE-SEM",
        "bse imaging": "BSE-SEM",
        "tem bright-field imaging": "BF-TEM",
        "bright-field tem": "BF-TEM",
        "bright-field tem imaging": "BF-TEM",
        "tem imaging": "TEM",
        "transmission electron microscopy": "TEM",
        "xrd phase identification": "XRD",
        "xrd analysis": "XRD",
        "x-ray diffraction": "XRD",
        "eds elemental mapping": "EDS mapping",
        "edx mapping": "EDS mapping",
        "eds mapping": "EDS mapping",
        "sem-eds point analysis": "SEM-EDS",
        "eds point analysis": "SEM-EDS",
        "sem-eds": "SEM-EDS",
    },
    "Structure": {
        "geometrically necessary dislocation (gnd) density": "GND density",
        "geometrically necessary dislocation density": "GND density",
        "gnd density": "GND density",
        "γ′ precipitate volume fraction": "γ′ volume fraction",
        "gamma prime volume fraction": "γ′ volume fraction",
        "average grain size": "Grain size",
        "mean grain size": "Grain size",
        "grain size": "Grain size",
        "σ3 annealing twin boundary": "Σ3 twin boundary",
        "σ3 twin boundaries": "Σ3 twin boundary",
        "high-angle grain boundaries": "HAGB",
        "high-angle grain boundary": "HAGB",
        "low-angle grain boundaries": "LAGB",
        "low-angle grain boundary": "LAGB",
    },
    "Mechanism": {
        "dynamic recrystallization": "Dynamic recrystallization (DRX)",
        "dynamic recrystallization (drx)": "Dynamic recrystallization (DRX)",
        "drx": "Dynamic recrystallization (DRX)",
        "static recrystallization": "Static recrystallization (SRX)",
        "static recrystallization (srx)": "Static recrystallization (SRX)",
        "srx": "Static recrystallization (SRX)",
        "particle-stimulated nucleation": "Particle-stimulated nucleation (PSN)",
        "particle-stimulated nucleation (psn)": "Particle-stimulated nucleation (PSN)",
    },
    "Processing": {
        "laser powder bed fusion": "Laser powder bed fusion (LPBF/SLM)",
        "laser powder bed fusion (lpbf)": "Laser powder bed fusion (LPBF/SLM)",
        "lpbf": "Laser powder bed fusion (LPBF/SLM)",
        "selective laser melting": "Laser powder bed fusion (LPBF/SLM)",
        "selective laser melting (slm)": "Laser powder bed fusion (LPBF/SLM)",
        "slm": "Laser powder bed fusion (LPBF/SLM)",
        "solution heat treatment": "Solution treatment",
        "solution heat treatment (sht)": "Solution treatment",
        "solution treatment": "Solution treatment",
        "hot isostatic pressing": "Hot isostatic pressing (HIP)",
        "hot isostatic pressing (hip)": "Hot isostatic pressing (HIP)",
        "hip": "Hot isostatic pressing (HIP)",
    },
    "Property": {
        "elongation to failure": "Tensile elongation",
        "tensile elongation": "Tensile elongation",
        "elongation": "Tensile elongation",
        "yield strength": "Yield strength",
        "ultimate tensile strength": "Ultimate tensile strength",
    },
}

# Safe plural singularization suffixes for Structure nodes
SAFE_PLURAL_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bprecipitates$", re.IGNORECASE), "precipitate"),
    (re.compile(r"\bcarbides$", re.IGNORECASE), "carbide"),
    (re.compile(r"\bgrains$", re.IGNORECASE), "grain"),
    (re.compile(r"\bboundaries$", re.IGNORECASE), "boundary"),
    (re.compile(r"\bdislocations$", re.IGNORECASE), "dislocation"),
    (re.compile(r"\btwins$", re.IGNORECASE), "twin"),
    (re.compile(r"\bphases$", re.IGNORECASE), "phase"),
    (re.compile(r"\bvoids$", re.IGNORECASE), "void"),
    (re.compile(r"\bpores$", re.IGNORECASE), "pore"),
    (re.compile(r"\bcracks$", re.IGNORECASE), "crack"),
]

# Processing qualifiers detected in Material node labels (must NOT be collapsed across states)
PROCESSING_QUALIFIERS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(as-forged|forged|forging)\b", re.IGNORECASE), "Forging"),
    (re.compile(r"\b(as-cast|cast)\b", re.IGNORECASE), "Casting"),
    (re.compile(r"\b(as-built|slm|lpbf|selective laser melting|laser powder bed fusion|additively manufactured|additive manufacturing|eb-pbf|ebm|ded|waam)\b", re.IGNORECASE), "Additive manufacturing"),
    (re.compile(r"\b(double-?aged|\bda\b)\b", re.IGNORECASE), "Double aging"),
    (re.compile(r"\b(sta|solution[- ]treated and aged)\b", re.IGNORECASE), "Solution treatment and aging"),
    (re.compile(r"\b(solution[- ]treated|solution[- ]annealed)\b", re.IGNORECASE), "Solution treatment"),
    (re.compile(r"\b(aged|aging)\b", re.IGNORECASE), "Aging"),
    (re.compile(r"\b(as-homogenized|homogenized|homogenisation)\b", re.IGNORECASE), "Homogenization"),
    (re.compile(r"\b(hip|hot isostatically pressed)\b", re.IGNORECASE), "Hot isostatic pressing (HIP)"),
    (re.compile(r"\b(wrought)\b", re.IGNORECASE), "Wrought processing"),
    (re.compile(r"\b(rolled|hot-rolled|cold-rolled)\b", re.IGNORECASE), "Rolling"),
    (re.compile(r"\b(welded|weld|brazed|gtaw)\b", re.IGNORECASE), "Welding / Brazing"),
    (re.compile(r"\b(partially recrystallized|recrystallized)\b", re.IGNORECASE), "Recrystallization"),
    (re.compile(r"\b(single[- ]crystal|\bsx\b)\b", re.IGNORECASE), "Single-crystal solidification"),
]

# Base alloy canonicalization patterns (applied ONLY when extracting base_alloy, or when unqualified)
BASE_ALLOY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(inconel\s*718|in\s*718|alloy\s*718|gh\s*4169)\b", re.IGNORECASE), "Inconel 718"),
    (re.compile(r"\b(718\s*plus|ati\s*718\s*plus)\b", re.IGNORECASE), "ATI 718Plus"),
    (re.compile(r"\b(inconel\s*625|in\s*625|alloy\s*625|gh\s*3625)\b", re.IGNORECASE), "Inconel 625"),
    (re.compile(r"\b(inconel\s*x-?750|in\s*x-?750)\b", re.IGNORECASE), "Inconel X-750"),
    (re.compile(r"\b(inconel\s*617|in\s*617)\b", re.IGNORECASE), "Inconel 617"),
    (re.compile(r"\b(ad\s*730™?|ad730)\b", re.IGNORECASE), "AD730™"),
    (re.compile(r"\b(in\s*738\s*lc|in738lc)\b", re.IGNORECASE), "IN738LC"),
    (re.compile(r"\b(in\s*738|in738)\b", re.IGNORECASE), "IN738"),
    (re.compile(r"\b(in\s*939|in939)\b", re.IGNORECASE), "IN939"),
    (re.compile(r"\b(cm\s*247\s*lc|247lc)\b", re.IGNORECASE), "CM247LC"),
    (re.compile(r"\b(mar-?m\s*247)\b", re.IGNORECASE), "Mar-M247"),
    (re.compile(r"\b(cmsx-?4\s*plus)\b", re.IGNORECASE), "CMSX-4 Plus"),
    (re.compile(r"\b(cmsx-?4)\b", re.IGNORECASE), "CMSX-4"),
    (re.compile(r"\b(haynes\s*282|haynes®?\s*282®?)\b", re.IGNORECASE), "Haynes 282"),
    (re.compile(r"\b(waspaloy)\b", re.IGNORECASE), "Waspaloy"),
    (re.compile(r"\b(dd6)\b", re.IGNORECASE), "DD6"),
    (re.compile(r"\b(dd5)\b", re.IGNORECASE), "DD5"),
    (re.compile(r"\b(fgh\s*98|fgh98)\b", re.IGNORECASE), "FGH98"),
    (re.compile(r"\b(gh\s*4742|gh4742)\b", re.IGNORECASE), "GH4742"),
    (re.compile(r"\b(gh\s*3230|gh3230)\b", re.IGNORECASE), "GH3230"),
    (re.compile(r"\b(k444)\b", re.IGNORECASE), "K444"),
    (re.compile(r"\b(gtd\s*222|gtd222)\b", re.IGNORECASE), "GTD222"),
    (re.compile(r"\b(a286)\b", re.IGNORECASE), "A286"),
    (re.compile(r"\b(fsx-?414)\b", re.IGNORECASE), "FSX-414"),
]

UNQUALIFIED_MATERIAL_ALIASES: dict[str, str] = {
    "nickel-based superalloy": "Ni-based superalloy",
    "nickel based superalloy": "Ni-based superalloy",
    "ni-base superalloy": "Ni-based superalloy",
    "ni-based superalloy": "Ni-based superalloy",
}


def extract_processing_qualifiers(label: str) -> list[str]:
    """Detect processing-state qualifiers embedded in a Material node label."""
    found: list[str] = []
    for pat, proc_name in PROCESSING_QUALIFIERS:
        if pat.search(label) and proc_name not in found:
            found.append(proc_name)
    return found


def detect_base_alloy(label: str) -> str | None:
    """Return canonical base alloy name if recognized in a Material label."""
    for pat, alloy_name in BASE_ALLOY_PATTERNS:
        if pat.search(label):
            return alloy_name
    return None


def _is_pure_base_alloy_alias(label: str, base_alloy: str) -> bool:
    """Return True if label is purely an unqualified name for base_alloy (e.g. 'IN718 superalloy')."""
    if extract_processing_qualifiers(label):
        return False
    # Strip base alloy match and generic 'superalloy' / 'alloy' / 'Ni-based' words
    stripped = label
    for pat, _ in BASE_ALLOY_PATTERNS:
        stripped = pat.sub("", stripped)
    stripped = re.sub(
        r"\b(ni-?based|nickel-?based|superalloy|alloy|γ-γ′|γ/γ′|γ-γ'|™|®)\b",
        "",
        stripped,
        flags=re.IGNORECASE,
    )
    stripped = re.sub(r"[\s(),\-/]+", "", stripped)
    return stripped == ""


def canonicalize_entity(label: str, node_type: str) -> str:
    """Return consolidated label for a node while preserving processing-qualified Material states."""
    clean = re.sub(r"\s+", " ", (label or "").strip())
    low = clean.lower()

    syn_map = EXACT_SYNONYMS.get(node_type)
    if syn_map and low in syn_map:
        return syn_map[low]

    if node_type == "Structure":
        out = clean
        for pat, rep in SAFE_PLURAL_REPLACEMENTS:
            out = pat.sub(rep, out)
        out_low = out.lower()
        if syn_map and out_low in syn_map:
            return syn_map[out_low]
        return out

    if node_type == "Material":
        if low in UNQUALIFIED_MATERIAL_ALIASES:
            return UNQUALIFIED_MATERIAL_ALIASES[low]
        base = detect_base_alloy(clean)
        if base and _is_pure_base_alloy_alias(clean, base):
            return base
        return clean

    return clean


def consolidate_kg(kg: dict) -> tuple[dict, dict]:
    """Consolidate lexical synonyms and add processing-preserving Material variant links."""
    old_nodes = kg.get("nodes", [])
    old_edges = kg.get("edges", [])

    multi_before = sum(1 for n in old_nodes if len(n.get("papers", [])) >= 2)

    id_remap: dict[str, str] = {}
    new_nodes: dict[str, dict] = {}
    merge_groups: dict[str, set[str]] = {}

    def ensure_node(nid: str, label: str, ntype: str, attrs: dict | None = None, papers: list[str] | None = None) -> dict:
        if nid not in new_nodes:
            new_nodes[nid] = {
                "id": nid,
                "label": label,
                "type": ntype,
                "attributes": {},
                "aliases": [],
                "papers": [],
            }
        node = new_nodes[nid]
        for k, v in (attrs or {}).items():
            if v is not None and v != "":
                node["attributes"][k] = v
        for p in (papers or []):
            if p and p not in node["papers"]:
                node["papers"].append(p)
        return node

    # Step 1: Canonicalize and merge pure lexical synonyms
    for n in old_nodes:
        old_id = n["id"]
        ntype = n["type"]
        raw_label = n["label"]
        canon_label = canonicalize_entity(raw_label, ntype)
        new_id = make_node_id(ntype, canon_label)
        id_remap[old_id] = new_id

        target = ensure_node(new_id, canon_label, ntype, n.get("attributes"), n.get("papers"))
        for alias in [raw_label] + list(n.get("aliases", [])):
            a = alias.strip()
            if a and a != target["label"] and a not in target["aliases"]:
                target["aliases"].append(a)
        merge_groups.setdefault(new_id, set()).add(raw_label)

    # Step 2: Merge existing edges using id_remap
    new_edges: dict[tuple[str, str, str], dict] = {}

    def upsert_edge(
        src: str,
        dst: str,
        rel: str,
        label: str,
        effect: str = "",
        quant: dict | None = None,
        support_inc: int = 1,
        provenance: list[dict] | None = None,
    ) -> None:
        if src == dst:
            return
        ekey = (src, dst, rel)
        if ekey not in new_edges:
            new_edges[ekey] = {
                "source": src,
                "target": dst,
                "relation": rel,
                "label": label,
                "direction_effect": effect,
                "quantitative_context": {},
                "support_count": 0,
                "provenance": [],
            }
        er = new_edges[ekey]
        er["support_count"] += support_inc
        if effect and not er["direction_effect"]:
            er["direction_effect"] = effect
        for k, v in (quant or {}).items():
            if v is not None and v != "":
                er["quantitative_context"][k] = v
        for p in (provenance or []):
            er["provenance"].append(p)

    for e in old_edges:
        src = id_remap.get(e["source"], e["source"])
        dst = id_remap.get(e["target"], e["target"])
        rel = normalize_relation(e.get("relation") or e.get("label") or "relates_to")
        upsert_edge(
            src=src,
            dst=dst,
            rel=rel,
            label=e.get("label", rel),
            effect=e.get("direction_effect", ""),
            quant=e.get("quantitative_context"),
            support_inc=e.get("support_count", 1),
            provenance=e.get("provenance"),
        )

    # Step 3: Add processing-preserving taxonomy links for qualified Material variants
    variant_links_added = 0
    material_ids = [nid for nid, nd in new_nodes.items() if nd["type"] == "Material"]
    for mid in material_ids:
        mnode = new_nodes[mid]
        lbl = mnode["label"]
        base_alloy = detect_base_alloy(lbl)
        proc_quals = extract_processing_qualifiers(lbl)

        if base_alloy:
            mnode["attributes"]["base_alloy"] = base_alloy
            base_id = make_node_id("Material", base_alloy)
            if base_id != mid:
                ensure_node(base_id, base_alloy, "Material", papers=mnode["papers"])
                upsert_edge(
                    src=mid,
                    dst=base_id,
                    rel="is_variant_of",
                    label="is variant of",
                    effect="processing/microstructural state of base alloy",
                    support_inc=1,
                )
                variant_links_added += 1

        if proc_quals:
            mnode["attributes"]["processing_states"] = proc_quals
            for pq in proc_quals:
                pq_canon = canonicalize_entity(pq, "Processing")
                pid = make_node_id("Processing", pq_canon)
                ensure_node(pid, pq_canon, "Processing", papers=mnode["papers"])
                upsert_edge(
                    src=mid,
                    dst=pid,
                    rel="processed_by",
                    label="processed by",
                    effect="processing route encoded in material state",
                    support_inc=1,
                )
                variant_links_added += 1

    node_list = sorted(new_nodes.values(), key=lambda x: (x["type"], x["label"].lower()))
    edge_list = sorted(new_edges.values(), key=lambda x: (-x["support_count"], x["source"], x["target"]))

    type_counts: dict[str, int] = {}
    for n in node_list:
        type_counts[n["type"]] = type_counts.get(n["type"], 0) + 1
    paper_ids = sorted({p for n in node_list for p in n["papers"]})
    multi_after = sum(1 for n in node_list if len(n.get("papers", [])) >= 2)

    consolidated = {
        "schema": kg.get("schema", "materials_tetrahedron_kg_v1"),
        "consolidated": True,
        "stats": {
            "num_nodes": len(node_list),
            "num_edges": len(edge_list),
            "num_papers": len(paper_ids),
            "node_type_counts": type_counts,
        },
        "papers": paper_ids,
        "nodes": node_list,
        "edges": edge_list,
    }

    merged_examples = [
        {"canonical_id": nid, "canonical_label": new_nodes[nid]["label"], "merged_from": sorted(lbls)}
        for nid, lbls in merge_groups.items()
        if len(lbls) > 1
    ]
    merged_examples.sort(key=lambda x: len(x["merged_from"]), reverse=True)

    report = {
        "nodes_before": len(old_nodes),
        "nodes_after": len(node_list),
        "edges_before": len(old_edges),
        "edges_after": len(edge_list),
        "multi_paper_nodes_before": multi_before,
        "multi_paper_nodes_after": multi_after,
        "variant_and_processing_links_added": variant_links_added,
        "merged_synonym_groups_count": len(merged_examples),
        "top_merged_groups": merged_examples[:25],
    }
    return consolidated, report
