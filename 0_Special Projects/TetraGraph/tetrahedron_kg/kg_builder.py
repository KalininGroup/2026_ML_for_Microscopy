"""Merge Materials Tetrahedron triplets into a canonical KG and export JSON, GraphML, CSV, and HTML."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from .kg_extractor import NODE_TYPES

NODE_COLORS = {
    "Material": "#2563eb",
    "Processing": "#d97706",
    "Structure": "#7c3aed",
    "Mechanism": "#db2777",
    "Property": "#059669",
    "Performance": "#0891b2",
    "Characterization": "#475569",
}


def canonicalize_label(label: str) -> str:
    """Normalize whitespace, Unicode primes, and common materials-science aliases."""
    s = re.sub(r"\s+", " ", (label or "").strip())
    # Normalize gamma-prime / prime variants
    s = re.sub(r"\bgamma[\s-]*prime\b", "γ′", s, flags=re.IGNORECASE)
    s = re.sub(r"\bgamma['’′]", "γ′", s, flags=re.IGNORECASE)
    s = re.sub(r"γ['’]", "γ′", s)
    s = re.sub(r"\bdelta[\s-]*phase\b", "δ phase", s, flags=re.IGNORECASE)
    s = re.sub(r"\bsigma[\s-]*3\b", "Σ3", s, flags=re.IGNORECASE)
    s = re.sub(r"Σ3['’]", "Σ3′", s)
    return s


def make_node_id(node_type: str, canonical_label: str) -> str:
    """Create a stable canonical node ID from node type and normalized label."""
    norm = canonical_label.lower()
    norm = norm.replace("γ′", "gamma_prime").replace("γ", "gamma")
    norm = norm.replace("δ", "delta").replace("σ", "sigma").replace("′", "_prime")
    slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_") or "entity"
    return f"{node_type.lower()}::{slug}"


def normalize_relation(edge: str) -> str:
    """Normalize edge relation verb phrase into concise snake_case."""
    s = re.sub(r"\s+", "_", (edge or "relates_to").strip().lower())
    s = re.sub(r"[^a-z0-9_]+", "", s).strip("_")
    return s or "relates_to"


def build_kg(triplets: list[dict]) -> dict:
    """Merge extracted triplets into a deduplicated, provenance-backed KG structure."""
    nodes: dict[str, dict] = {}
    edges: dict[tuple[str, str, str], dict] = {}

    def upsert_node(raw_label: str, ntype: str, attrs: dict, paper_id: str) -> str:
        canon = canonicalize_label(raw_label)
        nid = make_node_id(ntype, canon)
        if nid not in nodes:
            nodes[nid] = {
                "id": nid,
                "label": canon,
                "type": ntype,
                "attributes": {},
                "aliases": [],
                "papers": [],
            }
        node = nodes[nid]
        if raw_label.strip() and raw_label.strip() != node["label"] and raw_label.strip() not in node["aliases"]:
            node["aliases"].append(raw_label.strip())
        if paper_id and paper_id not in node["papers"]:
            node["papers"].append(paper_id)
        for k, v in (attrs or {}).items():
            if v is not None and v != "":
                node["attributes"][k] = v
        return nid

    for tr in triplets:
        prov = tr.get("provenance") or {}
        pid = prov.get("paper_id", "")
        src_id = upsert_node(tr["node_1"], tr["node_1_type"], tr.get("node_1_attrs") or {}, pid)
        dst_id = upsert_node(tr["node_2"], tr["node_2_type"], tr.get("node_2_attrs") or {}, pid)
        rel = normalize_relation(tr["edge"])

        ekey = (src_id, dst_id, rel)
        if ekey not in edges:
            edges[ekey] = {
                "source": src_id,
                "target": dst_id,
                "relation": rel,
                "label": tr["edge"].strip(),
                "direction_effect": tr.get("direction_effect", ""),
                "quantitative_context": {},
                "support_count": 0,
                "provenance": [],
            }
        edge_rec = edges[ekey]
        edge_rec["support_count"] += 1
        if tr.get("direction_effect") and not edge_rec["direction_effect"]:
            edge_rec["direction_effect"] = tr["direction_effect"]
        for k, v in (tr.get("quantitative_context") or {}).items():
            if v is not None and v != "":
                edge_rec["quantitative_context"][k] = v
        if prov:
            edge_rec["provenance"].append(prov)

    node_list = sorted(nodes.values(), key=lambda x: (x["type"], x["label"].lower()))
    edge_list = sorted(edges.values(), key=lambda x: (-x["support_count"], x["source"], x["target"]))

    type_counts: dict[str, int] = {}
    for n in node_list:
        type_counts[n["type"]] = type_counts.get(n["type"], 0) + 1

    paper_ids = sorted({p for n in node_list for p in n["papers"]})

    return {
        "schema": "materials_tetrahedron_kg_v1",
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


def export_graphml(kg: dict, output_path: Path) -> None:
    """Export KG to GraphReasoning/NetworkX/Gephi-compatible GraphML XML."""
    ns = "http://graphml.graphdrawing.org/xmlns"
    ET.register_namespace("", ns)
    root = ET.Element(f"{{{ns}}}graphml")

    keys = [
        ("n_label", "node", "label", "string"),
        ("n_type", "node", "type", "string"),
        ("n_attrs", "node", "attributes_json", "string"),
        ("n_papers", "node", "papers", "string"),
        ("e_rel", "edge", "relation", "string"),
        ("e_label", "edge", "label", "string"),
        ("e_effect", "edge", "direction_effect", "string"),
        ("e_quant", "edge", "quantitative_context_json", "string"),
        ("e_support", "edge", "support_count", "int"),
        ("e_prov", "edge", "provenance_json", "string"),
    ]
    for kid, kfor, kname, ktype in keys:
        ET.SubElement(
            root,
            f"{{{ns}}}key",
            {"id": kid, "for": kfor, "attr.name": kname, "attr.type": ktype},
        )

    graph_el = ET.SubElement(root, f"{{{ns}}}graph", {"id": "MaterialsTetrahedronKG", "edgedefault": "directed"})

    for n in kg.get("nodes", []):
        nel = ET.SubElement(graph_el, f"{{{ns}}}node", {"id": n["id"]})
        ET.SubElement(nel, f"{{{ns}}}data", {"key": "n_label"}).text = n["label"]
        ET.SubElement(nel, f"{{{ns}}}data", {"key": "n_type"}).text = n["type"]
        ET.SubElement(nel, f"{{{ns}}}data", {"key": "n_attrs"}).text = json.dumps(
            n.get("attributes", {}), ensure_ascii=False
        )
        ET.SubElement(nel, f"{{{ns}}}data", {"key": "n_papers"}).text = ",".join(n.get("papers", []))

    for idx, e in enumerate(kg.get("edges", [])):
        eel = ET.SubElement(
            graph_el,
            f"{{{ns}}}edge",
            {"id": f"e{idx}", "source": e["source"], "target": e["target"]},
        )
        ET.SubElement(eel, f"{{{ns}}}data", {"key": "e_rel"}).text = e["relation"]
        ET.SubElement(eel, f"{{{ns}}}data", {"key": "e_label"}).text = e.get("label", e["relation"])
        ET.SubElement(eel, f"{{{ns}}}data", {"key": "e_effect"}).text = e.get("direction_effect", "")
        ET.SubElement(eel, f"{{{ns}}}data", {"key": "e_quant"}).text = json.dumps(
            e.get("quantitative_context", {}), ensure_ascii=False
        )
        ET.SubElement(eel, f"{{{ns}}}data", {"key": "e_support"}).text = str(e.get("support_count", 1))
        ET.SubElement(eel, f"{{{ns}}}data", {"key": "e_prov"}).text = json.dumps(
            e.get("provenance", []), ensure_ascii=False
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)


def export_triplets_csv(kg: dict, output_path: Path) -> None:
    """Export flat triplets CSV for spreadsheet inspection."""
    node_map = {n["id"]: n for n in kg.get("nodes", [])}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "node_1",
        "node_1_type",
        "relation",
        "node_2",
        "node_2_type",
        "direction_effect",
        "quantitative_context",
        "support_count",
        "papers",
        "figures",
        "sample_question",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for e in kg.get("edges", []):
            n1 = node_map.get(e["source"], {})
            n2 = node_map.get(e["target"], {})
            provs = e.get("provenance") or []
            writer.writerow(
                {
                    "node_1": n1.get("label", e["source"]),
                    "node_1_type": n1.get("type", ""),
                    "relation": e["relation"],
                    "node_2": n2.get("label", e["target"]),
                    "node_2_type": n2.get("type", ""),
                    "direction_effect": e.get("direction_effect", ""),
                    "quantitative_context": json.dumps(e.get("quantitative_context", {}), ensure_ascii=False),
                    "support_count": e.get("support_count", 1),
                    "papers": "; ".join(sorted({p.get("paper_id", "") for p in provs if p.get("paper_id")})),
                    "figures": "; ".join(sorted({p.get("figure_label", "") for p in provs if p.get("figure_label")})),
                    "sample_question": provs[0].get("question", "") if provs else "",
                }
            )


def export_html_viewer(kg: dict, output_path: Path) -> None:
    """Export a scalable, search-first ego-graph interactive HTML viewer for the KG."""
    kg_json_str = json.dumps(kg, ensure_ascii=False).replace("</", "<\\/")
    colors_json_str = json.dumps(NODE_COLORS, ensure_ascii=False)
    legend_html = "".join(
        f'<button type="button" class="type-chip active" data-type="{html.escape(t)}" '
        f'style="--chip-color:{NODE_COLORS[t]}"><span class="dot"></span>{html.escape(t)}</button>'
        for t in NODE_TYPES
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Materials Tetrahedron Knowledge Graph Viewer</title>
<style>
  :root {{ --bg:#0f172a; --panel:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); height:100vh; display:flex; flex-direction:column; overflow:hidden; }}
  header {{ padding:10px 16px; background:var(--panel); border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; }}
  header h1 {{ margin:0; font-size:15px; }}
  .stats {{ font-size:12px; color:var(--muted); }}
  .controls {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; font-size:12px; }}
  input[type=search], select {{ background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:5px 9px; font-size:12.5px; }}
  .btn {{ background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:5px 10px; font-size:12px; cursor:pointer; }}
  .btn:hover {{ border-color:var(--accent); }}
  .btn.active {{ background:var(--accent); color:#0f172a; border-color:var(--accent); font-weight:600; }}
  .legend {{ padding:8px 16px; background:#162033; border-bottom:1px solid var(--border); display:flex; gap:6px; flex-wrap:wrap; align-items:center; }}
  .type-chip {{ background:transparent; color:var(--muted); border:1px solid var(--border); border-radius:999px; padding:3px 10px; font-size:11.5px; cursor:pointer; display:inline-flex; align-items:center; gap:6px; }}
  .type-chip.active {{ color:var(--text); border-color:var(--chip-color); background:rgba(255,255,255,0.06); }}
  .dot {{ width:9px; height:9px; border-radius:50%; background:var(--chip-color); display:inline-block; }}
  .main {{ flex:1; display:flex; min-height:0; }}
  .search-sidebar {{ width:275px; min-width:240px; background:var(--panel); border-right:1px solid var(--border); display:flex; flex-direction:column; overflow:hidden; }}
  .search-head {{ padding:10px 12px; border-bottom:1px solid var(--border); font-size:12px; font-weight:600; color:var(--muted); display:flex; justify-content:space-between; }}
  .search-results {{ flex:1; overflow-y:auto; padding:6px; }}
  .sr-item {{ width:100%; text-align:left; background:#0f172a; border:1px solid var(--border); border-radius:6px; padding:7px 9px; margin-bottom:5px; color:var(--text); cursor:pointer; font-size:12px; }}
  .sr-item:hover, .sr-item.active {{ border-color:var(--accent); background:#132238; }}
  .canvas-wrap {{ flex:1; position:relative; overflow:hidden; }}
  .view-banner {{ position:absolute; top:10px; left:12px; background:rgba(15,23,42,0.88); border:1px solid var(--border); border-radius:6px; padding:5px 10px; font-size:12px; color:var(--muted); pointer-events:none; }}
  svg {{ width:100%; height:100%; display:block; }}
  .inspector {{ width:390px; min-width:340px; background:var(--panel); border-left:1px solid var(--border); overflow-y:auto; padding:14px; font-size:12.5px; }}
  .inspector h2 {{ margin:0 0 8px; font-size:14px; color:var(--accent); }}
  .card {{ background:#0f172a; border:1px solid var(--border); border-radius:8px; padding:10px; margin-bottom:10px; }}
  .kv {{ margin:3px 0; }}
  .badge {{ display:inline-block; padding:1px 7px; border-radius:999px; font-size:11px; font-weight:600; color:#fff; }}
  .edge-row {{ padding:7px; border:1px solid var(--border); border-radius:6px; margin-bottom:6px; cursor:pointer; background:#0f172a; }}
  .edge-row:hover {{ border-color:var(--accent); }}
  .muted {{ color:var(--muted); }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Materials Tetrahedron Knowledge Graph</h1>
    <div class="stats" id="statsBar"></div>
  </div>
  <div class="controls">
    <input id="searchBox" type="search" placeholder="Search alloy, phase, technique..." />
    <select id="paperSelect"><option value="">All Papers</option></select>
    <label>Hubs: <input id="hubSlider" type="range" min="20" max="150" value="60" style="width:85px;vertical-align:middle;" /> <span id="hubVal">60</span></label>
    <button id="hop1Btn" class="btn active" type="button">1-hop</button>
    <button id="hop2Btn" class="btn" type="button">2-hop</button>
    <button id="resetBtn" class="btn" type="button">Top Hubs</button>
  </div>
</header>
<div class="legend" id="legend">{legend_html}</div>
<div class="main">
  <aside class="search-sidebar">
    <div class="search-head"><span>Matching Nodes</span><span id="matchCount">0</span></div>
    <div class="search-results" id="searchResults"></div>
  </aside>
  <div class="canvas-wrap">
    <div class="view-banner" id="viewBanner">Showing Top Hubs</div>
    <svg id="graphSvg"></svg>
  </div>
  <aside class="inspector" id="inspector">
    <h2>Inspector</h2>
    <p class="muted">Select any node from the search list or canvas to explore its ego-network. Click edges for paper/figure/QA provenance.</p>
    <div id="inspectorBody"></div>
  </aside>
</div>
<script>
const KG = {kg_json_str};
const COLORS = {colors_json_str};
const activeTypes = new Set(Object.keys(COLORS));
const svg = document.getElementById("graphSvg");
const inspectorBody = document.getElementById("inspectorBody");
const searchBox = document.getElementById("searchBox");
const paperSelect = document.getElementById("paperSelect");
const hubSlider = document.getElementById("hubSlider");
const hubVal = document.getElementById("hubVal");
const searchResults = document.getElementById("searchResults");
const matchCount = document.getElementById("matchCount");
const viewBanner = document.getElementById("viewBanner");
const hop1Btn = document.getElementById("hop1Btn");
const hop2Btn = document.getElementById("hop2Btn");
const resetBtn = document.getElementById("resetBtn");

let centerNodeId = null;
let egoHops = 1;

const allNodes = KG.nodes || [];
const allEdges = KG.edges || [];
const nodeById = new Map(allNodes.map(n => [n.id, n]));
const degreeMap = new Map();
for (const e of allEdges) {{
  degreeMap.set(e.source, (degreeMap.get(e.source) || 0) + 1);
  degreeMap.set(e.target, (degreeMap.get(e.target) || 0) + 1);
}}
const rankedNodes = [...allNodes].sort((a, b) => {{
  const pa = (a.papers || []).length, pb = (b.papers || []).length;
  if (pb !== pa) return pb - pa;
  return (degreeMap.get(b.id) || 0) - (degreeMap.get(a.id) || 0);
}});

document.getElementById("statsBar").textContent =
  `${{KG.stats.num_nodes}} nodes · ${{KG.stats.num_edges}} edges · ${{KG.stats.num_papers}} papers`;

for (const pid of KG.papers || []) {{
  const opt = document.createElement("option");
  opt.value = pid; opt.textContent = pid;
  paperSelect.appendChild(opt);
}}

document.querySelectorAll(".type-chip").forEach(btn => {{
  btn.addEventListener("click", () => {{
    const t = btn.dataset.type;
    if (activeTypes.has(t)) {{ activeTypes.delete(t); btn.classList.remove("active"); }}
    else {{ activeTypes.add(t); btn.classList.add("active"); }}
    refreshAll();
  }});
}});

searchBox.addEventListener("input", refreshAll);
paperSelect.addEventListener("change", () => {{ centerNodeId = null; refreshAll(); }});
hubSlider.addEventListener("input", () => {{ hubVal.textContent = hubSlider.value; if (!centerNodeId) renderGraph(); }});
hop1Btn.addEventListener("click", () => {{ egoHops = 1; hop1Btn.classList.add("active"); hop2Btn.classList.remove("active"); if (centerNodeId) renderGraph(); }});
hop2Btn.addEventListener("click", () => {{ egoHops = 2; hop2Btn.classList.add("active"); hop1Btn.classList.remove("active"); if (centerNodeId) renderGraph(); }});
resetBtn.addEventListener("click", () => {{ centerNodeId = null; refreshAll(); }});

function esc(s) {{
  return String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}

function showNode(node, visibleEdges) {{
  const connected = allEdges.filter(e => e.source === node.id || e.target === node.id);
  const attrs = Object.entries(node.attributes || {{}})
    .map(([k,v]) => `<div class="kv"><strong>${{esc(k)}}:</strong> ${{esc(typeof v === "object" ? JSON.stringify(v) : v)}}</div>`)
    .join("") || '<div class="muted">No structured quantitative attributes.</div>';
  const aliases = (node.aliases || []).length ? `<div class="muted" style="margin-top:4px;">Aliases: ${{esc(node.aliases.slice(0, 8).join(", "))}}</div>` : "";
  const edgesHtml = connected.slice(0, 50).map((e, i) => `
    <div class="edge-row" data-edge-idx="${{i}}">
      <div><strong>${{esc((nodeById.get(e.source) || {{label: e.source}}).label)}}</strong> &rarr; <em>${{esc(e.relation)}}</em> &rarr; <strong>${{esc((nodeById.get(e.target) || {{label: e.target}}).label)}}</strong></div>
      <div class="muted">Support: ${{e.support_count}}</div>
    </div>`).join("");
  inspectorBody.innerHTML = `
    <div class="card">
      <div class="badge" style="background:${{COLORS[node.type] || '#64748b'}}">${{esc(node.type)}}</div>
      <h3 style="margin:6px 0;">${{esc(node.label)}}</h3>
      <div class="muted">Papers (${{(node.papers || []).length}}): ${{esc((node.papers || []).slice(0, 10).join(", "))}}${{(node.papers || []).length > 10 ? "…" : ""}}</div>
      ${{aliases}}
      <div style="margin-top:8px;"><button id="centerHereBtn" class="btn" type="button">Center ${{egoHops}}-hop Ego Graph Here</button></div>
    </div>
    <div class="card"><strong>Attributes</strong>${{attrs}}</div>
    <div><strong>All Connected Edges (${{connected.length}})</strong><div style="margin-top:6px;">${{edgesHtml}}</div></div>`;
  document.getElementById("centerHereBtn").addEventListener("click", () => {{
    centerNodeId = node.id;
    refreshAll();
  }});
  inspectorBody.querySelectorAll(".edge-row").forEach(el => {{
    el.addEventListener("click", () => showEdge(connected[Number(el.dataset.edgeIdx)]));
  }});
}}

function showEdge(edge) {{
  const sLbl = (nodeById.get(edge.source) || {{label: edge.source}}).label;
  const tLbl = (nodeById.get(edge.target) || {{label: edge.target}}).label;
  const provHtml = (edge.provenance || []).slice(0, 15).map(p => `
    <div class="card">
      <div><strong>${{esc(p.paper_id)}}</strong> &middot; ${{esc(p.figure_label)}} (${{esc(p.question_source)}})</div>
      <div class="kv"><strong>Q:</strong> ${{esc(p.question)}}</div>
      <div class="kv"><strong>A:</strong> ${{esc(p.answer)}}</div>
      <div class="muted">Sections: ${{esc((p.evidence_sections || []).join("; "))}}</div>
    </div>`).join("") || '<div class="muted">Taxonomy / variant consolidation link.</div>';
  inspectorBody.innerHTML = `
    <div class="card">
      <div><strong>${{esc(sLbl)}}</strong></div>
      <div style="color:#38bdf8;margin:4px 0;">&darr; ${{esc(edge.relation)}}</div>
      <div><strong>${{esc(tLbl)}}</strong></div>
      ${{edge.direction_effect ? `<div class="kv"><strong>Effect:</strong> ${{esc(edge.direction_effect)}}</div>` : ""}}
      <div class="kv"><strong>Quant Context:</strong> ${{esc(JSON.stringify(edge.quantitative_context || {{}}))}}</div>
    </div>
    <div><strong>Provenance (${{(edge.provenance || []).length}})</strong>${{provHtml}}</div>`;
}}

function renderSearchList() {{
  const q = searchBox.value.trim().toLowerCase();
  const pid = paperSelect.value;
  const matches = rankedNodes.filter(n => {{
    if (!activeTypes.has(n.type)) return false;
    if (pid && !(n.papers || []).includes(pid)) return false;
    if (q) {{
      const hitLabel = n.label.toLowerCase().includes(q);
      const hitAlias = (n.aliases || []).some(a => a.toLowerCase().includes(q));
      if (!hitLabel && !hitAlias && !n.type.toLowerCase().includes(q)) return false;
    }}
    return true;
  }});
  matchCount.textContent = matches.length;
  searchResults.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (const n of matches.slice(0, 40)) {{
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sr-item" + (n.id === centerNodeId ? " active" : "");
    btn.innerHTML = `<div><span class="badge" style="background:${{COLORS[n.type] || '#64748b'}}">${{esc(n.type)}}</span> <span class="muted">${{(n.papers||[]).length}}p &middot; deg ${{degreeMap.get(n.id)||0}}</span></div><div style="margin-top:3px;font-weight:600;">${{esc(n.label)}}</div>`;
    btn.addEventListener("click", () => {{
      centerNodeId = n.id;
      showNode(n, allEdges);
      refreshAll();
    }});
    frag.appendChild(btn);
  }}
  searchResults.appendChild(frag);
}}

function getVisibleSubgraph() {{
  const pid = paperSelect.value;
  const q = searchBox.value.trim().toLowerCase();
  if (centerNodeId && nodeById.has(centerNodeId)) {{
    const visited = new Set([centerNodeId]);
    let frontier = [centerNodeId];
    for (let h = 0; h < egoHops; h++) {{
      const next = [];
      for (const e of allEdges) {{
        if (visited.has(e.source) && !visited.has(e.target)) {{ visited.add(e.target); next.push(e.target); }}
        if (visited.has(e.target) && !visited.has(e.source)) {{ visited.add(e.source); next.push(e.source); }}
      }}
      frontier = next.slice(0, 80);
      if (visited.size >= 110) break;
    }}
    const visNodes = [...visited].map(id => nodeById.get(id)).filter(n => n && (n.id === centerNodeId || activeTypes.has(n.type)));
    const visSet = new Set(visNodes.map(n => n.id));
    const visEdges = allEdges.filter(e => visSet.has(e.source) && visSet.has(e.target));
    viewBanner.textContent = `Ego Graph (${{egoHops}}-hop): ${{(nodeById.get(centerNodeId) || {{}}).label}} (${{visNodes.length}} nodes, ${{visEdges.length}} edges)`;
    return {{ visNodes, visEdges }};
  }}

  const limit = Number(hubSlider.value) || 60;
  const filtered = rankedNodes.filter(n => {{
    if (!activeTypes.has(n.type)) return false;
    if (pid && !(n.papers || []).includes(pid)) return false;
    if (q && !n.label.toLowerCase().includes(q) && !(n.aliases||[]).some(a => a.toLowerCase().includes(q))) return false;
    return true;
  }}).slice(0, limit);
  const visSet = new Set(filtered.map(n => n.id));
  const visEdges = allEdges.filter(e => visSet.has(e.source) && visSet.has(e.target));
  viewBanner.textContent = `Showing top ${{filtered.length}} nodes & ${{visEdges.length}} interconnecting edges`;
  return {{ visNodes: filtered, visEdges }};
}}

function renderGraph() {{
  const {{ visNodes, visEdges }} = getVisibleSubgraph();
  const W = svg.clientWidth || 900;
  const H = svg.clientHeight || 620;
  const cx = W / 2, cy = H / 2;
  const typesOrder = Object.keys(COLORS);
  const pos = new Map();
  const grouped = new Map();
  for (const n of visNodes) {{
    if (!grouped.has(n.type)) grouped.set(n.type, []);
    grouped.get(n.type).push(n);
  }}
  typesOrder.forEach((t, ti) => {{
    const arr = grouped.get(t) || [];
    const angleBase = (ti / typesOrder.length) * Math.PI * 2;
    const rRing = Math.min(W, H) * 0.34;
    const gx = cx + Math.cos(angleBase) * rRing;
    const gy = cy + Math.sin(angleBase) * rRing;
    arr.forEach((n, ni) => {{
      if (n.id === centerNodeId) {{ pos.set(n.id, {{ x: cx, y: cy }}); return; }}
      const a = (ni / Math.max(1, arr.length)) * Math.PI * 2;
      const rSub = Math.min(125, 28 + arr.length * 6);
      pos.set(n.id, {{ x: gx + Math.cos(a) * rSub, y: gy + Math.sin(a) * rSub }});
    }});
  }});

  svg.innerHTML = "";
  const ns = "http://www.w3.org/2000/svg";
  const defs = document.createElementNS(ns, "defs");
  defs.innerHTML = `<marker id="arrow" viewBox="0 0 10 10" refX="18" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#64748b"/></marker>`;
  svg.appendChild(defs);

  for (const e of visEdges) {{
    const p1 = pos.get(e.source), p2 = pos.get(e.target);
    if (!p1 || !p2) continue;
    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", p1.x); line.setAttribute("y1", p1.y);
    line.setAttribute("x2", p2.x); line.setAttribute("y2", p2.y);
    line.setAttribute("stroke", e.relation === "is_variant_of" || e.relation === "processed_by" ? "#38bdf8" : "#475569");
    line.setAttribute("stroke-width", Math.min(4, 1.2 + e.support_count * 0.6));
    line.setAttribute("marker-end", "url(#arrow)");
    line.style.cursor = "pointer";
    line.addEventListener("click", () => showEdge(e));
    svg.appendChild(line);
  }}

  for (const n of visNodes) {{
    const p = pos.get(n.id);
    const g = document.createElementNS(ns, "g");
    g.style.cursor = "pointer";
    const c = document.createElementNS(ns, "circle");
    c.setAttribute("cx", p.x); c.setAttribute("cy", p.y);
    c.setAttribute("r", n.id === centerNodeId ? 15 : 10);
    c.setAttribute("fill", COLORS[n.type] || "#64748b");
    c.setAttribute("stroke", n.id === centerNodeId ? "#facc15" : "#0f172a");
    c.setAttribute("stroke-width", n.id === centerNodeId ? "3" : "2");
    const txt = document.createElementNS(ns, "text");
    txt.setAttribute("x", p.x + 13); txt.setAttribute("y", p.y + 4);
    txt.setAttribute("fill", "#e2e8f0"); txt.setAttribute("font-size", "11");
    txt.textContent = n.label.length > 28 ? n.label.slice(0, 27) + "…" : n.label;
    g.appendChild(c); g.appendChild(txt);
    g.addEventListener("click", () => showNode(n, visEdges));
    svg.appendChild(g);
  }}
}}

function refreshAll() {{
  renderSearchList();
  renderGraph();
}}

refreshAll();
window.addEventListener("resize", renderGraph);
</script>
</body>
</html>"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(page, encoding="utf-8")


def save_all_kg_exports(kg: dict, output_dir: Path) -> dict[str, str]:
    """Write JSON, GraphML, CSV, and interactive HTML viewer to output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "kg_nodes_edges.json"
    graphml_path = output_dir / "kg.graphml"
    csv_path = output_dir / "triplets.csv"
    html_path = output_dir / "kg_viewer.html"

    json_path.write_text(json.dumps(kg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    export_graphml(kg, graphml_path)
    export_triplets_csv(kg, csv_path)
    export_html_viewer(kg, html_path)

    return {
        "json": str(json_path),
        "graphml": str(graphml_path),
        "csv": str(csv_path),
        "html": str(html_path),
    }
