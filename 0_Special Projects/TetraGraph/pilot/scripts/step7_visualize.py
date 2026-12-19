"""Step 7 visualizer: enrich kg_full.json + kg_caption_only.json into interactive HTML."""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NODE_TYPES = [
    "paper",
    "figure",
    "panel",
    "measurement",
    "sample",
    "variable",
    "series",
    "author_observation",
    "author_number",
    "author_claim",
    "trend_compare",
]

EDGE_RELS = [
    "has_figure",
    "has_panel",
    "shows_sample",
    "measured",
    "has_sample",
    "has_value",
    "member",
    "states",
    "about_sample",
    "has_trend",
]

STANDALONE_CSS = """<style id="standalone-theme">
    :root {
      --background: #0f172a;
      --content: #0f172a;
      --card: #1e293b;
      --sidebar: #1e293b;
      --card-border: #334155;
      --border: #334155;
      --foreground: #f1f5f9;
      --muted-foreground: #94a3b8;
      --placeholder: #64748b;
      --primary: #3b82f6;
      --primary-foreground: #ffffff;
    }
    :root.light {
      --background: #f8fafc;
      --content: #f8fafc;
      --card: #ffffff;
      --sidebar: #ffffff;
      --card-border: #e2e8f0;
      --border: #cbd5e1;
      --foreground: #0f172a;
      --muted-foreground: #475569;
      --placeholder: #94a3b8;
      --primary: #2563eb;
      --primary-foreground: #ffffff;
    }
  </style>"""

STANDALONE_THEME_BTN = (
    '<button id="standaloneThemeBtn" type="button" '
    'class="px-2 py-1 rounded border border-[var(--border)] bg-[var(--background)] '
    'hover:border-[var(--primary)] text-xs font-medium" '
    'onclick="const l=document.documentElement.classList.toggle(\'light\');'
    'this.textContent=l?\'Dark\':\'Light\';'
    'window.dispatchEvent(new Event(\'themechange\'));">Light</button>'
)


def _short(text: str, limit: int = 32) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) <= limit:
        return s
    return s[: limit - 1].rstrip() + "…"


def load_kg_data(base_dir: str) -> Dict[str, Any]:
    """Load KG JSONs and join all companion metadata tables."""
    kg_full = json.load(open(os.path.join(base_dir, "data/step7/kg_full.json"), encoding="utf-8"))
    kg_cap = json.load(open(os.path.join(base_dir, "data/step7/kg_caption_only.json"), encoding="utf-8"))
    facts_full = json.load(open(os.path.join(base_dir, "data/step7/facts.json"), encoding="utf-8"))["full"]
    paper_order = json.load(open(os.path.join(base_dir, "data/step3_papers.json"), encoding="utf-8"))

    papers_csv = {
        r["paper"]: r
        for r in csv.DictReader(open(os.path.join(base_dir, "data/papers.csv"), encoding="utf-8"))
    }
    items_csv = {
        r["item_id"]: r
        for r in csv.DictReader(open(os.path.join(base_dir, "data/items.csv"), encoding="utf-8"))
    }
    meas_csv = {
        r["panel_id"]: r
        for r in csv.DictReader(open(os.path.join(base_dir, "data/measurements.csv"), encoding="utf-8"))
    }

    cmp_by_paper: Dict[str, List[Dict[str, str]]] = collections.defaultdict(list)
    for row in csv.DictReader(open(os.path.join(base_dir, "data/step6_compare.csv"), encoding="utf-8")):
        cmp_by_paper[row["paper"]].append(row)

    gold_by_paper: Dict[str, Dict[str, Any]] = {}
    for p in paper_order:
        gpath = os.path.join(base_dir, f"eval/gold_step3/{p}.json")
        if os.path.exists(gpath):
            gold_by_paper[p] = json.load(open(gpath, encoding="utf-8"))

    fact_lookup: Dict[tuple, str] = {}
    for p, flist in facts_full.items():
        for f in flist:
            fact_lookup[(p, f["id"])] = f["text"]

    cap_node_ids = {n["id"] for n in kg_cap["nodes"]}
    paper_idx_map = {p: i for i, p in enumerate(paper_order)}
    type_idx_map = {t: i for i, t in enumerate(NODE_TYPES)}
    rel_idx_map = {r: i for i, r in enumerate(EDGE_RELS)}

    paper_counts: Dict[str, Dict[str, int]] = {p: collections.Counter() for p in paper_order}
    paper_edge_counts: Dict[str, int] = collections.Counter()

    node_idx_map: Dict[str, int] = {}
    nodes_out: List[Dict[str, Any]] = []

    for i, n in enumerate(kg_full["nodes"]):
        nid = n["id"]
        ntype = n["type"]
        paper_id = nid.split("/")[0].split("#")[0]
        p_idx = paper_idx_map[paper_id]
        t_idx = type_idx_map[ntype]
        node_idx_map[nid] = i
        paper_counts[paper_id][ntype] += 1

        gold = gold_by_paper.get(paper_id, {})
        label = nid
        detail: Dict[str, Any] = {}

        if ntype == "paper":
            pr = papers_csv.get(paper_id, {})
            label = paper_id
            detail = {
                "doi": pr.get("doi", paper_id.replace("_", "/")),
                "domain": pr.get("domain", ""),
                "license": pr.get("license", ""),
                "n_fig": pr.get("n_fig", ""),
                "n_tab": pr.get("n_tab", ""),
            }
        elif ntype == "figure":
            it = items_csv.get(nid, {})
            num = it.get("number", nid.split("/")[-1].replace("fig", ""))
            caption = n.get("caption") or it.get("caption", "")
            label = f"Fig. {num}"
            detail = {"number": num, "caption": caption}
        elif ntype == "panel":
            p_meta = (gold.get("panels") or {}).get(nid, {})
            sample_name = p_meta.get("sample", "")
            extra = p_meta.get("extra") or {}
            short_pid = nid.split("/")[-1]
            fact_text = fact_lookup.get((paper_id, f"P:{short_pid}"), "")
            label = f"{short_pid} ({_short(sample_name, 16)})" if sample_name else short_pid
            detail = {
                "sample": sample_name,
                "extra": extra,
                "fact": fact_text,
                "imgSlug": nid.replace("/", "__"),
            }
        elif ntype == "measurement":
            pid = nid[:-2]
            m = meas_csv.get(pid, {})
            tech = n.get("technique") or m.get("technique", "")
            status = n.get("status") or m.get("status", "")
            val = m.get("value_um") or m.get("area_fraction") or m.get("value_px") or ""
            unit = "µm" if m.get("value_um") else ("af" if m.get("area_fraction") else "px")
            val_short = _short(val, 8)
            label = f"{tech}: {val_short} {unit} [{status}]" if val_short else f"{tech} [{status}]"
            detail = {
                "technique": tech,
                "status": status,
                "method": m.get("method", ""),
                "metric": m.get("metric", ""),
                "value_um": m.get("value_um", ""),
                "value_px": m.get("value_px", ""),
                "area_fraction": m.get("area_fraction", ""),
                "pore_d_median_um": m.get("pore_d_median_um", ""),
                "um_per_px": m.get("um_per_px", ""),
                "n": m.get("n", ""),
                "scale_status": m.get("scale_status", ""),
                "flags": m.get("flags", ""),
                "imgSlug": pid.replace("/", "__"),
            }
        elif ntype == "sample":
            suffix = nid.split("#", 1)[1]
            s_idx = int(suffix[1:])
            s_obj = (gold.get("samples") or [])[s_idx]
            name = n.get("name") or s_obj.get("name", suffix)
            label = _short(name, 26)
            detail = {
                "name": name,
                "variables": s_obj.get("variables") or {},
                "fact": fact_lookup.get((paper_id, suffix), ""),
            }
        elif ntype == "variable":
            vname = n.get("name") or nid.split("#V:", 1)[-1]
            label = _short(vname, 26)
            detail = {"name": vname}
        elif ntype == "series":
            suffix = nid.split("#", 1)[1]
            r_idx = int(suffix[1:])
            r_obj = (gold.get("series") or [])[r_idx]
            var = n.get("variable") or r_obj.get("variable", suffix)
            label = f"Series: {_short(var, 20)}"
            detail = {
                "variable": var,
                "fixed": r_obj.get("fixed", ""),
                "samples": r_obj.get("samples") or [],
                "fact": fact_lookup.get((paper_id, suffix), ""),
            }
        elif ntype.startswith("author_"):
            suffix = nid.split("#", 1)[1]
            fact_text = fact_lookup.get((paper_id, suffix), "")
            prefix_map = {
                "author_observation": "Obs",
                "author_number": "Num",
                "author_claim": "Claim",
            }
            quote_part = fact_text.split(": ", 1)[-1].strip('"') if ": " in fact_text else fact_text
            label = f"{prefix_map.get(ntype, 'Author')} {suffix}: {_short(quote_part, 20)}"
            detail = {"fact": fact_text}
        elif ntype == "trend_compare":
            suffix = nid.split("#", 1)[1]
            trend_idx = int(suffix[1:])
            c = cmp_by_paper[paper_id][trend_idx]
            result = n.get("result") or c.get("result", "")
            label = f"Trend {suffix}: {_short(result, 20)}"
            detail = {
                "figure": c.get("figure", ""),
                "variable": c.get("variable", ""),
                "technique": c.get("technique", ""),
                "samples": c.get("samples", ""),
                "our_values": c.get("our_values", ""),
                "our_unit": c.get("our_unit", ""),
                "our_trend": c.get("our_trend", ""),
                "author_trend": c.get("author_trend", ""),
                "result": result,
                "quote": c.get("quote", ""),
                "fact": fact_lookup.get((paper_id, suffix), ""),
            }

        nodes_out.append(
            {
                "id": nid,
                "p": p_idx,
                "t": t_idx,
                "label": label,
                "cap": 1 if nid in cap_node_ids else 0,
                "d": detail,
            }
        )

    edges_out: List[List[Any]] = []
    for e in kg_full["edges"]:
        s_idx = node_idx_map[e["source"]]
        t_idx = node_idx_map[e["target"]]
        r_idx = rel_idx_map[e["rel"]]
        paper_id = e["source"].split("/")[0].split("#")[0]
        paper_edge_counts[paper_id] += 1
        attr = ""
        if e["rel"] == "has_value" and "value" in e:
            attr = str(e["value"])
        elif e["rel"] == "member" and "order" in e:
            attr = f"#{e['order']}"
        edges_out.append([s_idx, t_idx, r_idx, attr])

    papers_out = []
    for p in paper_order:
        pr = papers_csv.get(p, {})
        counts = dict(paper_counts[p])
        papers_out.append(
            {
                "id": p,
                "doi": pr.get("doi", p.replace("_", "/")),
                "domain": pr.get("domain", ""),
                "license": pr.get("license", ""),
                "n_fig": pr.get("n_fig", ""),
                "n_nodes": sum(counts.values()),
                "n_edges": paper_edge_counts[p],
                "counts": counts,
            }
        )

    return {
        "papers": papers_out,
        "types": NODE_TYPES,
        "rels": EDGE_RELS,
        "nodes": nodes_out,
        "edges": edges_out,
    }


def render_html(template_text: str, data_json: str, standalone: bool) -> str:
    """Inject KG_DATA and viewer options into the HTML template."""
    opts_json = json.dumps({"standalone": standalone}, separators=(",", ":"))
    out = template_text
    if "/*__KG_DATA__*/ null" in out:
        out = out.replace("/*__KG_DATA__*/ null", data_json)
    else:
        out = re.sub(
            r"const KG_DATA = .*?;\n(\s*const VIEWER_OPTS)",
            lambda m: f"const KG_DATA = {data_json};\n{m.group(1)}",
            out,
            count=1,
        )
    if "/*__VIEWER_OPTS__*/ { standalone: false }" in out:
        out = out.replace("/*__VIEWER_OPTS__*/ { standalone: false }", opts_json)
    else:
        out = re.sub(
            r"const VIEWER_OPTS = .*?;",
            lambda _: f"const VIEWER_OPTS = {opts_json};",
            out,
            count=1,
        )
    if standalone:
        if "<!--__STANDALONE_CSS__-->" in out:
            out = out.replace("<!--__STANDALONE_CSS__-->", STANDALONE_CSS)
        elif 'id="standalone-theme"' not in out:
            out = out.replace("</head>", f"  {STANDALONE_CSS}\n</head>", 1)
        if "<!--__STANDALONE_THEME_BTN__-->" in out:
            out = out.replace("<!--__STANDALONE_THEME_BTN__-->", STANDALONE_THEME_BTN)
        elif 'id="standaloneThemeBtn"' not in out:
            out = out.replace(
                "Filters\n        </button>",
                f"Filters\n        </button>\n        {STANDALONE_THEME_BTN}",
                1,
            )
    else:
        out = out.replace("<!--__STANDALONE_CSS__-->", "")
        out = out.replace("<!--__STANDALONE_THEME_BTN__-->", "")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build interactive KG HTML viewers.")
    parser.add_argument("--template", required=True, help="Path to HTML template file.")
    parser.add_argument("--artifact-out", default="", help="Optional output path for Antigravity artifact HTML.")
    parser.add_argument(
        "--standalone-out",
        default=os.path.join(ROOT, "data/step7/kg_viewer.html"),
        help="Output path for standalone repo HTML viewer.",
    )
    args = parser.parse_args()

    template_text = open(args.template, encoding="utf-8").read()
    kg_data = load_kg_data(ROOT)
    data_json = json.dumps(kg_data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    if args.artifact_out:
        art_html = render_html(template_text, data_json, standalone=False)
        os.makedirs(os.path.dirname(os.path.abspath(args.artifact_out)), exist_ok=True)
        with open(args.artifact_out, "w", encoding="utf-8") as f:
            f.write(art_html)
        print(f"Wrote artifact HTML: {args.artifact_out} ({len(art_html):,} bytes)")

    if args.standalone_out:
        st_html = render_html(template_text, data_json, standalone=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.standalone_out)), exist_ok=True)
        with open(args.standalone_out, "w", encoding="utf-8") as f:
            f.write(st_html)
        print(f"Wrote standalone HTML: {args.standalone_out} ({len(st_html):,} bytes)")

    print(
        f"KG summary: {len(kg_data['papers'])} papers, "
        f"{len(kg_data['nodes'])} nodes, {len(kg_data['edges'])} edges"
    )


if __name__ == "__main__":
    main()
