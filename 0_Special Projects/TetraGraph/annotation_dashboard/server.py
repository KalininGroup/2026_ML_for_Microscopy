#!/usr/bin/env python3
"""Local web server and Elsevier XML parser for Materials Tetrahedron expert annotation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import urllib.parse
import xml.etree.ElementTree as ET


def local_tag(tag: str) -> str:
    """Return the local XML tag name without namespace."""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def iter_text_clean(el: ET.Element | None) -> str:
    """Extract normalized whitespace text from an XML element."""
    if el is None:
        return ""
    return " ".join("".join(el.itertext()).split())


def derive_qa_pairs(questions_text: str, hints_text: str) -> list[dict[str, str]]:
    """Pair newline-delimited questions and answer hints by line index."""
    q_lines = [line.strip() for line in (questions_text or "").splitlines()]
    h_lines = [line.strip() for line in (hints_text or "").splitlines()]

    while q_lines and not q_lines[-1]:
        q_lines.pop()
    while h_lines and not h_lines[-1]:
        h_lines.pop()

    n = max(len(q_lines), len(h_lines))
    pairs: list[dict[str, str]] = []
    for i in range(n):
        q = q_lines[i] if i < len(q_lines) else ""
        h = h_lines[i] if i < len(h_lines) else ""
        if q or h:
            pairs.append({"line": i + 1, "question": q, "hint": h})
    return pairs


def count_annotation_stats(ann_data: dict) -> tuple[int, int]:
    """Return (annotated_figures_count, total_questions_count) for an annotation record."""
    figures = ann_data.get("figures", {})
    ann_figs = 0
    total_qs = 0
    for fig_entry in figures.values():
        q_lines = [ln.strip() for ln in (fig_entry.get("questions_text") or "").splitlines() if ln.strip()]
        if q_lines:
            ann_figs += 1
            total_qs += len(q_lines)
    return ann_figs, total_qs


def render_inline_html(
    el: ET.Element,
    fig_ids: set[str],
    highlight_fig_id: str | None = None,
) -> str:
    """Recursively convert an XML element and its children into safe HTML."""
    parts: list[str] = []
    if el.text:
        parts.append(html.escape(el.text))

    for child in el:
        tag = local_tag(child.tag)
        if tag == "float-anchor":
            # Skip anchor tag content itself, keep trailing text below.
            pass
        elif tag == "sup":
            parts.append(f"<sup>{render_inline_html(child, fig_ids, highlight_fig_id)}</sup>")
        elif tag == "inf":
            parts.append(f"<sub>{render_inline_html(child, fig_ids, highlight_fig_id)}</sub>")
        elif tag == "italic":
            parts.append(f"<em>{render_inline_html(child, fig_ids, highlight_fig_id)}</em>")
        elif tag == "bold":
            parts.append(f"<strong>{render_inline_html(child, fig_ids, highlight_fig_id)}</strong>")
        elif tag in ("cross-ref", "cross-refs"):
            refids = [r for r in child.attrib.get("refid", "").split() if r in fig_ids]
            inner = render_inline_html(child, fig_ids, highlight_fig_id)
            if refids:
                classes = "fig-ref-pill"
                if highlight_fig_id and highlight_fig_id in refids:
                    classes += " is-target"
                attr_ids = html.escape(" ".join(refids), quote=True)
                parts.append(
                    f'<button type="button" class="{classes}" data-fig-ids="{attr_ids}">{inner}</button>'
                )
            else:
                parts.append(inner)
        elif tag == "list":
            items_html = []
            for li in child:
                if local_tag(li.tag) == "list-item":
                    items_html.append(f"<li>{render_inline_html(li, fig_ids, highlight_fig_id)}</li>")
            if items_html:
                parts.append(f'<ul class="inline-xml-list">{"".join(items_html)}</ul>')
        elif tag == "display":
            inner = render_inline_html(child, fig_ids, highlight_fig_id)
            if inner.strip():
                parts.append(f'<span class="xml-formula">{inner}</span>')
        else:
            parts.append(render_inline_html(child, fig_ids, highlight_fig_id))

        if child.tail:
            parts.append(html.escape(child.tail))

    return "".join(parts)


def collect_fig_refs_in_element(el: ET.Element, fig_ids: set[str]) -> list[str]:
    """Return ordered unique figure IDs referenced inside an XML element."""
    seen: set[str] = set()
    ordered: list[str] = []
    for node in el.iter():
        if local_tag(node.tag) in ("cross-ref", "cross-refs"):
            for rid in node.attrib.get("refid", "").split():
                if rid in fig_ids and rid not in seen:
                    seen.add(rid)
                    ordered.append(rid)
    return ordered


def parse_coredata_summary(xml_path: Path, folder: Path, journal: str) -> dict:
    """Parse lightweight paper metadata from an Elsevier XML file."""
    paper_id = folder.name
    title = paper_id
    doi = ""
    pii = paper_id
    pub_name = journal.replace("_", " ")
    date = ""

    tree = ET.parse(xml_path)
    root = tree.getroot()
    for el in root.iter():
        if local_tag(el.tag) == "coredata":
            for child in el:
                t = local_tag(child.tag)
                val = iter_text_clean(child)
                if not val:
                    continue
                if t == "title":
                    title = val
                elif t == "doi":
                    doi = val
                elif t == "pii":
                    pii = val
                elif t == "publicationName":
                    pub_name = val
                elif t == "coverDisplayDate":
                    date = val
            break

    return {
        "paper_id": paper_id,
        "journal": pub_name,
        "journal_folder": journal,
        "xml_path": str(xml_path),
        "folder": str(folder),
        "title": title,
        "doi": doi,
        "pii": pii,
        "date": date,
    }


def parse_paper(paper_entry: dict) -> dict:
    """Parse full sections, figures, captions, and figure-referencing paragraphs from XML."""
    xml_path = Path(paper_entry["xml_path"])
    folder = Path(paper_entry["folder"])
    paper_id = paper_entry["paper_id"]

    tree = ET.parse(xml_path)
    root = tree.getroot()

    authors: list[str] = []
    for el in root.iter():
        if local_tag(el.tag) == "coredata":
            for child in el:
                if local_tag(child.tag) == "creator":
                    val = iter_text_clean(child)
                    if val:
                        authors.append(val)
            break

    # Extract all <figure> elements in document order
    figures_raw: list[dict] = []
    fig_ids: set[str] = set()
    for el in root.iter():
        if local_tag(el.tag) == "figure":
            fid = el.attrib.get("id", "").strip()
            if not fid or fid in fig_ids:
                continue
            fig_ids.add(fid)
            label = ""
            caption_el = None
            links: list[str] = []
            for child in el:
                ctag = local_tag(child.tag)
                if ctag == "label":
                    label = iter_text_clean(child)
                elif ctag == "caption":
                    caption_el = child
                elif ctag == "link" and "locator" in child.attrib:
                    links.append(child.attrib["locator"])

            images: list[dict] = []
            for loc in links:
                lrg_name = f"{loc}_lrg.jpg"
                std_name = f"{loc}.jpg"
                if (folder / lrg_name).is_file():
                    fname = lrg_name
                elif (folder / std_name).is_file():
                    fname = std_name
                else:
                    continue
                images.append(
                    {
                        "locator": loc,
                        "filename": fname,
                        "url": f"/api/image/{urllib.parse.quote(paper_id)}/{urllib.parse.quote(fname)}",
                    }
                )

            figures_raw.append(
                {
                    "id": fid,
                    "label": label or fid,
                    "caption_el": caption_el,
                    "images": images,
                }
            )

    # Render captions now that fig_ids is known
    fig_refs: dict[str, list[dict]] = {fid: [] for fid in fig_ids}
    fig_sec_ids: dict[str, list[str]] = {fid: [] for fid in fig_ids}

    # Abstract
    abstract_paras: list[str] = []
    for el in root.iter():
        if local_tag(el.tag) == "abstract":
            for node in el.iter():
                if local_tag(node.tag) in ("simple-para", "para"):
                    rendered = render_inline_html(node, fig_ids).strip()
                    if rendered:
                        abstract_paras.append(rendered)
            break

    # Walk <sections> recursively
    sections_out: list[dict] = []

    def walk_section(sec_el: ET.Element, level: int, index_counter: list[int]) -> None:
        index_counter[0] += 1
        sec_id = sec_el.attrib.get("id") or f"sec_auto_{index_counter[0]}"
        label = ""
        title = ""
        paras_out: list[dict] = []
        sec_fig_ids: list[str] = []
        sec_fig_seen: set[str] = set()

        for child in sec_el:
            ctag = local_tag(child.tag)
            if ctag == "label":
                label = iter_text_clean(child)
            elif ctag == "section-title":
                title = iter_text_clean(child)

        heading = f"{label} {title}".strip() if (label or title) else f"Section {index_counter[0]}"

        for child in sec_el:
            ctag = local_tag(child.tag)
            if ctag in ("para", "simple-para"):
                para_html = render_inline_html(child, fig_ids).strip()
                ref_fids = collect_fig_refs_in_element(child, fig_ids)
                if para_html:
                    paras_out.append({"html": para_html, "fig_ids": ref_fids})
                for fid in ref_fids:
                    if fid not in sec_fig_seen:
                        sec_fig_seen.add(fid)
                        sec_fig_ids.append(fid)
                    if sec_id not in fig_sec_ids[fid]:
                        fig_sec_ids[fid].append(sec_id)
                    fig_refs[fid].append(
                        {
                            "section_id": sec_id,
                            "section_heading": heading,
                            "para_html": render_inline_html(child, fig_ids, highlight_fig_id=fid).strip(),
                        }
                    )

        sections_out.append(
            {
                "id": sec_id,
                "level": level,
                "label": label,
                "title": title,
                "heading": heading,
                "paragraphs": paras_out,
                "fig_ids": sec_fig_ids,
            }
        )

        for child in sec_el:
            if local_tag(child.tag) == "section":
                walk_section(child, level + 1, index_counter)

    counter = [0]
    for el in root.iter():
        if local_tag(el.tag) == "sections":
            for child in el:
                if local_tag(child.tag) == "section":
                    walk_section(child, 1, counter)
            break

    sec_heading_map = {s["id"]: s["heading"] for s in sections_out}
    figures_out: list[dict] = []
    for f in figures_raw:
        fid = f["id"]
        cap_el = f["caption_el"]
        cap_html = render_inline_html(cap_el, fig_ids).strip() if cap_el is not None else ""
        cap_text = iter_text_clean(cap_el)
        figures_out.append(
            {
                "id": fid,
                "label": f["label"],
                "caption_html": cap_html,
                "caption_text": cap_text,
                "images": f["images"],
                "references": fig_refs[fid],
                "section_ids": fig_sec_ids[fid],
                "section_headings": [
                    {"id": sid, "heading": sec_heading_map.get(sid, sid)} for sid in fig_sec_ids[fid]
                ],
            }
        )

    return {
        "metadata": {
            "paper_id": paper_id,
            "title": paper_entry["title"],
            "journal": paper_entry["journal"],
            "date": paper_entry["date"],
            "doi": paper_entry["doi"],
            "pii": paper_entry["pii"],
            "authors": authors,
            "xml_path": paper_entry["xml_path"],
        },
        "abstract_html": abstract_paras,
        "sections": sections_out,
        "figures": figures_out,
    }


class DashboardState:
    """Thread-safe paper index and annotation storage manager."""

    def __init__(self, data_dir: Path, annotations_dir: Path, ui_path: Path) -> None:
        self.data_dir = data_dir.resolve()
        self.annotations_dir = annotations_dir.resolve()
        self.ui_path = ui_path.resolve()
        self.annotations_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.papers_list, self.papers_by_id = self._build_paper_index()

    def _build_paper_index(self) -> tuple[list[dict], dict[str, dict]]:
        papers: list[dict] = []
        by_id: dict[str, dict] = {}
        if not self.data_dir.is_dir():
            return papers, by_id

        xml_files = sorted(self.data_dir.glob("*/*/*.xml"))
        for xml_path in xml_files:
            folder = xml_path.parent
            journal = folder.parent.name
            try:
                entry = parse_coredata_summary(xml_path, folder, journal)
            except Exception as exc:
                entry = {
                    "paper_id": folder.name,
                    "journal": journal.replace("_", " "),
                    "journal_folder": journal,
                    "xml_path": str(xml_path),
                    "folder": str(folder),
                    "title": f"{folder.name} (parse warning: {exc})",
                    "doi": "",
                    "pii": folder.name,
                    "date": "",
                }
            papers.append(entry)
            by_id[entry["paper_id"]] = entry
        return papers, by_id

    def get_papers_with_counts(self) -> list[dict]:
        out: list[dict] = []
        for p in self.papers_list:
            ann = self.load_annotations(p["paper_id"])
            ann_figs, total_qs = count_annotation_stats(ann)
            item = dict(p)
            item["annotated_figures"] = ann_figs
            item["total_questions"] = total_qs
            out.append(item)
        return out

    def _ann_path(self, paper_id: str) -> Path:
        return self.annotations_dir / f"{paper_id}.json"

    def load_annotations(self, paper_id: str) -> dict:
        path = self._ann_path(paper_id)
        if not path.is_file():
            return {
                "paper_id": paper_id,
                "annotator": "",
                "updated_at": None,
                "figures": {},
            }
        with self._lock:
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)

    def save_annotations(self, paper_id: str, payload: dict) -> dict:
        paper_entry = self.papers_by_id[paper_id]
        annotator = str(payload.get("annotator") or "").strip()
        raw_figures = payload.get("figures") or {}
        cleaned_figures: dict[str, dict] = {}

        for fig_id, fig_val in raw_figures.items():
            if not isinstance(fig_val, dict):
                continue
            q_text = str(fig_val.get("questions_text") or "")
            h_text = str(fig_val.get("hints_text") or "")
            qa_pairs = derive_qa_pairs(q_text, h_text)
            if q_text.strip() or h_text.strip():
                cleaned_figures[str(fig_id)] = {
                    "questions_text": q_text,
                    "hints_text": h_text,
                    "qa_pairs": qa_pairs,
                }

        record = {
            "paper_id": paper_id,
            "journal": paper_entry["journal"],
            "title": paper_entry["title"],
            "doi": paper_entry["doi"],
            "xml_path": paper_entry["xml_path"],
            "annotator": annotator,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "figures": cleaned_figures,
        }

        target_path = self._ann_path(paper_id)
        with self._lock:
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{paper_id}.", suffix=".tmp", dir=str(self.annotations_dir)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as tmp_f:
                    json.dump(record, tmp_f, indent=2, ensure_ascii=False)
                os.replace(tmp_name, target_path)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
        return record

    def export_all_annotations(self) -> dict:
        items: list[dict] = []
        with self._lock:
            for ann_file in sorted(self.annotations_dir.glob("*.json")):
                with ann_file.open("r", encoding="utf-8") as f:
                    items.append(json.load(f))
        return {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "paper_count": len(items),
            "papers": items,
        }


def make_handler(state: DashboardState):
    """Create a request handler class bound to DashboardState."""

    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            # Keep server stdout concise
            pass

        def _send_json(self, data: object, status: int = HTTPStatus.OK, extra_headers: dict[str, str] | None = None) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_error_json(self, status: int, message: str) -> None:
            self._send_json({"error": message}, status=status)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                if not state.ui_path.is_file():
                    self._send_error_json(HTTPStatus.NOT_FOUND, "index.html not found")
                    return
                body = state.ui_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/papers":
                self._send_json({"papers": state.get_papers_with_counts()})
                return

            if path == "/api/export":
                bundle = state.export_all_annotations()
                self._send_json(
                    bundle,
                    extra_headers={
                        "Content-Disposition": 'attachment; filename="materials_tetrahedron_annotations.json"'
                    },
                )
                return

            if path.startswith("/api/paper/"):
                paper_id = urllib.parse.unquote(path[len("/api/paper/"):]).strip("/")
                paper_entry = state.papers_by_id.get(paper_id)
                if not paper_entry:
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown paper_id: {paper_id}")
                    return
                try:
                    parsed_paper = parse_paper(paper_entry)
                except Exception as exc:
                    self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"Failed to parse XML: {exc}")
                    return
                parsed_paper["annotations"] = state.load_annotations(paper_id)
                self._send_json(parsed_paper)
                return

            if path.startswith("/api/annotations/"):
                paper_id = urllib.parse.unquote(path[len("/api/annotations/"):]).strip("/")
                if paper_id not in state.papers_by_id:
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown paper_id: {paper_id}")
                    return
                self._send_json(state.load_annotations(paper_id))
                return

            if path.startswith("/api/image/"):
                rest = path[len("/api/image/"):]
                parts = [urllib.parse.unquote(p) for p in rest.split("/") if p]
                if len(parts) != 2:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid image path")
                    return
                paper_id, filename = parts
                paper_entry = state.papers_by_id.get(paper_id)
                if not paper_entry:
                    self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown paper")
                    return
                if os.path.basename(filename) != filename or not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid image filename")
                    return
                img_path = Path(paper_entry["folder"]) / filename
                if not img_path.is_file():
                    self._send_error_json(HTTPStatus.NOT_FOUND, "Image not found")
                    return
                data = img_path.read_bytes()
                ctype = "image/png" if filename.lower().endswith(".png") else "image/jpeg"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "max-age=3600")
                self.end_headers()
                self.wfile.write(data)
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown route: {path}")

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path.startswith("/api/annotations/"):
                paper_id = urllib.parse.unquote(path[len("/api/annotations/"):]).strip("/")
                if paper_id not in state.papers_by_id:
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown paper_id: {paper_id}")
                    return
                try:
                    content_length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(content_length)
                    payload = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid JSON payload: {exc}")
                    return
                saved = state.save_annotations(paper_id, payload)
                ann_figs, total_qs = count_annotation_stats(saved)
                self._send_json(
                    {
                        "ok": True,
                        "record": saved,
                        "annotated_figures": ann_figs,
                        "total_questions": total_qs,
                    }
                )
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown POST route: {path}")

    return DashboardHandler


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Materials Tetrahedron Annotation Dashboard server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=base_dir.parent / "superalloy",
        help="Path to superalloy papers directory",
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=base_dir / "annotations",
        help="Directory to store annotation JSON files",
    )
    args = parser.parse_args()

    state = DashboardState(
        data_dir=args.data_dir,
        annotations_dir=args.annotations_dir,
        ui_path=base_dir / "index.html",
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Indexed {len(state.papers_list)} XML papers from {state.data_dir}")
    print(f"Annotations directory: {state.annotations_dir}")
    print(f"Dashboard running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
