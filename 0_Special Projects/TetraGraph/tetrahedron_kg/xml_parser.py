"""Reusable Elsevier XML parser and image encoder for superalloy papers."""

from __future__ import annotations

import base64
import io
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image


def local_tag(tag: str) -> str:
    """Return local XML tag name without namespace prefix."""
    return tag.split("}", 1)[1] if "}" in tag else tag


def iter_text_clean(el: ET.Element | None) -> str:
    """Return whitespace-normalized plain text of an XML element."""
    if el is None:
        return ""
    return " ".join("".join(el.itertext()).split())


def collect_fig_refs(el: ET.Element, fig_ids: set[str]) -> list[str]:
    """Collect ordered, deduplicated figure IDs referenced in an XML element."""
    seen: set[str] = set()
    ordered: list[str] = []
    for node in el.iter():
        if local_tag(node.tag) in ("cross-ref", "cross-refs"):
            for rid in node.attrib.get("refid", "").split():
                if rid in fig_ids and rid not in seen:
                    seen.add(rid)
                    ordered.append(rid)
    return ordered


def parse_coredata_summary(xml_path: Path, folder: Path, journal_folder: str) -> dict:
    """Parse lightweight coredata metadata from an Elsevier XML paper."""
    paper_id = folder.name
    title = paper_id
    doi = ""
    pii = paper_id
    pub_name = journal_folder.replace("_", " ")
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
        "journal_folder": journal_folder,
        "xml_path": str(xml_path),
        "folder": str(folder),
        "title": title,
        "doi": doi,
        "pii": pii,
        "date": date,
    }


def discover_papers(data_dir: Path) -> list[dict]:
    """Discover all Elsevier XML papers under <data_dir>/<Journal>/<PII>/<PII>.xml."""
    papers: list[dict] = []
    if not data_dir.is_dir():
        return papers
    for xml_path in sorted(data_dir.glob("*/*/*.xml")):
        folder = xml_path.parent
        journal_folder = folder.parent.name
        papers.append(parse_coredata_summary(xml_path, folder, journal_folder))
    return papers


def find_paper_xml(data_dir: Path, paper_id: str) -> Path | None:
    """Locate the XML path for a specific paper_id under data_dir."""
    matches = sorted(data_dir.glob(f"*/{paper_id}/{paper_id}.xml"))
    return matches[0] if matches else None


def parse_paper_for_kg(xml_path: Path) -> dict:
    """Parse full paper metadata, abstract, sections, figures, captions, and referencing paragraphs."""
    xml_path = Path(xml_path)
    folder = xml_path.parent
    journal_folder = folder.parent.name
    summary = parse_coredata_summary(xml_path, folder, journal_folder)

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

    # Extract figures in document order
    figures_raw: list[dict] = []
    fig_ids: set[str] = set()
    for el in root.iter():
        if local_tag(el.tag) == "figure":
            fid = el.attrib.get("id", "").strip()
            if not fid or fid in fig_ids:
                continue
            fig_ids.add(fid)
            label = ""
            caption_text = ""
            links: list[str] = []
            for child in el:
                ctag = local_tag(child.tag)
                if ctag == "label":
                    label = iter_text_clean(child)
                elif ctag == "caption":
                    caption_text = iter_text_clean(child)
                elif ctag == "link" and "locator" in child.attrib:
                    links.append(child.attrib["locator"])

            image_paths: list[str] = []
            for loc in links:
                lrg = folder / f"{loc}_lrg.jpg"
                std = folder / f"{loc}.jpg"
                if lrg.is_file():
                    image_paths.append(str(lrg))
                elif std.is_file():
                    image_paths.append(str(std))

            figures_raw.append(
                {
                    "id": fid,
                    "label": label or fid,
                    "caption_text": caption_text,
                    "image_paths": image_paths,
                }
            )

    # Extract abstract text
    abstract_parts: list[str] = []
    for el in root.iter():
        if local_tag(el.tag) == "abstract":
            for node in el.iter():
                if local_tag(node.tag) in ("simple-para", "para"):
                    txt = iter_text_clean(node)
                    if txt:
                        abstract_parts.append(txt)
            break
    abstract_text = "\n".join(abstract_parts)

    # Walk sections hierarchically
    fig_refs: dict[str, list[dict]] = {fid: [] for fid in fig_ids}
    fig_sec_ids: dict[str, list[str]] = {fid: [] for fid in fig_ids}
    sections_out: list[dict] = []

    def walk_section(sec_el: ET.Element, level: int, counter: list[int]) -> None:
        counter[0] += 1
        sec_id = sec_el.attrib.get("id") or f"sec_auto_{counter[0]}"
        label = ""
        title = ""
        for child in sec_el:
            ctag = local_tag(child.tag)
            if ctag == "label":
                label = iter_text_clean(child)
            elif ctag == "section-title":
                title = iter_text_clean(child)
        heading = f"{label} {title}".strip() if (label or title) else f"Section {counter[0]}"

        paras: list[dict] = []
        sec_fig_ids: list[str] = []
        sec_fig_seen: set[str] = set()

        for child in sec_el:
            if local_tag(child.tag) in ("para", "simple-para"):
                ptxt = iter_text_clean(child)
                rids = collect_fig_refs(child, fig_ids)
                if ptxt:
                    paras.append({"text": ptxt, "fig_ids": rids})
                for fid in rids:
                    if fid not in sec_fig_seen:
                        sec_fig_seen.add(fid)
                        sec_fig_ids.append(fid)
                    if sec_id not in fig_sec_ids[fid]:
                        fig_sec_ids[fid].append(sec_id)
                    if ptxt:
                        fig_refs[fid].append(
                            {
                                "section_id": sec_id,
                                "section_heading": heading,
                                "text": ptxt,
                            }
                        )

        sections_out.append(
            {
                "id": sec_id,
                "level": level,
                "label": label,
                "title": title,
                "heading": heading,
                "text": "\n\n".join(p["text"] for p in paras),
                "paragraphs": paras,
                "fig_ids": sec_fig_ids,
            }
        )

        for child in sec_el:
            if local_tag(child.tag) == "section":
                walk_section(child, level + 1, counter)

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
        figures_out.append(
            {
                "id": fid,
                "label": f["label"],
                "caption_text": f["caption_text"],
                "image_paths": f["image_paths"],
                "referencing_paragraphs": fig_refs[fid],
                "section_ids": fig_sec_ids[fid],
                "section_headings": [sec_heading_map.get(sid, sid) for sid in fig_sec_ids[fid]],
            }
        )

    return {
        "metadata": {
            "paper_id": summary["paper_id"],
            "title": summary["title"],
            "journal": summary["journal"],
            "date": summary["date"],
            "doi": summary["doi"],
            "pii": summary["pii"],
            "authors": authors,
            "xml_path": str(xml_path),
        },
        "abstract": abstract_text,
        "sections": sections_out,
        "figures": figures_out,
    }


def encode_image_for_vision(image_path: str | Path, max_dim: int = 1344) -> tuple[str, str]:
    """Resize an image if larger than max_dim and return (base64_data, media_type)."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return b64, "image/jpeg"
