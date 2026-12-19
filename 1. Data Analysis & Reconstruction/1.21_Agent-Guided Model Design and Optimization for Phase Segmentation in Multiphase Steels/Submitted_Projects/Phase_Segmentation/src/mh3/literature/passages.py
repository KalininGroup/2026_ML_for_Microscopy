"""Cut a paper into passages (paragraphs with section and page) and rank them against a question.

Ranking is BM25: plain word statistics, free, fast and the same answer every time. No model is involved,
so the passages the agent sees do not depend on which LLM runs (fair between B2 and B3).
"""

from __future__ import annotations

import io
import math
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass

from .settings import Settings

TEI = "{http://www.tei-c.org/ns/1.0}"


@dataclass
class Passage:
    pid: str            # "<paper key>/P<n>", unique per track, e.g. "W4392600809/P12"
    section: str
    page: int | None    # known only when the text came from a PDF
    text: str
    kind: str = "body"  # body | caption | abstract | table
    parents: tuple = ()  # names of the enclosing sections, e.g. ("3 Results",) for "3.1 nnU-Net"


# ------------------------------------------------------------------ parsing


def _clean(s: str) -> str:
    return " ".join((s or "").split())


def _text_of(el) -> str:
    """Text of an element, with a space between sentences (GROBID wraps each sentence in <s>)."""
    sentences = [el2 for el2 in el if el2.tag in (TEI + "s", "s")]
    if sentences:
        return _clean(" ".join("".join(s.itertext()) for s in sentences))
    return _clean("".join(el.itertext()))


LOST_MARKS = "[Note from the literature tool: check marks were lost in extraction: which row has which setting is unknown.]"
_CHECK_MARK = re.compile(r"check[\s-]?marks?|\u2713|\u2714", re.I)


def from_tei(xml: bytes) -> tuple[list[tuple[str, str, str]], list[str]]:
    """GROBID TEI (OpenAlex structured copy) -> [(section, text, kind)], section names in order.

    A table whose caption names check marks and which has empty cells lost its marks (GROBID keeps text only):
    its text gets LOST_MARKS after the caption, so nobody reads an empty cell as "not used"."""
    root = ET.fromstring(xml)
    out, sections = [], []
    abstract = root.find(f".//{TEI}profileDesc/{TEI}abstract")
    if abstract is not None:
        for p in abstract.iter(TEI + "p"):
            if _text_of(p):
                out.append(("Abstract", _text_of(p), "abstract"))
    body = root.find(f".//{TEI}text/{TEI}body")
    if body is not None:
        for div in body.iter(TEI + "div"):
            head = div.find(TEI + "head")
            name = _clean(((head.get("n") or "") + " " + "".join(head.itertext())) if head is not None else "") or "Text"
            paras = [_text_of(p) for p in div.findall(TEI + "p")]
            paras = [p for p in paras if p]
            if name not in sections:
                sections.append(name)
            out += [(name, p, "body") for p in paras]
        for fig in body.iter(TEI + "figure"):
            head = fig.find(TEI + "head")
            desc = fig.find(TEI + "figDesc")
            label = _clean("".join(head.itertext())).rstrip(" .,") if head is not None else ""
            cells = [[_clean("".join(c.itertext())) for c in r.iter(TEI + "cell")] for r in fig.iter(TEI + "row")]
            cells = [r for r in cells if any(r)]
            rows = [" | ".join(r) for r in cells]
            if fig.get("type") == "table" and rows:
                # a table: its caption plus its cells, row by row (cells joined by " | ", rows by " ; ")
                name = label or "Table"
                caption = _text_of(desc) if desc is not None else ""
                width = max(len(r) for r in cells)
                lost = (_CHECK_MARK.search(label + " " + caption)
                        and any(len(r) < width or not all(r) for r in cells))
                head = " ".join(x for x in (caption, LOST_MARKS if lost else "") if x)
                out.append((name, (head + " " if head else "") + " ; ".join(rows), "table"))
                if name not in sections:
                    sections.append(name)
            elif desc is not None and _text_of(desc):
                out.append((f"{label or 'Figure'} caption", _text_of(desc), "caption"))
    return out, sections


def from_jats(xml: bytes) -> tuple[list[tuple[str, str, str]], list[str]]:
    """JATS XML (Springer Nature open access) -> [(section, text, kind)], section names."""
    root = ET.fromstring(xml)
    article = root if root.tag == "article" else root.find(".//article")
    if article is None:
        raise ValueError("no article in the JATS reply")
    out, sections = [], []
    for ab in article.findall(".//front//abstract"):
        for p in ab.iter("p"):
            if _clean("".join(p.itertext())):
                out.append(("Abstract", _clean("".join(p.itertext())), "abstract"))

    def walk(sec, prefix):
        title = sec.find("title")
        label = sec.find("label")
        name = _clean(" ".join(x for x in [(label.text if label is not None else ""),
                                            ("".join(title.itertext()) if title is not None else "")] if x)) or prefix
        if name not in sections:
            sections.append(name)
        for child in sec:
            if child.tag == "p" and _clean("".join(child.itertext())):
                out.append((name, _clean("".join(child.itertext())), "body"))
            elif child.tag == "sec":
                walk(child, name)
            elif child.tag in ("fig", "table-wrap"):
                cap = child.find("caption")
                lab = child.find("label")
                if cap is not None and _clean("".join(cap.itertext())):
                    out.append(((_clean(lab.text) if lab is not None and lab.text else "Figure") + " caption",
                                _clean("".join(cap.itertext())), "caption"))

    body = article.find("body")
    if body is not None:
        for sec in body.findall("sec"):
            walk(sec, "Text")
        loose = [p for p in body.findall("p") if _clean("".join(p.itertext()))]
        out += [("Text", _clean("".join(p.itertext())), "body") for p in loose]
    return out, sections


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_HEADING = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?|[IVX]{1,4}\.)\s+[A-Z][A-Za-z0-9 ,\-:&/()]{2,70}$")
_REFERENCES = re.compile(r"^(?:\d{1,2}\.?\s+)?(References|Bibliography|REFERENCES|Acknowledg(e)?ments?)\s*$")


def pdf_pages(data: bytes) -> list[str]:
    """Text of each page. Needs pypdf (pip install pypdf); raises ValueError without it."""
    if not data.startswith(b"%PDF"):
        raise ValueError("not a PDF")
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ValueError("pypdf is not installed, so PDFs cannot be read (pip install pypdf)") from None
    try:
        # NFKC turns ligatures such as "\ufb01" back into plain letters, so words can be matched
        return [unicodedata.normalize("NFKC", p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages]
    except Exception as e:  # broken or encrypted PDF
        raise ValueError(f"PDF could not be read: {type(e).__name__}") from None


def from_pdf_pages(pages: list[str]) -> tuple[list[tuple[str, str, str, int]], list[str]]:
    """PDF pages -> [(section, text, kind, page)], section names. Headings are found by their numbering."""
    out, sections, section = [], [], "Text"
    para: list[str] = []
    para_page = 1

    def flush():
        if para:
            text = _clean(" ".join(para))
            if not (section == "Text" and _EMAIL.search(text)):  # title block with author addresses
                out.append((section, text, "body", para_page))
            para.clear()

    for page_no, page in enumerate(pages, 1):
        for raw in page.splitlines():
            line = raw.strip()
            if _REFERENCES.match(line):
                flush()
                return _merge_short(out), sections
            if _HEADING.match(line) and len(line.split()) <= 10:
                flush()
                section = line
                sections.append(section)
                continue
            if not line:
                flush()
                continue
            if not para:
                para_page = page_no
            # join line-break hyphens, as in the skill's norm_text
            if para and para[-1].endswith("-") and line[:1].islower():
                para[-1] = para[-1][:-1] + line
            else:
                para.append(line)
            if line.endswith((".", ":", "?")) and sum(len(p.split()) for p in para) > 120:
                flush()
        flush()
    return _merge_short(out), sections


def _merge_short(items):
    """PDF text often breaks every line: merge pieces under 40 words with the next one of the same section."""
    merged = []
    for it in items:
        if merged and merged[-1][0] == it[0] and len(merged[-1][1].split()) < 40:
            prev = merged.pop()
            merged.append((prev[0], prev[1] + " " + it[1], prev[2], prev[3]))
        else:
            merged.append(it)
    return merged


_NUMBER = re.compile(r"^((?:\d{1,2}\.)*\d{1,2})\.?\s")


def parent_map(sections: list[str]) -> dict[str, tuple]:
    """Enclosing sections of each heading, from the headings in reading order.

    Numbered papers: "3.1.2 X" -> ("3 Results", "3.1 Y"). Unnumbered papers that write main headings in
    capitals (RESULTS, METHODS): a mixed-case heading belongs to the capital heading before it."""
    numbered = {}
    for name in sections:
        m = _NUMBER.match(name)
        if m:
            numbered.setdefault(m.group(1), name)
    caps = [n for n in sections if n.isupper() and len(n) > 3]
    mixed = [n for n in sections if not n.isupper()]
    out, current_cap = {}, None
    for name in sections:
        m = _NUMBER.match(name)
        if m:
            parts = m.group(1).split(".")
            out[name] = tuple(numbered[".".join(parts[:i])] for i in range(1, len(parts)) if ".".join(parts[:i]) in numbered)
        elif name in ("Text", "Abstract"):
            out[name] = ()
        elif caps and mixed:
            if name.isupper() and len(name) > 3:
                current_cap = name
                out[name] = ()
            else:
                out[name] = (current_cap,) if current_cap else ()
    return out


def build(paper_key: str, items, settings: Settings, sections: list[str] | None = None) -> list[Passage]:
    """Number the pieces, drop skipped sections, split long ones (verbatim, at sentence ends if possible).
    ``sections`` (all headings in reading order) lets a passage know its enclosing sections."""
    parents_of = parent_map(sections if sections else list(dict.fromkeys(it[0] for it in items)))
    passages, n, seen = [], 0, set()
    for it in items:
        section, text, kind = it[0], it[1], it[2]
        page = it[3] if len(it) > 3 else None
        if kind == "table" and not settings.include_tables:
            continue
        parents = parents_of.get(section, ())
        if any(s in name.lower() for s in settings.skip_sections for name in (section,) + parents):
            continue
        key = " ".join(tokens(text))
        if key in seen:  # GROBID sometimes repeats a figure caption as body text
            continue
        seen.add(key)
        for chunk in _split_long(text, 250):
            n += 1
            passages.append(Passage(f"{paper_key}/P{n}", section, page, chunk, kind, parents))
    return passages


def _split_long(text: str, max_words: int) -> list[str]:
    """Split at sentence ends; a piece that is still too long (tables, formulas) is cut every max_words words."""
    if len(text.split()) <= max_words:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text)
    pieces = []
    for sent in sentences:
        words = sent.split()
        pieces += [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)] if len(words) > max_words else [sent]
    chunks, cur = [], []
    for piece in pieces:
        if cur and len(" ".join(cur + [piece]).split()) > max_words:
            chunks.append(" ".join(cur))
            cur = []
        cur.append(piece)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


# ------------------------------------------------------------------ ranking

_STOP = set("""a an and are as at be been by can could did do does for from had has have how i if in into is it its
of on or our over should so such than that the their them then there these they this those to under up was we were
what when where which while who whom why will with would you your use used using paper study work""".split())


def tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in _STOP or len(w) < 2:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]  # light plural folding: "losses" -> "losse", "images" -> "image"
        out.append(w)
    return out


def section_list(sections: list[str], max_chars: int = 70) -> list[str]:
    """Section names for the model: no placeholders, no tables, overlong names cut."""
    out = []
    for name in sections:
        if name in ("Text", "Abstract") or re.match(r"^(Table|Figure|Fig\.)\s*\d", name):
            continue
        out.append(name if len(name) <= max_chars else name[: max_chars - 3].rstrip() + " [cut]")
    return out


def first_figure(passages: list[Passage]) -> str | None:
    """Passage id of the first figure caption in reading order (table captions do not count). An id, not a
    section name: figures without a label all share the name "Figure caption"."""
    return next((p.pid for p in passages
                 if p.kind == "caption" and not re.match(r"^tables?\b", p.section, re.I)), None)


def section_weight(p: Passage, settings: Settings, first_figure: str | None = None) -> float:
    """Weight of a passage's section (settings.section_weight). The passage's own section decides; if its
    name matches no entry, the nearest enclosing section does. A name matches an entry when one of its words
    starts with it ("Results", "Methodology"), so "Stable" is not a table. If one name matches several
    entries, the highest weight counts. An abstract or a table counts by its kind, the caption of the first
    figure (``first_figure``: its passage id) as Abstract."""
    w = settings.section_weight
    if p.kind in ("abstract", "table") and p.kind in w:
        return w[p.kind]
    if first_figure is not None and p.kind == "caption" and p.pid == first_figure and "abstract" in w:
        return w["abstract"]
    for name in (p.section,) + tuple(reversed(p.parents)):
        low = (name or "").lower()
        found = [v for k, v in w.items() if re.search(r"\b" + re.escape(k), low)]
        if found:
            return max(found)
    return 1.0


def rank(passages: list[Passage], question: str, settings: Settings, section: str | None = None,
         k1: float = 1.5, b: float = 0.75) -> tuple[list[Passage], str]:
    """Best passages for the question (BM25 x section weight). Returns (passages, note for the model)."""
    note = ""
    pool = passages
    if section:
        wanted = section.lower().strip()
        pool = [p for p in passages if any(wanted in name.lower() for name in (p.section,) + p.parents)]
        if not pool:
            pool, note = passages, f'No section matches "{section}", so the whole paper was searched.'
    q = tokens(question or "")
    docs = [tokens(p.section + " " + p.text.replace(LOST_MARKS, "")) for p in pool]   # the tool's note is no evidence
    if not pool:
        return [], note
    if not q:
        return pool[: settings.passages_per_read], note or "No question given: passages are in reading order."
    avg = sum(len(d) for d in docs) / len(docs) or 1.0
    df = Counter(w for d in docs for w in set(d))
    n = len(docs)
    fig1 = first_figure(passages)
    scored = []
    for p, d in zip(pool, docs):
        tf = Counter(d)
        score = 0.0
        for w in set(q):
            if w in tf:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                score += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
        scored.append((score * section_weight(p, settings, fig1), p))
    order = sorted(range(len(scored)), key=lambda i: (-scored[i][0], i))
    best = [scored[i][1] for i in order if scored[i][0] > 0][: settings.passages_per_read]
    if not best:
        return pool[: settings.passages_per_read], note or "No passage shares a word with the question: passages are in reading order."
    return best, note


def fit_words(passages: list[Passage], max_words: int) -> list[Passage]:
    """Keep whole passages, best first, until the word budget is used. Text is never cut or changed."""
    kept, used = [], 0
    for p in passages:
        w = len(p.text.split())
        if used + w > max_words:
            continue
        kept.append(p)
        used += w
    return kept
