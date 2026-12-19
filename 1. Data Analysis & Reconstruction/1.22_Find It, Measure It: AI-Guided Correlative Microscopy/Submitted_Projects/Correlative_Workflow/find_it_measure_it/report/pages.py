"""Final HTML pages: the results index and the check of links, anchors, and figures on all pages."""

import json
from html.parser import HTMLParser
from pathlib import Path

from find_it_measure_it.report.texts import ENVIRONMENT, FILES

TITLE = "Find It, Measure It: results of the three samples"


class Page(HTMLParser):
    """The ids, links (href) and images (src) of a page."""

    def __init__(self, text: str):
        super().__init__(convert_charrefs=True)
        self.ids, self.links, self.images = set(), [], []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.add(a["id"])
        if tag == "a":
            self.links.append(a.get("href") or "")
        if tag == "img":
            self.images.append(a.get("src") or "")


def check(output: Path) -> list[str]:
    """Walks the pages from index.html: each href and src is relative and exists within output; with #id, the id
    exists in the target page; each figure in the comparison appears on its sample page, with the PNG beside it.
    Returns the problems, empty when all is well."""
    root = output.resolve()
    loaded, queue, problems = {}, [], []

    def page(rel: str) -> Page:
        if rel not in loaded:
            loaded[rel] = Page((root / rel).read_text(encoding="utf-8"))
            queue.append(rel)
        return loaded[rel]

    page("index.html")
    while queue:
        rel = queue.pop(0)
        for target in loaded[rel].links + loaded[rel].images:
            file, _, anchor = target.partition("#")
            if not target or ":" in file or file.startswith(("/", "\\")):
                problems.append(f"{rel}: empty or absolute link: {target!r}")
                continue
            destination = ((root / rel).parent / file).resolve() if file else root / rel
            if not destination.is_relative_to(root) or not destination.is_file():
                problems.append(f"{rel}: {target} does not exist")
                continue
            key = destination.relative_to(root).as_posix()
            if destination.suffix == ".html":
                ids = page(key).ids
                if anchor and anchor not in ids:
                    problems.append(f"{rel}: #{anchor} does not exist in {key}")
    # each figure in the comparison, which are those listed in the three report.json, appears on its sample page
    c = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
    for s in c["sections"]:
        for a, cell in s["samples"].items():
            for f in cell["figures"]:
                if f["svg"].removeprefix(f"{a}/") not in page(f"{a}/report.html").images:
                    problems.append(f"{a}/report.html: missing figure {f['svg']}")
                if not (root / f["png"]).is_file():
                    problems.append(f"missing {f['png']}")
    return problems


def save(output: Path, documents: list[dict]) -> list[dict]:
    """Writes output/index.html from the re-read comparison.json and checks all pages; problem is ValueError."""
    c = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    html = ENVIRONMENT.get_template("index.html.j2").render(c=c, title=TITLE, documents=documents, files=list(FILES))
    (output / "index.html").write_text(html, encoding="utf-8")
    problems = check(output)
    if problems:
        raise ValueError("pages with problems:\n" + "\n".join(problems))
    return [{"file": "index.html", "title": TITLE}]
