"""Turn the two summaries into two-page PDFs with headless Chrome.

Usage: python docs/build_pdf.py
"""
import html
import pathlib
import re
import subprocess
import tempfile

DOCS = pathlib.Path(__file__).resolve().parent
REPO = "https://github.com/ayodejiades/contactpoint"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
WIDTH = {"ringing": 78, "errors": 86, "compression": 100, "rebuild": 80, "flagged": 100}
CSS = """@page{size:A4;margin:13mm 15mm}
body{font:9.8pt/1.33 Helvetica,Arial,sans-serif;color:#111;margin:0}
h1{font-size:15pt;margin:0 0 2px}h2{font-size:11pt;margin:9px 0 3px;break-after:avoid}
p{margin:0 0 5px}.by{color:#444;margin-bottom:7px}a{color:#111}h2.brk{break-before:page;margin-top:0}ol{margin:0 0 5px;padding-left:16px}
img{display:block;margin:3px auto 5px;break-inside:avoid}
table{border-collapse:collapse;margin:3px 0 6px;width:100%}td,th{border:1px solid #bbb;padding:2px 5px;text-align:left}"""


def inline(s):
    s = html.escape(s, quote=False)

    def link(m):
        url = m[2] if m[2].startswith("http") else f"{REPO}/blob/main/docs/{m[2]}"
        return f'<a href="{url}">{m[1]}</a>'

    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s, flags=re.S)
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, s)


def convert(text):
    out = []
    for block in re.split(r"\n\s*\n", text.strip()):
        image = re.fullmatch(r"!\[.*?\]\((.*?)\)", block)
        if block.startswith("#"):
            level = len(block) - len(block.lstrip("#"))
            title = block.lstrip('# ')
            brk = ' class="brk"' if title.startswith("Real curves") else ""
            out.append(f"<h{level}{brk}>{inline(title)}</h{level}>")
            if level == 1:
                out.append('<p class="by">Ayodeji Adesegun, Nigerian University of Technology and Management. '
                           f'Code: <a href="{REPO}">{REPO.removeprefix("https://")}</a></p>')
        elif image:
            path = (DOCS / image[1]).resolve()
            out.append(f'<img src="{path.as_uri()}" style="width:{WIDTH[path.stem]}%">')
        elif block.startswith("1. "):
            items = re.split(r"(?m)^\d+\. ", block)[1:]
            out.append("<ol>" + "".join(f"<li>{inline(' '.join(i.split()))}</li>" for i in items) + "</ol>")
        elif block.startswith("|"):
            rows = [r.strip().strip("|").split("|") for r in block.splitlines() if not set(r) <= set("|-: ")]
            out.append("<table>" + "".join(
                "<tr>" + "".join(f"<{'th' if i == 0 else 'td'}>{inline(c.strip())}</{'th' if i == 0 else 'td'}>"
                                 for c in row) + "</tr>" for i, row in enumerate(rows)) + "</table>")
        else:
            out.append(f"<p>{inline(' '.join(block.splitlines()))}</p>")
    return f"<!doctype html><meta charset='utf-8'><style>{CSS}</style>" + "".join(out)


for name in ("1.15_summary", "1.14_summary"):
    with tempfile.TemporaryDirectory() as tmp:
        page = pathlib.Path(tmp, "page.html")
        page.write_text(convert((DOCS / f"{name}.md").read_text()))
        pdf = DOCS / f"{name}.pdf"
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={tmp}/profile", f"--print-to-pdf={pdf}", page.as_uri()],
                       check=True, capture_output=True, timeout=120)
        print(pdf.name)
