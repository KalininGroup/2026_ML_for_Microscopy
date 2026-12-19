# summary.md -> packaging/summary.pdf (letter, 0.75 in margins, 10.5 pt) to check the two-page limit.
#   uv run --with markdown python packaging/topdf.py
import pathlib, subprocess
import markdown

R = pathlib.Path(__file__).resolve().parents[1]
css = ("@page{size:letter;margin:0.75in}body{font-family:Calibri,Arial;font-size:10.5pt;line-height:1.25}"
       "img{width:80%;display:block;margin:auto}img[alt='Figure 2']{width:100%}h1{font-size:16pt;margin:0 0 4pt}h2{font-size:12pt;margin:8pt 0 2pt}"
       "p,li{margin:2pt 0}")
body = markdown.markdown((R / "summary.md").read_text(encoding="utf-8"))
html = R / "packaging" / "summary.html"
html.write_text(f'<html><head><meta charset="utf-8"><base href="{R.as_uri()}/"><style>{css}</style></head>'
                f"<body>{body}</body></html>", encoding="utf-8")
subprocess.run([r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "--headless", "--disable-gpu",
                "--no-pdf-header-footer", f"--print-to-pdf={R / 'packaging' / 'summary.pdf'}", html.as_uri()])
