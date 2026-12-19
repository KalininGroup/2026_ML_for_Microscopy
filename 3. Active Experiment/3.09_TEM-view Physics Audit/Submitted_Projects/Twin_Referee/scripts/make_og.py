"""Draws docs/court/og.png, the 1200 x 630 card that Slack, GitHub and others show when the court page is linked. The numbers
on it are computed from docs/court/data.js, like the page's own.

    python scripts/make_og.py          # needs playwright and a Chromium-based browser
"""
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COURT = ROOT / "docs" / "court"


def facts():
    s = (COURT / "data.js").read_text()
    d = json.loads(s[s.index("{"):s.rindex("}") + 1])
    broken = sum(v == "BROKEN" for v in d["audits"]["original"].values())
    false_acc = sum(any(a not in f["should_break"] for a in f["accused"]) for f in d["faults"])
    m1 = d["m1"]["summary"]
    return [f"{len(d['laws'])} laws of physics, set with their limits before testing; TEM-view as supplied breaks {broken}",
            f"{false_acc} false accusations in {len(d['faults'])} planted faults",
            f"An AI agent alone chose a working dose in {m1['unguarded']['success']} of {m1['unguarded']['runs']} runs; "
            f"with the referee, {m1['guarded']['success']} of {m1['guarded']['runs']}",
            f"{d['bond']['resolve']} of {d['bond']['sources']} sources re-checked live through Valency MCP Bond"]


def html():
    logo = (COURT / "logo.svg").read_text()
    lines = "".join(f"<li>{x}</li>" for x in facts())
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body {{ margin: 0; width: 1200px; height: 630px; background: #1d2433; color: #e8edf6;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
.wrap {{ padding: 70px 80px; display: flex; gap: 56px; align-items: center; height: 100%; box-sizing: border-box; }}
.logo svg {{ width: 250px; height: 250px; }}
.logo svg > circle:first-of-type {{ fill: #2a3552; }}
h1 {{ font-size: 66px; margin: 0; letter-spacing: -0.01em; color: #fff; }}
.sub {{ font-size: 24px; color: #b9c3d6; margin: 10px 0 26px; line-height: 1.3; }}
ul {{ margin: 0; padding: 0; list-style: none; font-size: 23px; line-height: 1.5; }}
li::before {{ content: "\\2713"; color: #4ade80; font-weight: 700; margin-right: 12px; }}
.foot {{ position: absolute; left: 80px; bottom: 34px; font-size: 19px; color: #8f9bb3; }}
</style></head><body><div class="wrap"><div class="logo">{logo}</div><div>
<h1>Twin Referee</h1><div class="sub">An AI agent audits a digital twin of an electron microscope.<br>Plain code gives the verdicts.</div>
<ul>{lines}</ul></div></div>
<div class="foot">Machine Learning for Microscopy Hackathon 3 &middot; challenge 3.9, TEM-view Physics Audit &middot; with the 3.7 calibration</div>
</body></html>"""


async def main(browser):
    from playwright.async_api import async_playwright
    tmp = COURT / "_og.html"
    tmp.write_text(html())
    try:
        async with async_playwright() as p:
            b = await p.chromium.launch(executable_path=browser) if browser else await p.chromium.launch()
            pg = await b.new_page(viewport={"width": 1200, "height": 630})
            await pg.goto(tmp.resolve().as_uri())
            await pg.wait_for_timeout(300)
            await pg.screenshot(path=str(COURT / "og.png"))
            await b.close()
    finally:
        tmp.unlink(missing_ok=True)
    print("wrote docs/court/og.png")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else None))
