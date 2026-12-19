# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["playwright", "pillow"]
# ///
"""Opens the sample in the Chrome or Edge that is on this computer, and uses it: uv run shared/app/test_browser.py [msedge] [folder for pictures]

Only for what test_app.py cannot see: does the page draw, does it answer a click. Our automatic checks on Windows and Linux run it."""
import os, pathlib, subprocess, sys, tempfile
from playwright.sync_api import sync_playwright

# The ruler. On each screen, for a window of 1280 and one of 1920: what should stand on one line does, to half a pixel. Only for what was once wrong
RULER = """() => {
  const all = (s) => [...document.querySelectorAll(s)].filter((x) => x.getClientRects().length), odd = [];
  const word = (x) => { const r = document.createRange(), w = document.createTreeWalker(x, 4); while (w.nextNode()) if (w.currentNode.data.trim()) { r.selectNodeContents(w.currentNode); return r.getBoundingClientRect(); } return x.getBoundingClientRect(); };
  const same = (name, l) => { if (l.length && Math.max(...l) - Math.min(...l) > .5) odd.push(`${name}: ${l.map((x) => x.toFixed(1)).join(', ')}`); };
  const left = (s) => all(s).map((x) => word(x).left), box = (s, side) => all(s).map((x) => x.getBoundingClientRect()[side]);
  same('the page and the window', [document.body.getBoundingClientRect().width, document.documentElement.clientWidth]);
  const head = all('.heads > span'), row = all('#list li .row')[0];
  if (head.length && row) [[0, '.thumb'], [1, '.id'], [2, '.cell:nth-of-type(2)'], [3, '.cell:nth-of-type(3)'], [4, '.cell:nth-of-type(4)']].forEach(([i, s]) => { const x = row.querySelector(s), t = i && [...x.childNodes].find((n) => n.tagName !== 'SMALL'); if (i > 1) { const g = document.createRange(); g.selectNode(t); same(`column ${i + 1} of the list`, [word(head[i]).left, g.getBoundingClientRect().left]); } else same(`column ${i + 1} of the list`, [word(head[i]).left, i ? word(x).left : x.getBoundingClientRect().left]); });
  all('.menu[open] .sheet').forEach((m) => same('a menu', [...m.querySelectorAll('h2, b, p')].filter((x) => x.getClientRects().length).map((x) => word(x).left)));
  if (all('.answers.pick').length) { same('A and the answers under it', [left('.answers.pick b')[0], ...left('.others.finer .btn')]); same('the keys', [box('.answers.pick kbd', 'right')[1], ...box('.others.finer kbd', 'right')]); }
  same('the panel', [...left('.panel .head, .panel .head + p, #scores h3, #scores summary, #scores .one-score, .panel .part:last-child h3'), ...box('#scores .scale .line, #scores .rank', 'left')]);
  same('the cards of the lab page', all('.picks b').map((x) => word(x).top));
  same('the lab page', [...left('.connect h1'), ...box('.flow > :first-child, .steps, .agent, .more > *', 'left')]); same('its right edge', box('.flow > :last-child, .steps, .agent', 'right')); same('the steps', [...left('.steps h2 button > span:nth-child(2)'), ...box('.in > *', 'left')]); same('the boxes of the loop', all('.flow > div:not(.thru) b').map((x) => word(x).top));
  same('the page Export', [...left('.exports h1, .exports h2'), ...box('.exports .opts, .exports .choice, #ex-past .card', 'left')]); same('its right edge', box('.exports aside, #ex-past .card', 'right')); same('its ticks', box('.exports .opts > label:not(.checked-only) > input', 'left')); same('its cards', [box('.exports .opts', 'top')[0], ...box('.exports aside', 'top')]);
  same('the three ways in', all('.way b').map((x) => word(x).top)); same('the first page', [...left('.hero h1, .hero p, .welcome footer p'), ...box('.way:first-child', 'left')]); same('its right edge', box('.way:last-child, .hero figure', 'right'));
  if (!document.querySelector('.case')) same('the last word at the top', [word([...document.querySelectorAll('.top a, .top summary')].at(-1)).right, document.documentElement.clientWidth - 25]);
  return odd; }"""

channel, out = (sys.argv[1:] + ["chrome", "shots"][len(sys.argv) - 1:])[:2]
pathlib.Path(out).mkdir(parents=True, exist_ok=True)
tool = subprocess.Popen(["uvx", "--from", str(pathlib.Path(__file__).parent), "grounded", "demo", "--no-browser", "--port", "0"], stdout=subprocess.PIPE, encoding="utf-8", env={**os.environ, "XDG_CONFIG_HOME": (mine := tempfile.mkdtemp())})
try:
    address = next(line for line in tool.stdout if "open at" in line).split()[-1]
    with sync_playwright() as p:
        page, odd = (b := p.chromium.launch(channel=channel)).new_page(viewport={"width": 1280, "height": 800}), []
        page.on("pageerror", lambda e: odd.append(str(e))); page.on("console", lambda m: m.type == "error" and odd.append(m.text))
        state = lambda: page.request.get(address + "api/state").json()
        wrong = []
        def ruler(name):
            for size in ({"width": 1920, "height": 1080}, {"width": 1280, "height": 800}):
                page.set_viewport_size(size); page.wait_for_timeout(200); wrong.extend(f"{name}, {size['width']} px, {x}" for x in page.evaluate(RULER))
        page.goto(address)
        for _ in range(300):
            if state()["run"]["status"] == "finished" and (seen := page.evaluate("document.images.length && [...document.images].every((i) => i.naturalWidth)")):
                break
            page.wait_for_timeout(300)
        assert seen, "the inbox shows no pictures"
        page.wait_for_timeout(1500); page.screenshot(path=f"{out}/inbox.png"); ruler("inbox")
        wide = page.evaluate("() => { const was = RUN; RUN = { ...RUN, status: 'running', done: 3, total: 20, current: ['x'], quiet: 0, mine: true }; strip(); const w = document.querySelector('#live .working').getBoundingClientRect().width; RUN = was; strip(); return w; }")
        assert wide > 600, f"the strip of a run in progress is {wide:.0f} pixels wide"
        page.locator(".modes > summary").click(); ruler("menu .modes"); page.locator(".modes > summary").click()
        page.locator(".btn.main:visible").first.click(); page.wait_for_timeout(1500); page.screenshot(path=f"{out}/question.png"); ruler("question")
        page.keyboard.press("u"); page.wait_for_timeout(1000); page.screenshot(path=f"{out}/answered.png")
        said = [says for c in state()["cases"] for says in c["said"].get("flags", {}).values()]
        # the result, and its error map: grey, and red is the only colour in it
        page.locator("#now").click(); page.wait_for_timeout(600); page.locator("[data-look=error]").click(); page.wait_for_timeout(300); page.screenshot(path=f"{out}/result.png"); ruler("result"); assert page.locator(".doubt .bar i").count() == 3, "the scale of the error map"  # nothing, half of the two others, both
        other = page.evaluate("""() => { const c = document.querySelector('.zoom canvas'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 0; i < d.length; i += 4) n += Math.abs(d[i + 1] - d[i + 2]) > 24; return n; }""")
        # every image of the sample opens with a result in words
        for c in [c for c in state()["cases"] if c["status"] == "done"]:
            page.goto(f"{address}#/case/{c['id']}"); page.wait_for_function("id => document.querySelector('.top h1')?.textContent === id && document.querySelector('.panel .head')?.textContent && !document.querySelector('.waiting')", arg=c["id"], timeout=15000)
        page.goto(f"{address}#/case/img_0034"); page.locator("[data-worth]", has_text="1").first.wait_for(timeout=15000); assert page.locator("[data-worth]").first.inner_text() in ("1", "0.9"), "the value of a place"
        # an export: the numbers follow the ticks, and when it is made it is in the list, with nothing new after it. No window is opened on this computer
        page.route("**/api/show", lambda r: r.fulfill(json={"ok": True})); page.goto(f"{address}#/"); page.locator("#export").click(); big = page.locator(".exports aside .big").first; big.wait_for(timeout=15000); n = int(big.inner_text().split()[0]); assert n > 5
        page.locator("[data-ex='use:train']").click(); page.locator(".exports .checked-only").wait_for(timeout=5000); ruler("export"); page.locator(".exports .checked-only").click(); page.wait_for_function("n => parseInt(document.querySelector('.exports aside .big').textContent) < n", arg=n, timeout=5000)
        page.locator("[data-ex='use:software']").click(); page.wait_for_function("n => parseInt(document.querySelector('.exports aside .big').textContent) === n", arg=n, timeout=5000); page.locator("#ex-go").click(); page.locator(".past", has_text=f"{n} images, all").wait_for(timeout=20000)
        assert page.locator("[data-ex='since:last']").is_checked() and page.locator("#ex-go").is_disabled() and "Nothing changed" in page.locator(".exports aside").inner_text(); page.locator("[data-ex='since:days']").click(); page.wait_for_function("() => !document.querySelector('#ex-go').disabled", timeout=5000); ruler("export, days"); page.screenshot(path=f"{out}/export.png")
        # the other screens: nothing lies over their buttons (trial: would this click arrive?)
        page.goto(address.replace("sample/", "")); [page.locator(".way").nth(i).click(trial=True, timeout=5000) for i in range(3)]; ruler("start"); page.screenshot(path=f"{out}/start.png")
        page.goto(address.replace("sample/", "#/open")); page.locator("#choose").click(trial=True, timeout=5000); page.locator("#folder").click(); page.wait_for_selector("#there button", timeout=5000); ruler("open"); page.screenshot(path=f"{out}/open.png")
        page.locator("#folder").fill(str(pathlib.Path(__file__).resolve().parent / "mask_inbox/sample")); page.locator("#look").click(); page.locator(".opening h1", has_text="20 images in sample").wait_for(timeout=15000)
        page.locator("[data-kind=lamella]").click(); page.locator("#begin.main", has_text="Judge 20 images").wait_for(timeout=15000); ruler("folder found"); page.screenshot(path=f"{out}/found.png")
        fold = page.locator("#place > summary").inner_text().strip(); assert fold == "Results go into its folder results", fold
        page.locator(".brand").click(); page.locator(".hero h1").wait_for(timeout=5000)  # the name leads to the first page
        page.goto(address.replace("sample/", "#/connect")); page.locator("[data-place=network]").click(timeout=5000); page.locator("#turn-on .main").click(trial=True, timeout=5000); page.screenshot(path=f"{out}/connect.png"); page.locator("[data-place=else]").click(); ruler("lab page")
        # the whole way there: connect, send a sample image, and see its decision. The loop for the talk is not in an installed tool, so it is not offered
        assert not page.locator("#watch").count(); page.locator("[data-place=here]").click(); page.locator("[data-kind=lamella]").click(); page.locator("#kept-in > summary").click(); page.locator("#lab-folder").fill(f"{mine}/images"); page.locator("#turn-on .main").click()
        page.locator("#send-sample").click(timeout=20000); page.locator("#heard-line", has_text="sample-1 is accepted").wait_for(timeout=60000); assert page.locator(".thru.on").count() == 2; page.locator("#message > summary").click(); assert '"outcome": "accept"' in page.locator("#heard").inner_text(); ruler("lab page, a decision"); page.screenshot(path=f"{out}/heard.png")
        page.locator("[data-step='1']").click(); page.locator("[data-place=network]").click(); ruler("lab page, where"); page.locator("[data-step='3']").click(); page.locator("[data-get=call]").click(); page.locator("#lab-save .main").click(trial=True, timeout=5000); ruler("lab page, an address")
        # the lab's own software fetches that decision and sends the image itself: the page turns into how it goes
        root = address.replace("sample/", ""); assert page.request.get(root + "cases/sample-1").json()["event"] == "decided" and not page.locator(".how").count()
        at = pathlib.Path(__file__).resolve().parent / "mask_inbox/sample"; some = lambda p: {"name": "x.tif", "mimeType": "image/tiff", "buffer": (at / p / "img_0004.tif").read_bytes()}
        page.locator("h1").click(); assert page.request.post(root + "cases", multipart={"case": "mine", "image": some("images"), "model_1": some("masks/model_1"), "model_2": some("masks/model_2")}).status == 202
        page.locator(".how h2", has_text="Connected").wait_for(timeout=15000); assert "mine" in page.locator("#last-in").inner_text(); ruler("lab page, connected"); page.screenshot(path=f"{out}/connected.png")
        page.goto(address.replace("sample/", "docs/")); page.wait_for_selector("#page h1"); page.screenshot(path=f"{out}/docs.png")
        assert said == ["unsure"] and not odd and not wrong and not other, "\n".join(map(str, (said, odd, f"{other} pixels of the error map are not grey or red", *wrong)))
        print("ok ", channel, b.version); b.close()
finally:
    tool.terminate()
