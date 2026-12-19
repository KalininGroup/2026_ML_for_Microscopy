"""3.22 probe: drive https://cab-ucf.github.io/tem/ headless (system Chrome via playwright), keyboard only, screenshots."""
import io, pathlib, sys, time
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

OUT = pathlib.Path(__file__).resolve().parent.parent / "out"
URL = "https://cab-ucf.github.io/tem/" + (sys.argv[1] if len(sys.argv) > 1 else "#03-au-hrtem")
logs = []

def shot(page, name):
    b = page.screenshot(); (OUT / name).write_bytes(b)
    return np.asarray(Image.open(io.BytesIO(b)).convert("L"), dtype=float)

def diff(a, b):
    return float((np.abs(a - b) > 8).mean() * 100)

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True, args=["--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.on("console", lambda m: logs.append(f"{m.type}: {m.text[:200]}"))
    page.on("pageerror", lambda e: logs.append(f"pageerror: {str(e)[:200]}"))
    t0 = time.perf_counter()
    page.goto(URL, wait_until="load", timeout=120000)
    page.wait_for_selector("#loading", state="detached", timeout=120000)
    print(f"[load] {URL} ready in {time.perf_counter()-t0:.1f} s (loading overlay removed)")
    print("[dom] ", page.evaluate("""() => ({elements: document.querySelectorAll('*').length,
        body: [...document.body.children].map(e => e.tagName + (e.id ? '#' + e.id : '')),
        canvas: [document.getElementById('tem').width, document.getElementById('tem').height],
        inputs: document.querySelectorAll('input,button,select,textarea,[role]').length,
        hash: location.hash,
        gl: (() => { const c = document.createElement('canvas'); return !!c.getContext('webgl2'); })(),
        globals: Object.keys(window).filter(k => /tem|sim|wasm|egui/i.test(k))})"""))
    page.wait_for_timeout(3000)
    page.evaluate("document.getElementById('tem').focus()")
    a = shot(page, "tem322_0_start.png")
    print(f"[shot] start: mean gray {a.mean():.1f}, std {a.std():.1f}")
    steps = [("F7", "control panel"), ("F8", "camera image"), ("F1", "labels overlay"), ("F12", "session report")]
    prev = a
    for i, (key, what) in enumerate(steps, 1):
        page.keyboard.press(key); page.wait_for_timeout(1500)
        cur = shot(page, f"tem322_{i}_{key}.png")
        print(f"[key] {key} ({what}): {diff(prev, cur):.2f} % of pixels changed")
        prev = cur
    page.keyboard.press("F12"); page.keyboard.press("F1"); page.wait_for_timeout(800)
    base = shot(page, "tem322_5_before_focus.png")
    page.keyboard.press("f"); page.wait_for_timeout(300)
    for _ in range(25):
        page.keyboard.press("w"); page.wait_for_timeout(60)
    page.wait_for_timeout(2500)
    cur = shot(page, "tem322_6_after_focus_w25.png")
    print(f"[knob] F then W x25 (FOCUS knob): {diff(base, cur):.2f} % of pixels changed")
    page.keyboard.press("Escape"); page.keyboard.press("m"); page.wait_for_timeout(300)
    for _ in range(4):
        page.keyboard.press("w"); page.wait_for_timeout(150)
    page.wait_for_timeout(2500)
    cur2 = shot(page, "tem322_7_after_mag_w4.png")
    print(f"[knob] M then W x4 (MAG knob): {diff(cur, cur2):.2f} % of pixels changed")
    url = page.evaluate("document.getElementById('tem').toDataURL('image/png').length")
    print(f"[canvas] toDataURL length {url} (read-back of the WebGL canvas from JS)")
    print("[console]", len(logs), "messages;", [l for l in logs if not l.startswith("log")][:6])
    browser.close()
