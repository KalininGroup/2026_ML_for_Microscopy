"""Did it really focus?  An agent for the UCF browser TEM (challenge 3.22).

It works like a person at the page: it presses keys and looks at the picture. It never reads the focus number, the
defocus display or the simulator's internals. Loop: LOOK -> CHECK (is it really in focus?) -> FIX -> LOOK again.

  python agent.py                     healthy start: find focus and prove it
  python agent.py --height 60         the specimen sits 60 nm too high
  python agent.py --sabotage 40 24    someone has secretly mis-set the stigmator (nm, nm)
"""
import argparse, io, json, os, time
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
import edge_checker as ec

VIEW = {"x": 487, "y": 147, "width": 397, "height": 397}      # camera picture inside the F8 window, 1600 x 900 page
MAG_PRESSES = 7                                               # 500 kx / 1.1^7 = 257 kx: the whole particle fits
NM_PER_SCREEN_PIXEL = 0.04 * 1.1 ** MAG_PRESSES * 256 / VIEW["width"]
FOCUS_STEP, STIG_STEP, TARGET, NUDGE = 5, 2, -60, -40         # nm per key press; nm; nm

class Page:
    def __init__(s, page, out): s.p, s.out, s.log, s.n, s.t0 = page, out, [], 0, time.time()
    def note(s, kind, **k):
        s.log.append(dict(t=round(time.time() - s.t0, 1), step=kind, **k)); print(s.log[-1], flush=True)
        json.dump(s.log, open(f"{s.out}/log.json", "w"), indent=1)
    def press(s, key, n=1):
        for _ in range(n): s.p.keyboard.press(key); time.sleep(.3)
    def turn(s, knob, up, down, presses):                      # bind a knob by its letter, turn it, release it
        s.press(knob); time.sleep(.5); s.press(up if presses > 0 else down, abs(presses)); time.sleep(.4); s.press("Escape"); time.sleep(.4)
    def look(s, name, settle=6):
        time.sleep(settle); s.n += 1
        s.p.screenshot(path=f"{s.out}/{s.n:02d}_{name}.png", timeout=120000)
        return np.asarray(Image.open(io.BytesIO(s.p.screenshot(clip=VIEW, timeout=120000))).convert("L"), float)

def check(pg, lib):
    """Two looks, 40 nm apart, then the image-only verdict."""
    a = pg.look("look"); pg.turn("f", "w", "s", NUDGE // FOCUS_STEP); b = pg.look("nudge"); pg.turn("f", "w", "s", -NUDGE // FOCUS_STEP)
    m = ec.measure([(a, NM_PER_SCREEN_PIXEL, 0), (b, NM_PER_SCREEN_PIXEL, NUDGE)], lib); v = ec.verdict(m, TARGET)
    pg.note("check", verdict=v, **({k: round(x, 2) for k, x in m.items()} if m else {})); return m, v

def run(page, url, out, sabotage=(0, 0), tries=5, height=0):
    os.makedirs(out, exist_ok=True); pg = Page(page, out); lib = dict(np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "edge_library.npz")))
    page.set_viewport_size({"width": 1600, "height": 900}); page.goto("about:blank"); page.goto(url); time.sleep(25)
    pg.press("F1"); time.sleep(1); pg.press("F8"); time.sleep(1)
    pg.turn("m", "w", "s", -MAG_PRESSES); pg.turn("e", "w", "s", 3); pg.note("setup", controls="MAG, EXPOSURE")
    if any(sabotage):
        for (u, d), nm in zip((("w", "s"), ("d", "a")), sabotage): pg.turn("o", u, d, round(nm / STIG_STEP))
        pg.note("SABOTAGE (the agent is not told)", stig_nm=list(sabotage))
    if height:                                                # Alt = fine: 10 nm of stage height per press
        pg.press("z"); time.sleep(.5); pg.press("Alt+w" if height > 0 else "Alt+s", round(abs(height) / 10)); time.sleep(.4); pg.press("Escape")
        pg.note("SABOTAGE (the agent is not told)", height_nm=height)
    naive = TARGET // FOCUS_STEP; pg.turn("f", "w", "s", naive); pg.note("dial focus", presses=naive, comment="a naive agent would stop here and claim success")
    for i in range(tries):
        m, v = check(pg, lib)
        if v == "in focus": pg.note("DONE", claim="in focus, proven from the image"); return True, pg.log
        if v == "cannot tell": pg.note("STOP", claim="cannot tell from this picture, and says so"); return False, pg.log
        fx, fy = [-round(m[k] / STIG_STEP) for k in ("a1x", "a1y")]; ff = round((TARGET - m["defocus"]) / FOCUS_STEP)
        if fx: pg.turn("o", "w", "s", fx)
        if fy: pg.turn("o", "d", "a", fy)
        if ff: pg.turn("f", "w", "s", ff)
        pg.note("fix", stig_x_presses=fx, stig_y_presses=fy, focus_presses=ff)
    pg.note("STOP", claim="could not reach focus, and says so"); return False, pg.log

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--url", default="https://cab-ucf.github.io/tem/#03-au-hrtem"); ap.add_argument("--out", default="run")
    ap.add_argument("--sabotage", nargs=2, type=float, default=(0, 0)); ap.add_argument("--height", type=float, default=0); ap.add_argument("--show", action="store_true"); ap.add_argument("--chrome", action="store_true", help="use the Chrome already installed on this computer"); ap.add_argument("--cdp"); a = ap.parse_args()
    with sync_playwright() as p:
        b = p.chromium.connect_over_cdp(a.cdp) if a.cdp else p.chromium.launch(headless=not a.show, channel="chrome" if a.chrome else None,
            args=[] if a.show else ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])  # no graphics card needed
        page = b.contexts[0].pages[0] if a.cdp else b.new_page(); ok, _ = run(page, a.url, a.out, a.sabotage, height=a.height)
        raise SystemExit(0 if ok else 1)
