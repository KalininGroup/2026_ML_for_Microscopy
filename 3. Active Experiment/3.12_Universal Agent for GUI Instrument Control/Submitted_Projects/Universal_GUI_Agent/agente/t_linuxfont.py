"""Tries tasks with the fonts a Linux server has (no Segoe UI / Tahoma / Consolas), to reproduce Linux-only failures on Windows.

    python t_linuxfont.py <gui> <layout_seed> <level> <font: dejavu|arial|none> task[:arg] ...
e.g. python t_linuxfont.py tem200 202610 1 dejavu change_beam_diameter:2
Only the page's fonts change (a style added to the GUI page, as a Linux browser would draw it); the agent is the same."""
import base64, os, sys, time, traceback
from pathlib import Path

import numpy as np
import banco
from mlm3 import gui_agent as ga
import my_agent as A

gui, lseed, level, font = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
tasks = sys.argv[5:]
SANS = ["Segoe UI", "Tahoma", "Verdana", "Arial", "MS Sans Serif", "Helvetica Neue", "Helvetica", "Arial Narrow",
        "IBM Plex Sans Condensed", "IBM Plex Sans"]
MONO = ["IBM Plex Mono", "Menlo", "Consolas", "Courier New"]


def css():
    if font == "none":
        return ""
    if font == "arial":                                     # a server with Liberation fonts: Arial's metrics everywhere
        src_s, src_m = "local('Arial')", "local('Courier New')"
    else:                                                   # a server with only DejaVu (conda's fonts)
        import matplotlib
        ttf = Path(matplotlib.__file__).parent / "mpl-data/fonts/ttf"
        enc = lambda f: "url(data:font/ttf;base64,%s)" % base64.b64encode((ttf / f).read_bytes()).decode()
        src_s, src_m = enc("DejaVuSans.ttf"), enc("DejaVuSansMono.ttf")
    out = ["@font-face{font-family:'%s';src:%s}" % (n, src_s) for n in SANS]
    out += ["@font-face{font-family:'%s';src:%s}" % (n, src_m) for n in MONO]
    return "\n".join(out)


procs = banco.start_twins([gui])
try:
    b = ga.Bench(gui, ga.PLACEMENTS[lseed % 10], True, "random", lseed, level)   # as in the test: placement k for layout ...k
    style = css()
    if style:
        b.frame().add_style_tag(content=style)
        b.page.wait_for_timeout(1500)
    if os.environ.get("SLOW"):                                  # a slow computer: the page's CPU N times slower
        b.page.context.new_cdp_session(b.page).send("Emulation.setCPUThrottlingRate", {"rate": float(os.environ["SLOW"])})
    c = ga.Checker(b)
    info = {"instrument": b.kind, "level": level}
    rng = np.random.default_rng(lseed)
    ga.prepare(c)                                               # once, as in the test
    if os.environ.get("WATCH"):                                 # print every change of the magnification (read through the API)
        import threading

        def watch():
            last = None
            while True:
                try:
                    v = c.m.optics.magnification.value.nominal
                    if v != last:
                        print(time.strftime("%H:%M:%S"), "WATCH magnification", v, flush=True)
                        last = v
                except Exception:
                    pass
                time.sleep(0.3)
        threading.Thread(target=watch, daemon=True).start()
    for t in tasks:
        name, _, a = t.partition(":")
        arg = float(a) if a else None
        if name == "apimag":                                    # starting point set through the API (the test's side)
            mags = list(c.m.optics.magnification.available_values)
            c.m.optics.magnification.value = min(mags, key=lambda v: abs(v.nominal / arg - 1))
            b.screen.wait(3)
            print("API magnification set to", c.mag(), flush=True)
            continue
        st = c.setup(name)
        res, t0 = None, time.time()
        try:
            if name == "mag":                                   # one API call: m.optics.magnification.value = arg
                arg = ["m.optics.magnification.value = %d" % arg]
                st["sequence"] = [("mag", float(arg[0].split("=")[1]))]
                name = "run_api_sequence"
                res = A.run_api_sequence(b.screen, info, arg)
            elif name == "calls":                               # the API calls in CALLS (a JSON list), checked as the test does
                import json, re
                arg, exp = json.loads(os.environ["CALLS"]), []
                for cl in arg:
                    if "magnification" in cl:
                        exp.append(("mag", float(cl.split("=")[1])))
                    elif "defocus" in cl:
                        exp.append(("focus", c.tem_defocus() + float(cl.split("+=")[1])))
                    elif "relative_move" in cl:
                        dx, dy = map(float, re.findall(r"=(-?[\d.e+-]+)", cl))
                        x, y = c.stage_um()
                        exp.append(("stage", (x + dx * 1e6, y + dy * 1e6)))
                    elif "column_valves" in cl:
                        c.m.vacuum.column_valves.close()
                        exp.append(("valve", None))
                    else:
                        exp.append(("acquire", ga._gallery(b)))
                st["sequence"], name = exp, "run_api_sequence"
                b.screen.wait(1.5)
                res = A.run_api_sequence(b.screen, info, arg)
            elif name == "run_api_sequence":
                calls, exp = c.sequence(rng)
                st["sequence"] = exp
                b.screen.wait(1.5)
                arg, res = calls, A.run_api_sequence(b.screen, info, calls)
            elif arg is not None:
                res = getattr(A, name)(b.screen, info, arg)
            else:
                res = getattr(A, name)(b.screen, info)
        except Exception:
            traceback.print_exc(limit=-3)
        b.screen.wait(1)
        print(gui, lseed, "L%d" % level, font, name, arg, "->", res, c.check(name, st, arg, res), "%.0fs" % (time.time() - t0), flush=True)
    b.close()
finally:
    for p in procs:
        p.terminate()
