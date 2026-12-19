"""3.12 training data: screenshots of the bench with DOM truth (allowed for training only; the agent never reads the DOM).
Each view gets: the official gui_elements (type, label, box) and, for every [data-act|data-val|data-in] element, its id and box.
Twins must be running (python collect.py --start keeps them alive). Layout seeds here are >= 100000; the scored test uses seed*100+k.
Usage: python collect.py --gui sem --n 100 --first 100000 --out data"""
import argparse, json, os, sys, time; from pathlib import Path
sys.path.insert(0, str(Path.home() / "mic-agents/MLM3_Challenges"))
if os.environ.get("MLM3"): sys.path.insert(0, os.environ["MLM3"])
import numpy as np; from PIL import Image
from mlm3 import gui_agent as ga
JS = r"""() => { const o=[]; for (const el of document.querySelectorAll("[data-act],[data-val],[data-in],[data-menu]")) {
 const s=getComputedStyle(el); if (s.visibility==="hidden"||s.display==="none"||+s.opacity===0) continue; const b=el.getBoundingClientRect(); if (b.width<3||b.height<3) continue;
 const x0=Math.max(b.left,0),y0=Math.max(b.top,0),x1=Math.min(b.right,innerWidth),y1=Math.min(b.bottom,innerHeight); if (x1-x0<3||y1-y0<3) continue; let n=0;
 for (const [fx,fy] of [[.5,.5],[.25,.5],[.75,.5],[.5,.25],[.5,.75]]) { const h=document.elementFromPoint(x0+fx*(x1-x0),y0+fy*(y1-y0)); if (h&&(h===el||el.contains(h)||h.contains(el))) n++; }
 if (!n) continue; const k=el.dataset.act?"act":el.dataset.val?"val":el.dataset.in?"in":"menu"; o.push({id:k+":"+el.dataset[k],on:el.classList.contains("on"),text:(el.value||el.innerText||"").trim().slice(0,60),b:[b.left,b.top,b.right,b.bottom]}); } return o; }"""
def ids(b):
    f = b.frame().frame_element().bounding_box(); out = []
    for e in b.frame().evaluate(JS):
        x0, y0, x1, y1 = e["b"]; c = [max(x0 + f["x"], f["x"], 0), max(y0 + f["y"], f["y"], 0), min(x1 + f["x"], f["x"] + f["width"], 1600), min(y1 + f["y"], f["y"] + f["height"], 1000)]
        if c[2] - c[0] >= 3 and c[3] - c[1] >= 3: out.append(dict(id=e["id"], on=e["on"], text=e["text"], bbox=[round(v, 1) for v in c]))
    return out
def shot(b, out, name, meta):
    im = b.screen.screenshot(); el, ac = ga.gui_elements(b), ids(b); Image.fromarray(im).save(out / f"{name}.png"); json.dump(dict(meta, elements=el, ids=ac), open(out / f"{name}.json", "w")); return el
def views(b, out, name, rng, meta, nv):
    s = b.screen; el = shot(b, out, f"{name}_0", meta); maxi = False
    for v in range(1, nv):
        try:
            r = rng.random()
            if r < .22: t = [e for e in el if e["type"] == "title_bar"][-1]["bbox"]; s.double_click(t[0] + 60, (t[1] + t[3]) / 2); maxi = not maxi
            elif r < .5: s.scroll(*[(120, 600), (800, 500), (1480, 600)][rng.integers(3)], dy=float(rng.choice([-1, 1, 1]) * rng.integers(150, 900)))
            elif r < .72:
                m = [e for e in el if e["type"] == "menu_item"]; w = [e for e in m if e["label"] == "View"]
                if m: e = (w[0] if w and len(m) < 14 and rng.random() < .55 else m[rng.integers(len(m))])["bbox"]; s.click((e[0] + e[2]) / 2, (e[1] + e[3]) / 2)
            elif r < .8:                                   # press a control: other read-outs, states and pop-ups
                t = [e for e in el if e["type"] == "button" and e["bbox"][1] > 30]; e = t[rng.integers(len(t))]["bbox"]; s.click((e[0] + e[2]) / 2, (e[1] + e[3]) / 2)
            elif r < .93:
                t = [e for e in el if e["type"] == "title_bar"]; e = t[rng.integers(len(t))]["bbox"]; x, y = e[0] + 40, (e[1] + e[3]) / 2; s.drag(x, y, x + rng.integers(-350, 350), max(5, y + rng.integers(-200, 250)))
            else:
                t = [e for e in el if e["type"] in ("tab", "checkbox", "dropdown")]
                if t: e = t[rng.integers(len(t))]["bbox"]; s.click((e[0] + e[2]) / 2, (e[1] + e[3]) / 2)
            s.wait(.5); el = shot(b, out, f"{name}_{v}", dict(meta, view=v))
        except Exception as ex: print("view failed", name, v, repr(ex)[:120], flush=True)
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--gui"); p.add_argument("--n", type=int, default=10); p.add_argument("--first", type=int, default=100000); p.add_argument("--out", default="data"); p.add_argument("--views", type=int, default=8); p.add_argument("--start", nargs="*"); a = p.parse_args()
    if a.start:
        P = ga.start_twins(a.start); print("twins up", [q.pid for q in P], flush=True)
        while all(q.poll() is None for q in P): time.sleep(5)
        sys.exit("a twin stopped")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); wait = ga.time
    for seed in range(a.first, a.first + a.n):
        if (out / f"{a.gui}_{seed}_0.json").exists(): continue
        rng = np.random.default_rng(seed); level = int(rng.integers(1, 3)); kind = ga.GUIS[a.gui]["kind"]; layout = "random" if rng.random() < .85 else str(rng.choice(ga.LAYOUTS[kind][:-1]))
        pl = ga.PLACEMENTS[rng.integers(3)] if rng.random() < .6 else (int(rng.integers(-300, 80)), int(rng.integers(0, 80))); t = time.time(); b = None
        try:
            b = ga.Bench(a.gui, pl, True, layout, seed, level)
            if rng.random() < .6: t1 = time.time(); ga.prepare(ga.Checker(b)); b.screen.wait(2); print("prepared", f"{time.time()-t1:.0f}s", flush=True)   # as the test does: beam on, specimen in
            views(b, out, f"{a.gui}_{seed}", rng, dict(gui=a.gui, seed=seed, level=level, layout=layout, placement=pl), a.views)
        except Exception as ex: print("failed", seed, repr(ex)[:200], flush=True)
        finally:
            if b: b.close()
        print(a.gui, seed, layout, level, f"{time.time()-t:.0f}s", flush=True)
