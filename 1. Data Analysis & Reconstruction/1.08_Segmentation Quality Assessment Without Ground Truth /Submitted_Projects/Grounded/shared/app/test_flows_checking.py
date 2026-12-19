# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["playwright", "numpy", "tifffile", "imagecodecs", "mrcfile>=1.5", "pillow", "scipy", "scikit-image"]
# ///
"""Checking images and taking the results, as a person does it: uv run shared/app/test_flows_checking.py [chrome, msedge, or the path of a browser]

Walks the flows that matter most, in a browser, with the real tool as a process of its own. After every step the lists on
the page, the tables and the folder approved must say the same, and a saved mask must be what was on the screen, pixel by pixel. The judge is a small one of its own, so another
version of ours changes nothing here. It stops at the first flow that fails, and says its number. About a minute and a half. It ends by itself after three."""
import base64, csv, io, os, shutil, sys, threading, time, zipfile
import numpy as np
import tifffile
from PIL import Image
from playwright.sync_api import expect, sync_playwright
import test_flows_folder as base
from test_flows_folder import LIMIT, SAMPLE, TMP, Tool, flow

base.ENV["SSH_CONNECTION"] = "x"  # so it offers downloads, and never opens a folder window on this computer
ASKS, YES = ("img_0022", "img_0147", "img_0169"), ("img_0004", "img_0007", "img_0018")  # what the judge below says about them. The first of YES only in two of the three modes
JUDGE = """import numpy as np  # the mask that differs most comes first, so there is something to ask
def judge(image, masks, object, spacing=None):
    wrong = [np.mean([m != o for o in masks if o is not m] or [m < 0], 0) for m in masks]
    v = {1: ("review",) * 3, 2: ("review", "accept", "accept"), 3: ("accept",) * 3}[int(image[0, 0])]
    return {"masks": [{"rank_score": w.mean(), "quality": 1 - w.mean(), "map": w if len(masks) > 1 else None, "pillars": {"image_fit": {"score": 1 - w.mean(), "reason": "x"}, "physics": None, "disagreement": None}} for w in wrong],
            "verdict": dict(zip(("cautious", "balanced", "lenient"), v)), "why": "x"}
"""


def put(folder, name, source, says, masks=(1, 2, 3), shake=0):
    """One image of the sample under this name. says: what the judge will say about it."""
    for part in ("images", *(f"masks/model_{k}" for k in masks)):
        a = tifffile.imread(SAMPLE / part / f"{source}.tif").copy()
        if part == "images":
            a = np.clip(a + np.random.default_rng(shake).normal(0, 3, a.shape) * bool(shake), 0, 255).astype(a.dtype); a[0, 0] = says
        (folder / part).mkdir(parents=True, exist_ok=True); tifffile.imwrite(folder / part / f"{name}.tif", a, compression="zlib")


def walk(context, page):
    judge = TMP / "judge.py"; judge.write_text(JUDGE); f = TMP / "images to check"
    for n, id in enumerate(ASKS + YES):
        put(f, id, id, 1 if id in ASKS else 2 if id == YES[0] else 3)
    tool = Tool(f, "--object", "lamella", "--judge", f"{judge}:judge"); tool.done()
    case = lambda id: next(c for c in tool.ask("state")["cases"] if c["id"] == id)
    head, approved = page.locator(".panel .head"), f / "results/approved"
    route = lambda: page.evaluate("Object.fromEntries(ALL.map((c) => [c.id, route(c)]))")

    def until(what, of, secs=15):
        end = time.monotonic() + secs
        while not of():
            assert time.monotonic() < end, what
            page.wait_for_timeout(100)

    def press(sel, page=page):  # a press only counts when the screen has been there for a moment
        page.wait_for_timeout(450); (page.keyboard.press(sel) if len(sel) == 1 else page.locator(sel).first.click()); page.wait_for_timeout(150)

    def go(hash, page=page):
        page.evaluate("(h) => { if (location.hash === h) render(); else location.hash = h; }", hash); page.wait_for_function("!document.querySelector('.frame.waiting')")

    def screen(page=page):
        """The class of each pixel of the mask that is on the screen. The image is grey, so a colour says it."""
        if page.locator("[data-look=mask]").is_visible():
            page.locator("[data-look=mask]").click()
        page.wait_for_timeout(1100)  # what was corrected lights up first
        a = np.array(Image.open(io.BytesIO(base64.b64decode(page.evaluate("document.querySelector('.zoom canvas').toDataURL()").split(",")[1]))).convert("RGB")).astype(float)
        way = lambda c: np.stack([c[..., 0] - c[..., 1], c[..., 1] - c[..., 2]], -1); u = way(a); size = np.linalg.norm(u, axis=-1)
        near = [u @ (v := way(np.array(c, float))) / np.linalg.norm(v) / np.maximum(size, 1e-9) for c in page.evaluate("COLOURS.classes.slice(0, shown.classes.length - 1)")]
        return np.where(size > 12, np.argmax(near, 0) + 1, 0)

    def all_(page=page):
        """Everything an undo must bring back."""
        return head.inner_text(), page.locator("#scores").inner_text(), page.locator(".foot").inner_text(), screen().tolist()

    def agree(**want):
        """The page, the tables and the folder say the same: E4, D1 and D3, after every step. want: what the lists must be."""
        def look():
            on, rows = route(), {r["case"]: r for r in csv.DictReader(open(f / "results/decisions.csv", encoding="utf-8"))}
            yes = {id for id, r in on.items() if r == "accept"}; table = {r["case"]: r for r in csv.DictReader(open(approved / "approved.csv", encoding="utf-8"))}
            return {"decisions.csv": {k: r["outcome"] for k, r in rows.items()} == on, "approved": {x.stem for x in approved.glob("*.tif")} == yes, "approved.csv": {k: (r["source"], r["corrected"] == "True", r["accepted_by"]) for k, r in table.items()} == {k: (rows[k]["source"], bool(rows[k]["corrected"]), rows[k]["decided_by"]) for k in yes},
                    "NOT-COMPLETE.txt": (approved / "NOT-COMPLETE.txt").exists() == ("review" in on.values()), "the corrected masks": {x.relative_to(f / "results").as_posix() for x in (f / "results").glob("corrected/**/*.tif")} == {r["corrected"] for r in rows.values()} - {""},
                    "the masks themselves": all((f / "results" / rows[k]["corrected"] if rows[k]["corrected"] else f / "masks" / rows[k]["source"] / f"{k}.tif").read_bytes() == (approved / f"{k}.tif").read_bytes() for k in yes),
                    "the lists": not any(on.get(k) != v for k, v in want.items())}
        end, seen = time.monotonic() + 10, {}
        while time.monotonic() < end:
            try:
                if all((seen := look()).values()):
                    return
            except (OSError, KeyError) as e:  # a file that is being replaced this moment
                seen = {repr(e): False}
            page.wait_for_timeout(150)
        raise AssertionError(f"These do not agree with the page: {[k for k, v in seen.items() if not v]}. The page: {route()}. Wanted: {want}")

    def draw(x, y, page=page):
        press("#missed", page); b = page.locator(".frame").bounding_box(); x, y = b["x"] + b["width"] * x, b["y"] + b["height"] * y
        page.mouse.move(x, y); page.mouse.down(); [page.mouse.move(x + a, y + c, steps=6) for a, c in ((60, 0), (60, 40), (0, 40), (0, 4))]; page.mouse.up()

    def undone(id):
        c = case(id); return not c["said"].get("flags") and not c["said"].get("spots")

    with flow("C1"):
        page.goto(tool.url); page.locator("#head .main", has_text="Start checking").wait_for(); agree(**dict.fromkeys(ASKS, "review"), **dict.fromkeys(YES, "accept"))
        first = tool.ask("state")["run"]["queue"][0]; press("#head .main"); assert page.url.endswith(f"#/case/{first}/check"); page.locator(".question").wait_for()
    id = next(c["id"] for c in tool.ask("state")["cases"] if c["id"] in ASKS and sum(x["sure"] and x["others"] is not None for x in c["masks"][c["order"][0]]["flags"]) > 1)
    with flow("C2"):
        go(f"#/case/{id}"); before, best = all_(), case(id)["order"][0]; place = case(id)["masks"][best]["flags"][0]
        picked = set()
        for key in "ab":  # one of them is the mask, the other one corrects it
            go(f"#/case/{id}/check"); page.locator("[data-ab]").first.wait_for(); press(key); page.locator(".last", has_text=f"You chose {key.upper()}").wait_for()
            picked.add(next(iter(case(id)["said"]["flags"].values()))); assert page.locator("[data-ab]").count() and page.locator('[data-pick="1"]').get_attribute("aria-current") == "true", "the next place did not come"; press("#undo"); assert undone(id)
        assert picked == {"mask", "others"}, picked
    with flow("C4"):
        go(f"#/case/{id}"); assert all_() == before, "after Undo answer it is not as before"
        go(f"#/case/{id}/check"); press("a"); press("b"); page.reload(); page.wait_for_function("!document.querySelector('.frame.waiting')"); go(f"#/case/{id}")
        page.locator("[data-back]").nth(1).wait_for()  # both answers are in the list. Counted before the list is drawn, there are none
        for n in reversed(range(page.locator("[data-back]").count())): press("[data-back]"); until("an answer was not taken back", lambda: page.locator("[data-back]").count() == n)
        go(f"#/case/{id}"); assert undone(id) and all_() == before, "after taking back answers of long ago it is not as before"
    with flow("C4, pressed twice quickly"):
        c = case(id); keys = [f"{best}:{k}" for k in range(3)]; left = lambda: sorted(case(id)["said"].get("flags", {}))
        def three():  # answers, the list of them, and where their buttons are
            assert tool.ask("say", {"lines": [{"kind": "answer", "case": id, "files": c["files"], "judge": c["judge"], "mask": best + 1, "place": k + 1, "says": "unsure"} for k in range(3)]}) == {"ok": True}
            go("#/"); go(f"#/case/{id}"); page.locator("[data-back]").nth(2).wait_for(); page.wait_for_timeout(600); return [(b["x"] + 8, b["y"] + 8) for b in (page.locator("[data-back]").nth(k).bounding_box() for k in range(3))]
        at = three(); page.mouse.click(*at[0]); page.locator("[data-back]").nth(2).wait_for(state="detached"); page.mouse.click(*at[0]); page.wait_for_timeout(700); assert left() == keys[1:], f"the list moved up, and the second click took back another answer: {left()} are left"
        three(); page.evaluate("() => { const real = ask; ask = async (what, x) => { if (what === 'say') await new Promise((r) => setTimeout(r, 900)); return real(what, x); }; }")  # a slow computer
        page.mouse.click(*at[0]); page.wait_for_timeout(200); page.mouse.click(*at[2]); until(f"one of two was lost without a word: {left()}", lambda: left() == keys[1:2], 8); page.reload(); page.locator("[data-back]").wait_for(); press("[data-back]"); until("the last one was not taken back", lambda: undone(id))
    with flow("C15, answers"):
        two = context.new_page(); two.set_default_timeout(15000); two.goto(f"{tool.url}#/case/{id}"); two.locator(".panel .head").wait_for(); was = two.locator(".panel .head").inner_text()
        go(f"#/case/{id}/check")
        for _ in range(30):
            if not page.locator(".question").count(): break
            f_ = case(id)["masks"][best]["flags"][page.evaluate("+document.querySelector('[data-pick][aria-current=true]').dataset.pick")]
            press("a" if page.locator("[data-ab]").count() else str(f_["says"]))
        now = head.inner_text(); assert now != was
        two.locator(".panel .head", has_text=now).wait_for(timeout=6000); assert (screen() == screen(two)).all(), "the two windows show two masks"
    with flow("C5"):
        if page.locator("#again").count() and not page.locator("#missed").count():  # what the answers moved to the top has places of its own
            press("#again")
            for _ in range(30): page.locator(".question").count() and press("a" if page.locator("[data-ab]").count() else "2")
        k = page.evaluate("+document.querySelector('[data-mask][aria-checked=true]').dataset.mask"); draw(.3, .3); press("3"); draw(.33, .33); press("4"); press('[data-pin="s:1"]'); press("1")
        seen, n = screen(), len(tool.ask("state")["run"]["queue"]); assert page.locator("[data-do=corrected]").count(), "no corrections to accept"; press("y"); page.locator(".note", has_text="with your corrections").wait_for()
        agree(**{id: "accept"}); got = tifffile.imread(approved / f"{id}.tif"); assert (got == seen).all(), f"{(got != seen).sum()} pixels of the saved mask were not on the screen"
        assert (got != tifffile.imread(f / f"masks/model_{k + 1}/{id}.tif")).any() and len(tool.ask("state")["run"]["queue"]) == n - 1; assert id not in page.url and page.locator("#left", has_text=f"{n - 1} left").count(), "the next image did not come"
        two.locator(".panel .head", has_text="You accepted").wait_for(timeout=6000)
    with flow("C8, after a correction, and back"):
        go(f"#/case/{id}"); press("[data-do='segment again']"); agree(**{id: "reject"}); press("#note-do"); agree(**{id: "accept"}); assert (tifffile.imread(approved / f"{id}.tif") == seen).all()
    with flow("C7, the next day"):
        tool.stop(); tool = Tool(f, "--judge", f"{judge}:judge"); tool.done(); page.goto(tool.url); page.locator("#list li").first.wait_for(); agree(**{id: "accept"})
        go(f"#/case/{id}"); press("#reopen"); page.locator(".route.review").wait_for(); agree(**{id: "review"}); assert (screen() == seen).all() and case(id)["said"]["flags"], "the answers are gone"
        two.goto(f"{tool.url}#/case/{YES[0]}"); two.locator(".route.accept").wait_for()
    with flow("C12"):
        mine = next(x for x in ASKS if x != id); go(f"#/case/{mine}"); press("[data-mask]:not([aria-checked=true])"); m = page.evaluate("+document.querySelector('[data-mask][aria-checked=true]').dataset.mask"); press("y"); agree(**{mine: "accept"})
        assert (approved / f"{mine}.tif").read_bytes() == (f / f"masks/model_{m + 1}/{mine}.tif").read_bytes(), "C6: not the mask that was chosen"
        go("#/"); press(".modes > summary"); press("[data-mode=cautious]"); agree(**{YES[0]: "review", mine: "accept", YES[1]: "accept"}); two.locator(".route.review").wait_for(timeout=6000)  # also in the other window (C15)
        press("[data-mode=balanced]"); agree(**{YES[0]: "accept", mine: "accept"}); page.keyboard.press("Escape")
    with flow("C10"):
        go(f"#/case/{YES[1]}"); draw(.5, .5); press("3" if not (tifffile.imread(f / f"masks/model_1/{YES[1]}.tif") == 3).any() else "1"); page.locator(".route.review").wait_for(); agree(**{YES[1]: "review"})
    with flow("C14"):
        go("#/"); done = lambda: sum(bool(c["said"].get("outcome")) for c in tool.ask("state")["cases"]); n = done(); go(f"#/case/{id}"); page.wait_for_timeout(450)
        [page.keyboard.down("y") for _ in range(20)]; page.keyboard.up("y"); page.wait_for_timeout(500); [page.keyboard.press("y") for _ in range(5)] if done() == n else None; page.wait_for_timeout(500); assert done() == n + 1, f"a held key decided about {done() - n} images"
        press("#note-do"); page.wait_for_timeout(450); page.locator("[data-do='image again']").dblclick(); page.wait_for_timeout(500); assert done() == n + 1, f"a double click decided about {done() - n} images"; agree(**{id: "reject"})
    with flow("C9"):
        go("#/"); g = f / f"images/{id}.tif"; g.write_bytes(g.read_bytes()); press("[data-tab=reject]"); page.locator("#list", has_text="The same files came again").wait_for(timeout=15000); agree(**{id: "reject"})
        put(f, id, ASKS[2], 1); until("the new files were not judged by themselves", lambda: "outcome" not in case(id)["said"]); tool.done(); page.wait_for_function("RUN.status === 'finished'"); agree(**{id: "review"})
    def export(use, since):
        """What somebody gets who presses Export: {name in the zip file: what it holds}."""
        go("#/"); go("#/export"); page.locator("#ex-go").wait_for()
        for x in (f"use:{use}", f"since:{since}"):
            page.locator(f"[data-ex='{x}']").evaluate("(e) => e.click()"); page.wait_for_function("(x) => ex.x && ex.rev === sync.rev && !ex.busy && (x[0] === 'u' || ex.since === x.slice(6))", arg=x); page.wait_for_timeout(300)
        n = int(page.locator("#ex-now div.big").inner_text().split()[0])
        with page.expect_download(timeout=20000) as d: page.locator("#ex-go:enabled").click()
        z = zipfile.ZipFile(d.value.path()); out = {x.split("/", 1)[1]: z.read(x) for x in z.namelist()}; rows = list(csv.DictReader(io.StringIO(out["decisions.csv"].decode()))); assert len(rows) == n, f"the page said {n} images and the file has {len(rows)}"
        return out, rows

    together = {}
    def take(out, rows):  # whoever takes one export after the other has what is in approved
        for r in rows:
            together.pop(r["case"], None); together.update({r["case"]: out[r["file"]]} if r["file"] else {})
        assert together == {x.stem: x.read_bytes() for x in approved.glob("*.tif")}, "the exports together are not what is accepted now"
    with flow("D2"):
        out, rows = export("software", "all"); take(out, rows); assert {r["case"]: r["outcome"] for r in rows} == {k: v for k, v in route().items() if v != "review"}
        pictures = {x.split("/")[1] for x in export("look", "all")[0] if x.endswith(".png")}; assert pictures == {f"{r['case']}.png" for r in rows}, pictures
    with flow("D3, D6, D7"):
        go(f"#/case/{mine}"); press("#reopen"); press("[data-do='segment again']"); agree(**{mine: "reject"}); go("#/export"); page.locator("#ex-past", has_text="1 decision changed since").wait_for()
        out, rows = export("software", "last"); assert [(r["case"], r["outcome"], r["change"]) for r in rows] == [(mine, "reject", "taken back")], rows; take(out, rows)
    with flow("C13"):
        for _ in range(6):
            if not (q := tool.ask("state")["run"]["queue"]): break
            go(f"#/case/{q[0]}"); press("[data-do='image again']"); until("not decided", lambda: q[0] not in tool.ask("state")["run"]["queue"])
        page.locator("#head h1", has_text="Nothing needs you").wait_for(); agree(); press("[data-tab=review]"); page.locator(".empty [data-approved]").wait_for()
        put(f, "late", ASKS[0], 1); page.locator("#list li", has_text="late").wait_for(timeout=20000); agree(late="review"); page.locator("#head .main").wait_for()
        tool.stop()
    with flow("C11"):
        f = TMP / "one scene"; approved = f / "results/approved"; ids = [f"s{n}" for n in range(5)]; [put(f, x, ASKS[0], 1, masks=(1,), shake=n + 1) for n, x in enumerate(ids)]
        tool = Tool(f, "--object", "lamella", "--judge", f"{judge}:judge"); tool.done(); page.goto("about:blank"); page.goto(f"{tool.url}#/case/s0"); page.locator(".foot [data-do=accept]").wait_for(); press("y"); page.wait_for_function("location.hash === '#/series/s0'")
        page.locator("#take:enabled").wait_for(); press("y"); assert route()["s1"] == "review", "a key accepted a series"; press("[data-n='0'] input"); out = page.evaluate("beside.all[0].c.id"); press("#take"); agree(**{x: "review" if x == out else "accept" for x in ids})
        back = next(x for x in ids[1:] if x != out); go(f"#/case/{back}"); press("#reopen"); agree(**{x: "review" if x in (out, back) else "accept" for x in ids})
        tool.stop(); shutil.rmtree(f / "results"); tool = Tool(f, "--object", "lamella", "--judge", f"{judge}:judge"); tool.done(); page.goto("about:blank"); page.goto(f"{tool.url}#/case/s0"); page.locator(".foot [data-do=accept]").wait_for(); press("y"); page.locator("#take:enabled").wait_for(); press("n"); page.locator(".case").wait_for()
        two.goto(f"{tool.url}#/case/s1"); two.locator(".foot [data-do=accept]").wait_for(); press("y", two); two.locator(".note", has_text="accepted").wait_for(); assert "/series/" not in two.url, "Not now was asked again in another window"; two.close()


if __name__ == "__main__":
    clock = threading.Timer(LIMIT, base.over); clock.daemon = True; clock.start()
    which, bad = (sys.argv[1:] or ["chrome"])[0], None
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(**({"executable_path": which} if os.sep in which else {"channel": which}))
            context = browser.new_context(viewport={"width": 1280, "height": 800}, bypass_csp=True, accept_downloads=True); page = context.new_page(); page.set_default_timeout(15000); expect.set_options(timeout=15000)
            odd = []; context.on("weberror", lambda e: odd.append(str(e.error)))
            try:
                walk(context, page); assert not odd, odd
            except Exception as e:
                bad = e; print(f"BAD {base.now}: {type(e).__name__} {str(e)[:900]}\nThe page: {page.url}\n{page.locator('#app').inner_text(timeout=2000)[:600] if page.url != 'about:blank' else ''}", flush=True)
                if os.environ.get("TRACE"): raise
            browser.close()
    finally:
        [t.p.kill() for t in Tool.all if t.p.poll() is None]
        shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(f"Failed: flow {base.now}" if bad else 0)
