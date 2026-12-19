# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["playwright", "numpy", "tifffile", "imagecodecs", "mrcfile>=1.5", "pillow", "scipy", "scikit-image"]
# ///
"""The first minutes, and a folder of their own, as a person does it: uv run shared/app/test_flows_folder.py [chrome, msedge, or the path of a browser]

Walks the flows that matter most, in a browser, with the real tool as a process of its own that is also killed and started again.
It stops at the first one that fails, and says its number. It has its own home folder, so it neither sees nor changes what you opened before. About a minute. It ends by itself after three."""
import contextlib, json, os, pathlib, shutil, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
import numpy as np
import tifffile
from playwright.sync_api import expect, sync_playwright

HERE, LIMIT = pathlib.Path(__file__).resolve().parent, int(os.environ.get("FLOWS_LIMIT", 180))  # GitHub's computers are slower
SAMPLE, NAMES = HERE / "mask_inbox/sample", sorted(f.name for f in (HERE / "mask_inbox/sample/images").iterdir())
TMP = pathlib.Path(tempfile.mkdtemp(prefix="flows-")).resolve()
with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); USUAL = s.getsockname()[1]  # in the place of the tool's usual port, as you may be using that one
ENV = {**os.environ, "HOME": str(TMP / "home"), "USERPROFILE": str(TMP / "home"), "APPDATA": str(TMP / "config"), "XDG_CONFIG_HOME": str(TMP / "config"), "PYTHONUTF8": "1"}
START = f"import sys; sys.path.insert(0, {str(HERE)!r}); from mask_inbox import cli, server; server.USUAL = {USUAL}; sys.exit(cli.main())"
now = "before the first one"


def over():
    print(f"BAD {now}: not done after {LIMIT} s in all", flush=True)
    [t.p.kill() for t in Tool.all]
    os._exit(1)


class Tool:
    all = []

    def __init__(self, *args):
        self.p = subprocess.Popen([sys.executable, "-c", START, *map(str, args), "--no-browser"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", env=ENV, cwd=TMP)
        self.all.append(self); self.said = []
        for line in self.p.stdout:  # ends with the process, and over() ends that
            self.said.append(line.strip())
            if "open at" in line:
                self.url = line.split()[-1]
                threading.Thread(target=lambda: [self.said.append(x.strip()) for x in self.p.stdout], daemon=True).start()
                break

    def ask(self, what, body=None):
        call = urllib.request.Request(f"{self.url}api/{what}", body and json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            return json.load(urllib.request.urlopen(call, timeout=20))
        except urllib.error.HTTPError as e:
            return json.load(e)

    def done(self):
        until = time.monotonic() + 60
        while time.monotonic() < until:
            if (s := self.ask("state"))["open"] and s["run"]["status"] != "running":
                return s
            time.sleep(.1)
        raise AssertionError(f"still judging after 60 s: {s['run']}")

    def decide(self, id, outcome="accept", mask=1, next_step=""):
        c = next(c for c in self.ask("state")["cases"] if c["id"] == id)
        assert self.ask("say", {"lines": [{"kind": "decision", "case": id, "files": c["files"], "judge": c["judge"], "outcome": outcome, "mask": mask, "next_step": next_step}]}) == {"ok": True}

    def stop(self, hard=False):
        self.p.kill() if hard else self.p.terminate()
        self.p.wait(20)


@contextlib.contextmanager
def flow(name):
    global now
    now, began = name, time.monotonic()
    yield
    print(f"ok  {name} ({time.monotonic() - began:.1f} s)", flush=True)


def some(name, n, change=lambda a: a):
    f = TMP / name
    for x in NAMES[:n]:
        for part in ("images", *(f"masks/model_{k}" for k in (1, 2, 3))):
            (f / part).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SAMPLE / part / x, f / part / x) if part == "images" else tifffile.imwrite(f / part / x, change(tifffile.imread(SAMPLE / part / x)), compression="zlib")
    return f


said = lambda s: {c["id"]: c["said"].get("outcome") or c["said"].get("held") for c in s["cases"] if c["said"].get("outcome") or c["said"].get("held")}
ats = lambda s: {c["id"]: c["at"] for c in s["cases"] if c["status"] == "done"}  # when each was judged


def walk(page, shot):
    h1, oops, begin, tip = page.locator(".opening h1"), page.locator("#oops"), page.locator("#begin"), page.locator(".tip")

    def choose(tool, text):  # type a path and press Open
        page.goto("about:blank"); page.goto(f"{tool.url}#/open"); page.locator("#folder").fill(str(text)); page.locator("#look").click()

    def judge(tool, folder, kind="lamella"):  # and then Judge, or Open
        choose(tool, folder); expect(h1).to_contain_text("image")
        if kind: page.locator(f"[data-kind={kind}]").click()
        if kind == "other": page.locator("#kind-name").fill("Nucleus")
        expect(begin).to_be_enabled(); says = begin.inner_text().strip(); begin.click(); expect(page.locator("#head h1")).to_be_visible(); return says, tool.done()

    with flow("A1: a second start says that the tool is running, and ends"):
        tool = Tool(); assert tool.url == f"http://127.0.0.1:{USUAL}/", tool.said
        two = Tool(); assert two.p.wait(20) == 0 and two.said == [f"The tool is running already, at {tool.url}"], two.said
    with flow("A2: the samples with the tour"):
        page.goto(tool.url); page.locator("#try.main").click(); expect(tip).to_contain_text("1 of 8"); expect(tip).to_contain_text("2 of 8", timeout=60000)
        page.locator("#tour-n").click(); expect(tip).to_contain_text("3 of 8")
    with flow("A3: back in the middle of the tour, and a reload"):
        page.go_back(); expect(tip).to_contain_text("The tour is still on"); page.go_forward(); expect(tip).to_contain_text("This one needs you")
        page.reload(); expect(tip).to_contain_text("3 of 8"); page.locator("#tour-x").click(); expect(tip).to_have_count(0); page.reload(); expect(page.locator(".top h1")).to_be_visible(); expect(tip).to_have_count(0); assert not page.evaluate("document.querySelector('#app').inert")
    with flow("A4: from any screen of the samples to a folder of their own"):
        for at in ("#/", "#/models", f"#/case/{NAMES[0][:-4]}"):
            page.goto(f"{tool.url}sample/{at}"); page.locator(".notice.sample a").click(); expect(page.locator("#choose")).to_be_visible(); assert page.url == f"{tool.url}#/open", page.url
        assert tool.ask("state")["open"] is False, "the samples are not their own work"

    f = some("Mes données/série é 1", 3); g = f.parent / "two"; shutil.copytree(f, g)
    with flow("B1: the folder window. A stand-in answers for it, as no program can press its buttons"):
        page.goto(f"{tool.url}#/open"); answer = {}; page.route("**/api/choose", lambda r: r.fulfill(json=answer))
        answer = {"closed": True}; page.locator("#choose").click(); expect(page.locator("#choose")).to_be_enabled(); expect(oops).to_be_hidden(); assert page.url.endswith("#/open")
        answer = {"none": True}; page.locator("#choose").click(); expect(oops).to_contain_text("Type the path")
        answer = {"folder": str(f)}; page.locator("#choose").click(); expect(h1).to_have_text("3 images in série é 1"); expect(page.locator(".opening")).to_contain_text("model_1, model_2 and model_3"); page.unroute("**/api/choose")
    with flow("E2: a reload stays at the folder, and Back leads to the choice"):
        page.reload(); expect(h1).to_have_text("3 images in série é 1"); page.go_back(); expect(page.locator("#choose")).to_be_visible()
    with flow("B2: a path as people paste it"):
        for x in (f'"{f}"', f"“{f}”", f"{f}{os.sep}", f" {f} ", *([str(f)[1:], str(f).replace(" ", "\\ ")] if os.name != "nt" else [])):
            choose(tool, x); expect(h1).to_have_text("3 images in série é 1")
        (TMP / "home").mkdir(exist_ok=True); shutil.copytree(f, TMP / "home/mine"); choose(tool, "~/mine"); expect(h1).to_have_text("3 images in mine")
    with flow("B3: a path that does not exist"):
        choose(tool, f"{f.parent}x{os.sep}{f.name}"); expect(oops).to_contain_text("There is no folder called Mes donnéesx"); expect(oops).to_contain_text("Did you mean Mes données?")
    with flow("B4: the wrong folder"):
        no = TMP / "no masks"; shutil.copytree(f / "images", no / "images"); (TMP / "empty").mkdir(); few = some("few", 2); [(few / f"masks/model_{k}" / NAMES[0]).unlink() for k in (1, 2, 3)]
        for x, words in ((TMP / "empty", "is empty"), (no, "has images, and no folder masks"), (no / "images", "in this folder itself"), (f / "masks/model_1", f"Open the folder around it: {f}"), (f.parent, "Open one of them: série é 1, two")):
            choose(tool, x); expect(oops).to_contain_text(words)
        choose(tool, few); expect(page.locator(".opening")).to_contain_text("1 image without a mask")
        high = TMP / "too high"; shutil.copytree(f, high / "set"); _, s = judge(tool, high); assert pathlib.Path(s["run"]["results"]) == high / "set/results", "the folder around it is the same folder"
        assert judge(tool, high / "set", None)[0] == "Open"
    with flow("B6: other class numbers"):
        n = some("numbers", 3, lambda a: np.array([0, 10, 20, 30, 40], np.uint8)[a]); choose(tool, n); page.locator("[data-kind=lamella]").click(); expect(page.locator(".meaning canvas")).to_be_visible(); expect(begin).to_be_disabled()
        for number, name in ((0, "Background"), (10, "Platinum"), (20, "Lamella"), (30, "Crack"), (40, "Vacuum")):
            if page.locator(f"#n-{number}").count(): page.locator(f"#n-{number}").select_option(name)
        begin.click(); expect(page.locator("#head h1")).to_be_visible(); s = tool.done(); assert all("problem" not in c for c in s["cases"]), s["cases"]
        id = s["cases"][0]["id"]; tool.decide(id); out = n / f"results/approved/{id}.tif"; until = time.monotonic() + 10
        while not out.exists() and time.monotonic() < until: time.sleep(.1)
        assert (tifffile.imread(out) == tifffile.imread(n / f"masks/model_1/{id}.tif")).all(), "not the numbers of their files"
    tool.stop()

    big = some("twenty", 20)
    with flow("B7: judging says at once how far it is"):
        tool = Tool("--workers", 1); choose(tool, big); page.locator("[data-kind=lamella]").click(); expect(begin).to_have_text("Judge 20 images"); begin.click(); expect(page.locator("#live")).to_contain_text("of 20")
        expect(page.locator("#head .main")).to_be_visible(timeout=40000)  # the first image can be checked, and the rest still comes
    with flow("B8: paused, killed, started again, and nothing is judged twice. A5: one click on the first page goes on"):
        page.locator("#run-do").click(); expect(page.locator("#live")).to_contain_text("Paused at"); was = ats(tool.ask("state")); assert 0 < len(was) < 20, f"{len(was)} were judged before the pause"
        tool.stop(hard=True); expect(page.locator(".off")).to_contain_text("The tool has stopped"); tool = Tool("--port", 0)
        page.goto(tool.url); expect(page.locator(".go-on")).to_contain_text("twenty"); page.locator("#last.main").click(); expect(page.locator("#head h1")).to_be_visible(); s = tool.done(); assert len(ats(s)) == 20 and not [k for k in was if ats(s)[k] != was[k]]
    with flow("B9, B11: another folder, and back. Nothing is judged again, all decisions are there, and the button says Open"):
        a, b_, c = s["run"]["queue"][:3]; tool.decide(a); tool.decide(b_, "reject", None, "segment again"); judge(tool, f); says, s2 = judge(tool, big, None); assert says == "Open" and ats(s2) == ats(s) and said(s2) == {a: "accept", b_: "reject"}, (says, said(s2))
    with flow("B10: one image is replaced and one is new. Only these are judged, and the page says why it asks again"):
        (big / "images" / NAMES[19]).rename(TMP / "later.tif"); judge(tool, big, None); (TMP / "later.tif").rename(big / "images" / NAMES[19])
        i = tifffile.imread(big / f"images/{a}.tif"); i[:4] = 0; tifffile.imwrite(big / f"images/{a}.tif", i); _, s3 = judge(tool, big, None)
        assert {k for k in ats(s3) if ats(s3)[k] != ats(s)[k]} - {NAMES[19][:-4]} == {a} and said(s3) == {a: "changed", b_: "reject"}, said(s3); page.goto(f"{tool.url}#/case/{a}"); expect(page.locator(".panel")).to_contain_text("This image or its masks changed"); tool.decide(a)
    with flow("B5: the object was wrong. It can be changed after the run, the decisions do not count for the new one, and are there when it is changed back"):
        says, s4 = judge(tool, big, "other"); assert says == "Judge 20 images" and s4["run"]["called"] == "Nucleus" and said(s4) == {a: "kind", b_: "kind"}, said(s4)
        page.goto(f"{tool.url}#/case/{a}"); expect(page.locator(".panel")).to_contain_text("Another object, or other numbers"); _, s5 = judge(tool, big); assert said(s5) == {a: "accept", b_: "reject"}, said(s5)
    with flow("B13: a copy, while the first one is still there"):
        copy = TMP / "copy of twenty"; shutil.copytree(big, copy); _, s6 = judge(tool, copy, None); assert s6["run"]["folder"] == str(copy) and said(s6) == said(s5) and ats(s6) == ats(s5)
    if os.name != "nt" and os.geteuid():
        with flow("B12: a folder nobody may write in. It is said before the work starts, and the place that is chosen then is known the next time"):
            g.chmod(0o555); choose(tool, g); page.locator("[data-kind=lamella]").click(); begin.click(); expect(oops).to_contain_text("Choose another place"); expect(page.locator("#results")).to_be_focused()
            page.locator("#results").fill(f'"{TMP / "other place"}"'); begin.click(); expect(page.locator("#head h1")).to_be_visible(); tool.done(); judge(tool, f, None); _, s7 = judge(tool, g, None); assert pathlib.Path(s7["run"]["results"]) == TMP / "other place", s7["run"]["results"]
    tool.stop()
    with flow("B14: --results with a path from here. The next folder gets a place of its own"):
        tool = Tool("--results", "out here"); h = some("h", 1); k = some("k", 1); assert pathlib.Path(judge(tool, h)[1]["run"]["results"]) == TMP / "out here"; assert pathlib.Path(judge(tool, k)[1]["run"]["results"]) == k / "results"; tool.stop()


if __name__ == "__main__":
    clock = threading.Timer(LIMIT, over); clock.daemon = True; clock.start()
    which, bad = (sys.argv[1:] or ["chrome"])[0], None
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(**({"executable_path": which} if os.sep in which else {"channel": which}))
            page = browser.new_context(viewport={"width": 1280, "height": 800}, bypass_csp=True).new_page(); page.set_default_timeout(15000); expect.set_options(timeout=15000)
            odd = []; page.on("pageerror", lambda e: odd.append(str(e)))
            try:
                walk(page, TMP); assert not odd, odd
            except Exception as e:  # playwright's own say what they waited for
                bad = e; print(f"BAD {now}: {str(e)[:900]}\nThe page: {page.url}\n{page.locator('#app').inner_text(timeout=2000)[:600] if page.url != 'about:blank' else ''}", flush=True)
            browser.close()
    finally:
        [t.p.kill() for t in Tool.all if t.p.poll() is None]
        (TMP / "Mes données/two").exists() and (TMP / "Mes données/two").chmod(0o755); shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(f"Failed: flow {now}" if bad else 0)
