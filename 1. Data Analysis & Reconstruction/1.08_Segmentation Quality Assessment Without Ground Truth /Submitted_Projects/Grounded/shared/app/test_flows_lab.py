# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["playwright", "numpy", "tifffile", "imagecodecs", "mrcfile>=1.5", "pillow", "scipy", "scikit-image"]
# ///
"""The command line, a lab's own software, and everything that leads somewhere: uv run shared/app/test_flows_lab.py [chrome, msedge, or the path of a browser]

Walks the flows that matter most: the real tool as a process of its own that is also stopped and started again, a small program
in the place of the lab's software, and a browser on the page. It stops at the first flow that fails, and says its number. It has its own home folder. About a minute. It ends by itself after three."""
import contextlib, csv, http.client, http.server, json, os, pathlib, re, shutil, socket, subprocess, sys, tempfile, threading, time, urllib.request
from playwright.sync_api import expect, sync_playwright

HERE, LIMIT = pathlib.Path(__file__).resolve().parent, int(os.environ.get("FLOWS_LIMIT", 180))  # GitHub's computers are slower
SAMPLE, DOCS, WEB = HERE / "mask_inbox/sample", HERE / "mask_inbox/docs", HERE / "mask_inbox/web"
TMP = pathlib.Path(tempfile.mkdtemp(prefix="flows-lab-")).resolve()
holes = [socket.create_server(("127.0.0.1", 0)) for _ in range(5)]
USUAL, SECOND, *LABS, SMALL = (h.getsockname()[1] for h in holes)  # in the place of the tool's 8321 and 8400, and two addresses of the lab
[h.close() for h in holes]
ENV = {**os.environ, "HOME": str(TMP / "home"), "USERPROFILE": str(TMP / "home"), "APPDATA": str(TMP / "config"), "XDG_CONFIG_HOME": str(TMP / "config"), "PYTHONUTF8": "1",
       "SSH_CONNECTION": "1 1 1 1"}  # no window of this computer opens
# The second address opens on this computer only, whatever the page asks for
START = f"""import sys; sys.path.insert(0, {str(HERE)!r})
from mask_inbox import cli, server
real, server.USUAL = server.listen, {USUAL}
server.listen = lambda app, where, *a, **k: real(app, "127.0.0.1:{SECOND}", *a, **k)
sys.exit(cli.main())"""
now = "before the first one"


def over():
    print(f"BAD {now}: not done after {LIMIT} s in all", flush=True)
    [p.kill() for p in Tool.all]
    os._exit(1)


def until(ok, secs=30, what="it"):
    end = time.monotonic() + secs
    while not (x := ok()):
        assert time.monotonic() < end, f"{what}: waited {secs} s"
        time.sleep(.1)
    return x


def call(path, body=None, port=USUAL, kind="application/json", **headers):
    """(status, answer). A refusal is an answer too."""
    h = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    h.request("GET" if body is None else "POST", path, body if body is None or isinstance(body, bytes) else json.dumps(body).encode(), {"Content-Type": kind, **headers})
    r = h.getresponse()
    return r.status, json.loads(r.read())


class Tool:
    all = []

    def __init__(self, *args):
        self.p = subprocess.Popen([sys.executable, "-c", START, *map(str, args), "--no-browser", "--port", str(USUAL)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", env=ENV, cwd=TMP)
        self.all.append(self.p)
        self.said = []
        threading.Thread(target=lambda: self.said.extend(iter(self.p.stdout.readline, "")), daemon=True).start()
        until(lambda: any("Press Ctrl-C" in x for x in self.said) or self.p.poll() is not None, 60, "the tool's start")
        assert self.p.poll() is None, self.said

    def state(self):
        return call("/api/state")[1]

    def done(self, n):
        return until(lambda: (s := self.state())["open"] and sum(c["status"] in ("done", "failed") for c in s["cases"]) >= n and s["run"]["status"] != "running" and s, 60, f"{n} images judged")

    def decide(self, id, outcome="accept", mask=1, next_step=""):
        c = next(c for c in self.state()["cases"] if c["id"] == id)
        x = call("/api/say", {"lines": [{"kind": "decision", "case": id, "files": c["files"], "judge": c["judge"], "outcome": outcome, "mask": mask if outcome == "accept" else None, "next_step": next_step}]})
        assert x == (200, {"ok": True}), x

    def stop(self):
        self.p.terminate()
        self.p.wait(20)


def cli(*args):
    p = subprocess.run([sys.executable, "-c", START, *map(str, args)], capture_output=True, encoding="utf-8", env=ENV, cwd=TMP, timeout=90)
    return p.returncode, p.stdout, p.stderr


class Lab:
    """The lab's software: it sends images, asks for decisions, and can have an address that is told them."""
    def __init__(self, port):
        self.port, self.got, self.after, self.heard, self.url = port, [], "0", [], f"http://127.0.0.1:{port}/decisions?key=SECRET"

    def up(self):
        me = self

        class Answer(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_POST(self):
                m = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                me.got.append((m["case"], m["version"], m["next_step"] or m["outcome"]))
                self.send_response(204)
                self.end_headers()
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", self.port), Answer)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def down(self):
        self.server.shutdown()
        self.server.server_close()

    def ask(self):
        code, x = call(f"/decisions?after={self.after}")
        if code == 200:
            self.after = x["next"]
            self.heard += [(m["case"], m["next_step"] or m["outcome"]) for m in x["decisions"]]
        return code


def send(id, case=None, mask=None, **more):
    files = [("image", (SAMPLE / f"images/{id}.tif").read_bytes()), *((f"model_{k}", (SAMPLE / f"masks/model_{k}/{id}.tif").read_bytes()) for k in (1, 2, 3))]
    if mask is not None:
        files[1] = "model_1", mask
    body = b'--edge\r\nContent-Disposition: form-data; name="case"\r\n\r\n' + (case or id).encode() + b"\r\n"
    for name, data in files:
        body += f'--edge\r\nContent-Disposition: form-data; name="{name}"; filename="x.tif"\r\n\r\n'.encode() + data + b"\r\n"
    return call("/cases", body + b"--edge--\r\n", kind="multipart/form-data; boundary=edge", **more)


def some(name, *ids):
    for id in ids:
        for part in ("images", *(f"masks/model_{k}" for k in (1, 2, 3))):
            (TMP / name / part).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SAMPLE / part / f"{id}.tif", TMP / name / part / f"{id}.tif")
    return TMP / name


@contextlib.contextmanager
def flow(name):
    global now
    now, began = name, time.monotonic()
    yield
    print(f"ok  {name} ({time.monotonic() - began:.1f} s)", flush=True)


# Of the sample: the tool accepts the first two, asks about the next two, and sends the last one back
GOOD, GOOD2, ASKS, ASKS2, BAD = "img_0004", "img_0159", "img_0022", "img_0169", "img_0034"
# Names on the page that begin a paragraph of the docs. Any other name in bold is found by itself
BEGIN = ("Needs you", "Accepted", "Sent back", "Error map", "Which one fits the image better?", "Neither fits, name the material", "Neither fits, draw the edge", "Not sure", "Accept with my corrections", "Accept mask", "Retake the image", "Redo the masks",
         "Not now", "Cautious", "Balanced", "Lenient", "Export", "Send a test message", "New key", "Undo decision", "Mark a mistake it missed", "Let other computers send images")
NO_NAME = {"add the skill", "high", "the highest counts", "save a new image before its masks", "you do not need this page to use the tool", "it runs only when somebody starts it"}  # bold, and no name


def numbers(page, f):
    """What each place says about a folder: (accepted, needs a person, sent back)."""
    page.goto("about:blank"); page.goto(f"http://127.0.0.1:{USUAL}/#/")
    expect(page.locator("[data-tab=review] .sr")).not_to_be_empty()
    tabs = tuple(int(page.locator(f"[data-tab={k}] .sr").inner_text()) for k in ("accept", "review", "reject")); head = page.locator("#head h1").inner_text()
    lists = []
    for k in ("accept", "reject", "review"):
        page.locator(f"[data-tab={k}]").click(); lists.append(page.locator("#list li").count())
    page.locator("#export").click(); page.locator("[data-ex='since:all']").check(); out = page.locator(".exports aside"); expect(out.locator("div.big")).to_contain_text(str(tabs[0] + tabs[2])); out = " ".join(out.inner_text().split())
    with open(f / "results/decisions.csv", newline="", encoding="utf-8") as t: rows = [r["outcome"] for r in csv.DictReader(t)]
    with open(f / "results/approved/approved.csv", newline="", encoding="utf-8") as t: ready = len(list(csv.DictReader(t)))
    x = json.loads(cli("run", f, "--json")[1]); a, n, b = tabs
    assert (lists[0], lists[2], lists[1]) == tabs == tuple(rows.count(k) for k in ("accept", "review", "reject")) == (x["accept"], x["review"], x["reject"]), (tabs, lists, rows, x)
    assert head == ("Nothing needs you" if not n else f"{n} image{'s need' if n > 1 else ' needs'} you") and f"{a + b} image{'s' * (a + b != 1)} Accepted {a} Sent back {b} " in out and ready == a == len(x["accepted"]) == len(list((f / "results/approved").glob("*.tif"))), (head, out, ready, x)
    return tabs


def names():
    """H2 in text: what the docs and the prompts call by name is in the page, the command line or the messages."""
    code = "\n".join(p.read_text(encoding="utf-8") for p in (*WEB.glob("*.js"), *(HERE / "mask_inbox" / x for x in ("server.py", "cli.py", "upnext.py"))))
    there = " ".join(re.sub(r"\$\{[^{}\n]{0,200}\}|<[^<>\n]{0,200}>", " ", code).split()).casefold() + code.casefold() + " ".join(p.name for p in (HERE / "mask_inbox").rglob("*")).casefold()
    options = {"": cli("--help")[1]}
    for c in re.findall(r"^    (\w[\w-]*)", options[""].split("commands:")[1].split("options:")[0], re.M):
        options[c] = cli(c, "--help")[1]
    wrong = []
    for f in (*sorted(DOCS.glob("*.md")), HERE / "README.md"):
        text = f.read_text(encoding="utf-8"); bare = re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)
        for line in bare.splitlines():
            for m in re.finditer(r"\*\*([^*]+)\*\*", line):
                name = m[1].strip(" .,:").casefold()
                if not re.fullmatch(r"\s*(- |\d+\. |> )?|.*\| ", line[:m.start()]) and name not in there and not m[1].endswith(".") and name not in NO_NAME and re.sub(r"^\d+ |\b\d+\b", "", name).strip() not in there and not re.fullmatch(r"judge \d+ images", name):
                    wrong.append(f"{f.name} names {m[1]!r}")
        for said in re.findall(r"`(grounded [^`\n]+)`", bare) + re.findall(r'"(grounded [^"\n]+)"', text):  # in a sentence, and in the prompts
            words = said.split(); c = words[1] if words[1] in options else ""
            wrong += [f"{f.name}: {said}, and there is no {o}" for o in re.findall(r"--[\w-]+", said) if o not in options[c]]
    wrong += [f"the page has no {n!r}" for n in BEGIN if n.casefold() not in there] + [f"the docs have no {n!r} any more. Take it out of BEGIN" for n in BEGIN if n.casefold() not in "".join(p.read_text(encoding="utf-8") for p in DOCS.glob("*.md")).casefold()]
    assert not wrong, "\n".join(wrong)


def walk(page):
    home = f"http://127.0.0.1:{USUAL}/"
    f = some("mine", GOOD, ASKS, BAD)
    with flow("F1: a wrong option, and one that would be lost"):
        code, _, says = cli("run", f, "--port", "1"); assert code == 2 and "--port does not go with this command. It goes with: grounded," in says, says
        code, _, says = cli(f, "--numbers", "1=platinum"); assert code == 2 and "--object" in says, says
    with flow("F2: one JSON object, true numbers, and the codes as in the docs"):
        code, out, _ = cli("run", f, "--object", "lamella", "--json", "--exit-code"); x = json.loads(out)
        assert code == 3 and (x["status"], x["images"], x["accept"], x["review"], x["reject"], x["waiting"], x["sent_back"], x["accepted"]) == ("finished", 3, 1, 1, 1, [ASKS], [{"case": BAD, "next_step": None}], [f"{GOOD}.tif"]), (code, x)
        code, out, _ = cli(f, "--wait", "--timeout", "2s", "--exit-code", "--no-browser", "--port", USUAL); x = json.loads(out); assert code == 3 and x["status"] == "timeout" and x["waiting"] == [ASKS], (code, x)
        g = some("broken", GOOD, BAD); (g / f"images/{BAD}.tif").write_bytes(b"x"); cli("run", g, "--object", "lamella"); code, out, _ = cli("run", g); assert code == 3 and "1 of 2 images were judged before." in out and f"[2/2] {BAD}" in out, "what is tried again does not count as judged"
        if os.name != "nt":  # a cluster stops a step like this
            p = subprocess.Popen([sys.executable, "-c", START, "run", str(some("stopped", GOOD)), "--object", "lamella", "--watch", "--json"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV, cwd=TMP); Tool.all.append(p)
            until(lambda: (TMP / "stopped/results/scores.csv").exists()); p.terminate(); out = p.communicate(timeout=30)[0]; assert p.returncode == 130 and json.loads(out)["status"] == "stopped", (p.returncode, out)
    with flow("F5: a judge of their own, and the one of the tool again"):
        g = some("judged", GOOD, ASKS); cli("run", g, "--object", "lamella"); (TMP / "own.py").write_text(re.search(r"```python my_judge\.py\n(.*?)```", (DOCS / "writing-a-judge.md").read_text(encoding="utf-8"), re.S)[1], encoding="utf-8")
        x = json.loads(cli("run", g, "--judge", "own.py:my_judge", "--json")[1]); assert x["waiting"] == [GOOD, ASKS] and f"{TMP / 'own.py'}:my_judge" in x["open"], x  # judged again, and a command that works from anywhere
        tool = Tool(g, "--judge", "own.py:my_judge"); assert tool.done(2)["run"]["judge"] == "my_judge"; tool.decide(ASKS, mask=2); tool.stop(); x = json.loads(cli("run", g, "--json")[1]); assert x["accepted"] == [f"{GOOD}.tif", f"{ASKS}.tif"], x  # the decision holds with another judge
        g = some("by name", ASKS, ASKS2); x = json.loads(cli("run", g, "--object", "lamella", "--judge", "v5", "--json")[1]); assert x["waiting"] and x["open"].endswith(" --judge v5"), x
        tool = Tool(g, "--judge", "v5"); s = tool.done(2); c = next(c for c in s["cases"] if c["id"] == ASKS); assert s["run"]["judge"] == "v5"; page.goto(f"{home}#/")
        for m in c["order"][:1]: [call("/api/say", {"lines": [{"kind": "answer", "case": ASKS, "files": c["files"], "judge": c["judge"], "mask": m + 1, "place": n + 1, "says": "mask"}]}) for n in range(len(c["masks"][m]["flags"]))]
        tool.decide(ASKS2, mask=3); tool.stop(); usual = re.search(r"default:\s+(v[\w.]+)", cli("--help")[1])[1]; tool = Tool(g); s = tool.done(2); said = {c["id"]: c["said"] for c in s["cases"]}; assert s["run"]["judge"] == usual and f"The judge is another one: {usual}. Before it was v5." in s["run"]["notes"][0] and said[ASKS2]["mask"] == 2 and said[ASKS]["flags"], (s["run"]["notes"], said); tool.stop()
    tool = Tool(f)
    with flow("F4 and H3: the page and the terminal say the same, also while the page is open"):
        assert numbers(page, f) == (1, 1, 1); tool.stop()
        g = some("plain", GOOD, ASKS); cli("run", g, "--object", "lamella"); tool = Tool(g); tool.done(2); some("plain", GOOD2); cli("run", g); until(lambda: tool.state()["run"]["approved"]["ready"] == 2, 3, "the page after a run in the terminal"); tool.stop()
        some("mine", GOOD2, ASKS2); assert "2 accepted, 2 need a person, 1 sent back." in cli("run", f)[1]; tool = Tool(f)
        tool.decide(ASKS, mask=2); tool.decide(BAD, "reject", next_step="image again"); tool.decide(GOOD, "reject", next_step="segment again"); until(lambda: tool.state()["run"]["approved"]["ready"] == 2)
        assert numbers(page, f) == (2, 1, 2)
        x = json.loads(cli("run", f, "--json")[1]); assert {s["case"]: s["next_step"] for s in x["sent_back"]} == {BAD: "image again", GOOD: "segment again"}, x
    with flow("H1: every link on every screen leads where it says, and Back returns"):
        screens, seen = {"#/": "#list", "#/start": ".hero", "#/open": "#choose", "#/export": ".exports aside", "#/connect": ".connect .steps", f"#/case/{ASKS2}": ".frame", "sample/#/": "#list"}, set()
        call("/api/sample", {})
        for at, shows in screens.items():
            page.goto("about:blank"); page.goto(home + at); expect(page.locator(shows).first).to_be_visible(); page.wait_for_timeout(300)
            for to in page.eval_on_selector_all("a[href]", "l => l.map((a) => a.href)"):
                if to in seen or not to.startswith(home): continue
                seen.add(to); here = page.url; page.goto(to); path = to[len(home):].removeprefix("sample/")
                if path.startswith("docs/"):
                    want, _, at_ = path.partition("#")[2].partition("/"); expect(page.locator("#page h1")).not_to_have_text("This page could not be opened"); assert not at_ or page.locator(f"[id='{at_}']").count() == 1, to
                else:
                    want = next((v for k, v in {"#/case/": ".case", "#/start": ".hero", "#/open": "#choose", "#/export": ".exports", "#/models": ".models", "#/connect": ".connect"}.items() if path.startswith(k)), "#list"); expect(page.locator(want).first).to_be_visible()
                page.go_back(); expect(page).to_have_url(here); expect(page.locator(shows).first).to_be_visible()
        assert len(seen) > 12, seen
    with flow("H2: every name in the docs and in the prompts exists"):
        names()
    tool.stop()

    mine, other = Lab(LABS[0]), Lab(LABS[1]); place, place2 = TMP / "lab", TMP / "lab two"; light = page.locator("#light-out span")
    with flow("E1 and E2: connect by copying the prompt, and the lab's software is connected with its first image"):
        tool = Tool(); page.goto("about:blank"); page.goto(home + "#/connect"); page.locator("[data-kind=lamella]").click(); page.locator("#kept-in > summary").click(); page.locator("#lab-folder").fill(str(place)); page.locator("#agent").click()
        expect(page.locator("#agent-said")).to_contain_text("Copied"); text = page.evaluate("navigator.clipboard.readText()"); assert f"Address: {home[:-1]}" in text and str(place) in text and "Lamella" in text, text[:600]
        page.locator("#send-sample").click(); expect(page.locator("#heard-line")).to_have_text("sample-1 is accepted. Use the mask of model_3.", timeout=40000); expect(page.locator(".how")).to_have_count(0)
        assert send(GOOD)[0] == 202; until(lambda: mine.ask() == 200 and (GOOD, "accept") in mine.heard); expect(page.locator(".how h2")).to_have_text("Connected")
    with flow("E3: started again without a folder, the software hears to try again, and one click goes on"):
        kept = call("/api/lab")[1]; tool.stop(); tool = Tool(); assert mine.ask() == 503 == send(ASKS)[0], "with 404 the software of the docs would end"
        page.goto("about:blank"); page.goto(home); page.locator("a.way", has_text="Connect your lab").click(); expect(page.locator(".how h2")).to_have_text("Connected"); x = call("/api/lab")[1]
        assert all(x[k] == kept[k] for k in ("folder", "object", "since")) and x["told"]["case"] == GOOD and mine.ask() == 200, x
    with flow("E4: the lab's program is down while decisions are made"):
        mine.up(); page.locator("#set-up > summary").click(); page.locator("[data-step='3']").click() if not page.locator("[data-get=call]").count() else None; page.locator("[data-get=call]").click(); page.locator("#lab-to").fill(mine.url); page.locator("#lab-save .main").click()
        expect(page.locator("#secret")).to_contain_text("whsec_"); page.locator("#lab-test").click(); expect(page.locator("#lab-said")).to_contain_text("It arrived"); send(ASKS); tool.done(3); until(lambda: (ASKS, 1, "review") in mine.got); mine.down(); mine.got.clear()
        tool.decide(ASKS); tool.decide(GOOD, "reject", next_step="segment again"); expect(light).to_have_text("Does not arrive"); expect(page.locator("#out-state")).to_contain_text("2 messages wait")  # also right after a test message that arrived
        tool.stop(); tool = Tool("serve", place); assert mine.ask() == 200; mine.up(); until(lambda: len(mine.got) >= 2, 40, "what waited"); time.sleep(1); assert mine.got == [(ASKS, 2, "accept"), (GOOD, 2, "segment again")], mine.got
    with flow("E5: another address, another folder, another object"):
        other.up(); mine.got.clear(); assert call("/api/address", {"address": other.url})[0] == 200 == call("/api/connect", {"folder": str(place2), "object": "lamella"})[0]; send(GOOD2); until(lambda: other.got); assert other.got == [(GOOD2, 3, "accept")], "the versions go on"
        assert call("/api/connect", {"folder": str(place2), "object": "other:Slab"})[0] == 200; until(lambda: len(other.got) == 2); time.sleep(1); assert other.got[1] == (GOOD2, 4, "review") and not mine.got, (other.got, mine.got)
        assert call("/api/connect", {"folder": str(place2), "object": "lamella"})[0] == 200; until(lambda: other.got[-1] == (GOOD2, 5, "accept"))
    with flow("E7: a wrong key, an unknown address, damaged, huge, and twice"):
        page.goto("about:blank"); page.goto(home + "#/connect"); expect(page.locator(".connect .steps, .how").first).to_be_visible(); key = call("/api/let-in", {"where": "else"})[1]["key"]; far = {"port": SECOND}; may = {"Authorization": f"Bearer {key}"}
        assert call("/cases", **far, **may)[0] == 200 and send(GOOD, **far, Authorization="Bearer wrong")[0] == 401; time.sleep(1.1); assert call("/api/state", **far, **may)[0] == 404
        n = len(tool.state()["cases"]); code, x = send(BAD, mask=b"hello", **far, **may); assert code == 400 and "model_1" in x["error"]; expect(page.locator("#no")).to_contain_text("The file for model_1 is not a TIFF"); assert len(tool.state()["cases"]) == n
        assert call("/cases", b"", kind="multipart/form-data; boundary=x", **far, **may, **{"Content-Length": str(3 * 10 ** 9)})[0] == 413
        half = (SAMPLE / f"masks/model_1/{BAD}.tif").read_bytes()[:900]; assert send(BAD, mask=half, **far, **may)[0] == 202; s = tool.done(n + 1); assert "could not be read" in next(c["why"] for c in s["cases"] if c["id"] == BAD)
        assert [send(GOOD2, **far, **may)[1]["unchanged"] for _ in range(2)] == [True, True]; expect(page.locator("#no")).to_be_empty()
        new = call("/api/new-key", {})[1]["key"]; assert call("/cases", **far, **may)[0] == 401; time.sleep(1.1); assert call("/cases", **far, Authorization=f"Bearer {new}")[0] == 200; assert call("/api/keep-out", {})[0] == 200
    with flow("E8: files are copied slowly into the folder"):
        s = tool.done(1); other.got.clear()
        for part in ("images", *(f"masks/model_{k}" for k in (1, 2, 3))):
            data = (SAMPLE / part / f"{ASKS2}.tif").read_bytes(); (place2 / part).mkdir(parents=True, exist_ok=True)
            with open(place2 / part / f"{ASKS2}.tif", "wb") as out:
                for i in range(4): out.write(data[i * len(data) // 4:(i + 1) * len(data) // 4]); out.flush(); time.sleep(.4)
        until(lambda: other.got); time.sleep(4); assert [(c, o) for c, _, o in other.got] == [(ASKS2, "review")], f"judged once, when complete: {other.got}"
    with flow("E6: disconnected, nothing is sent or taken, and the images stay"):
        other.got.clear(); page.goto("about:blank"); page.goto(home + "#/connect"); page.locator("#lab-move").first.click(); page.locator("#lab-leave").click(); expect(page.locator(".steps #turn-on")).to_be_visible(); x = send(GOOD)[0], other.ask(); assert x == (404, 404), x
        tool.decide(ASKS2); time.sleep(1.5); s = {c["id"]: c["said"].get("outcome") for c in tool.state()["cases"]}; x = call("/api/lab")[1]; assert not other.got and s[ASKS2] == "accept" and x["was"] is None, (other.got, s, x["was"])
    tool.stop()


if __name__ == "__main__":
    late = threading.Timer(LIMIT, over); late.daemon = True; late.start()
    which, bad = (sys.argv[1:] + ["chrome"])[0], None
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(**({"executable_path": which} if os.sep in which else {"channel": which}))
            page = browser.new_context(viewport={"width": 1280, "height": 900}, permissions=["clipboard-read", "clipboard-write"]).new_page(); page.set_default_timeout(15000); expect.set_options(timeout=15000)
            odd = []; page.on("pageerror", lambda e: odd.append(str(e)))
            try:
                walk(page); assert not odd, odd
            except Exception as e:
                import traceback
                at = [x.lineno for x in traceback.extract_tb(e.__traceback__) if x.filename == __file__][-1:]
                bad = e; print(f"BAD {now}, line {at}: {type(e).__name__} {str(e)[:900]}\nThe page: {page.url}", flush=True)
            browser.close()
    finally:
        [p.kill() for p in Tool.all if p.poll() is None]
        shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(f"Failed: flow {now}" if bad else 0)
