"""The page's server. It listens on this computer only, and hands out three things: the page, the results folder that is open, and the
list of what is inside a folder the person chose. For a lab it also takes in cases, here and, with a key, at a second address."""
import hashlib, hmac, http.client, http.server, ipaddress, json, os, pathlib, re, secrets, shlex, shutil, socket, subprocess, sys, tempfile, threading, time, unicodedata, urllib.parse
from . import judge as judges
from . import FORMAT, HERE, NAME, OBJECTS, PASSWORD, SECRET, Problem, docs, exports, judging, kinds, lab, readers, upnext
from .results import Busy, Lock, Runner, Store, now, place, same, use, used
from . import models

WEB = {"/": "index.html", **{f"/{x}": x for x in ("app.js", "connect.js", "kinds.js", "colours.js", "style.css", "inter.woff2", "start-image.webp", "start-mask.webp", "logo.svg", "icon.svg")}}
KEPT = {"woff2": "font/woff2", "webp": "image/webp", "svg": "image/svg+xml"}  # the browser keeps these for a day, so the letters are there at once
DOCS = {"html": "text/html", "js": "text/javascript", "css": "text/css", "md": "text/plain", "json": "application/json", "webp": "image/webp"}  # the docs folder is also a website of its own. Not from mimetypes: on Windows any program can change what that says, and then the page stays empty
WEB |= {f"/{name}": name for name in ("models.js", "models.css", "exports.js", "exports.css", "series.js", "start.js")}
PICTURE = re.compile(r"/results/cases/([A-Za-z0-9_-]+\.(?:webp|thumb\.webp|masks\.gz))")
FROM = {"network": "0.0.0.0", "else": "127.0.0.1"}  # who reaches the second address: the network, or only what runs here and passes calls on, such as Tailscale or a web server
BOXED = bool(os.environ.get(f"{NAME.upper()}_HOST"))  # in a container. It does not know the address others use, and what opens a port is in its settings
LOOP = HERE.parent / "loop/run.py"
USUAL = 8321  # the port of the page, if it is free
QUIET = 60  # seconds without news before the page says so, or five times the slowest case so far if that is longer


def has_screen():
    """Can a window of this computer be seen by the person? Not in a container, and not over SSH."""
    if os.environ.get(f"{NAME.upper()}_HOST") or os.environ.get("SSH_CONNECTION"):
        return False
    return sys.platform == "darwin" or os.name == "nt" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def show_folder(path):
    if os.name == "nt":
        os.startfile(path)
    else:
        subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class Wait:
    """Between the page and "grounded FOLDER --wait" (cli.py). since: when the last image got its outcome. stay: the person said "Not yet".
    back: they handed back. over: the command is about to end, so nothing can be decided here any more."""
    GRACE = 10  # seconds after the last decision in which it can still be undone

    def __init__(self):
        self.since, self.stay, self.back, self.over = None, False, False, False

    def state(self):
        return {"left": max(0, round(self.GRACE - (time.monotonic() - self.since))) if self.since and not self.stay else None, "stay": self.stay, "over": self.over}


class Chunks:
    """A download of which nobody knows the length beforehand. Without its end the browser says that it failed."""
    def __init__(self, out):
        self.out = out

    def write(self, data):
        if len(data):  # nothing at all would mean the end
            self.out.write(b"%x\r\n" % len(data) + data + b"\r\n")
        return len(data)

    def flush(self):
        pass


def pasted(text):
    """The path a person pasted. Quotes around it are common, and so is a first slash that was not copied."""
    text = text.strip().strip("'\"“”‘’")
    for text in (text, re.sub(r"\\(.)", r"\1", text)):  # a terminal writes "my\ images"
        try:
            path = pathlib.Path(text).expanduser()
        except RuntimeError:  # ~somebody, and there is no such user
            path = pathlib.Path(text)
        if os.name == "nt" or path.exists():
            break
    return pathlib.Path("/", path) if os.name != "nt" and not path.is_absolute() and path.parts and pathlib.Path("/", path.parts[0]).is_dir() else path


def whose():
    """A short word for this user. It tells two people on one computer apart, and does not say who they are."""
    return hashlib.sha256(os.path.expanduser("~").encode()).hexdigest()[:12]


def running():
    """The address of the page, if this user has the tool open already. Only looks at the usual port."""
    if BOXED:
        return None
    h = http.client.HTTPConnection("127.0.0.1", USUAL, timeout=1)
    try:
        h.request("GET", "/healthz")
        return f"http://127.0.0.1:{USUAL}/" if h.getresponse().getheader(f"X-{NAME}") == whose() else None
    except (OSError, http.client.HTTPException):
        return None
    finally:
        h.close()


class App:
    """What is open now: one results folder, and the run that fills it if this process started one. The sample is a second App of its
    own, with its own page under /sample/, so whatever a person tries there cannot reach what they have open."""
    def __init__(self, spec="built-in", workers=None, results=None, sample=True):
        self.secret = os.environ.pop(SECRET, "").strip()  # popped, so a judge does not see it, and before the sample's App looks for it
        self.sample, self.temporary = App("sample", sample=False) if sample else None, None  # always our own judge, as the tour needs a case it asks about
        self.spec, self.workers, self.results = spec, workers, results and str(pathlib.Path(results).expanduser().resolve())  # it may come from the command, as a path from here
        self.store, self.runner, self.boot, self.lock, self.choosing = None, None, "", threading.RLock(), threading.Lock()
        self.looking, self.next_look, self.fresh, self.fresh_at, self.did = threading.Lock(), 0, {}, 0, {}  # for news()
        self.wait, self.asks = None, None  # wait: a program waits for the person. asks: a folder that came with the command, and of which nobody said what is in it
        self.door, self.outbox, self.given, self.address = None, None, False, None  # only for a lab. given: the address came with the command
        self.recent = self.lately()  # the last folders, for the first page
        self.second, self.by_command, self.way_in, self.shut, self.knocks, self.loop = None, False, None, None, {}, None  # for other computers: the second address, whether the command opened it, what was saved, why it is not open, and who came
        self.since, self.contact, self.told, self.noted, self.refused = "", None, None, 0, None  # refused: the last upload, if it could not be taken. since when a lab is connected, when its software called last, the last decision it fetched, and when that was written down

    def lately(self):
        return [x["folder"] for x in used() if pathlib.Path(x["folder"]).is_dir() and pathlib.Path(x["results"], "run.json").is_file()][:3] if self.sample else []

    def opened(self):
        """So that it is offered the next time. Not the sample."""
        if self.sample:
            use(self.store.run["folder"], self.store.path)
            self.recent = self.lately()

    def try_sample(self):
        """The images that come with the tool, fresh each time, with results in a temporary folder."""
        with self.sample.lock:
            try:
                old, before, new = self.sample.temporary, self.sample.store, tempfile.TemporaryDirectory(prefix=f"{NAME}-sample-", ignore_cleanup_errors=True)
            except OSError as e:
                raise Problem(f"The sample needs a place for temporary files, and there is none: {e.strerror or e}. Is the disk full?")
            images = pathlib.Path(new.name) / "sample"
            for part in ("scene", "sample"):  # scene: four images of one place with one mask each, for the overview. Not in the folder that "grounded sample" gives
                shutil.copytree(HERE / part, images, copy_function=shutil.copyfile, dirs_exist_ok=True)
            self.sample.open(images, "lamella", pathlib.Path(new.name) / "results")
            self.sample.temporary = new
            if old:
                before.approved.stop()
                old.cleanup()

    def serve(self, folder, object, mode=None, notify=None, results=None, after=None, change=False, numbers=None):
        """For a lab: watch a folder, take in cases by web call, and tell the lab's address what was decided. All of it, or nothing changes."""
        folder, held = lab.ready(folder), []
        place = results or self.results or folder / "results"
        kinds.kind(object, numbers, kinds.before(place))  # before anything is written
        store = Store(place, create=True)
        try:
            address = notify or lab.kept(store.path)["address"]
            try:
                way_in = None if self.by_command else lab.kept(store.path)["open"]
            except Problem:  # no home folder, or a damaged file
                if not (notify and self.secret):
                    raise
                way_in = None  # it was told all it needs, so it can do without
            outbox = lab.Outbox(store, address, self.signs(store, address), after); held.append(outbox)
            door = lab.Door(folder); held.append(door)
            if mode and mode != store.mode():
                store.say([{"kind": "mode", "mode": mode}])
            runner = Runner(store, folder, object, self.spec, self.workers, door=door, change=change, numbers=numbers).start()
        except BaseException:
            for x in held:
                x.held.close()
            raise
        self.store, self.outbox, self.door, self.given, self.address, self.runner, self.boot = store, outbox, door, bool(notify), address, runner, secrets.token_hex(4)
        self.way_in = way_in
        if way_in:
            self.let_in_again()
        x = lab.last() if not self.given and not self.by_command else None
        x = x if x and (after or x["results"] == str(store.path)) else {}  # after: the connection moved here
        self.since, self.contact, self.told = x.get("since") or now(), x.get("contact"), x.get("told")
        self.note()
        outbox.start()  # not before the run has looked at the folder: it knows which results are out of date
        self.opened()

    def note(self):
        """For the next start without a folder. Only of a lab that was connected at the page: what came with a command comes with it again."""
        door, run = self.door, self.store.run
        if door and not self.given and not self.by_command:
            self.noted = time.monotonic()
            object, numbers = kinds.said(run)
            lab.note({"folder": str(door.folder), "object": object, "numbers": numbers, "called": run["called"], "results": str(self.store.path), "since": self.since, "contact": self.contact, "told": self.told})

    def hear(self, m=None):
        """The lab's software called. m: the message it got, if it is a decision."""
        first, self.contact = not self.contact, now()
        if m and m["event"] == "decided":
            first, self.told = first or not self.told, {**lab.Outbox.brief(self.contact, m)}
        if first or time.monotonic() - self.noted > 60:
            self.note()

    def go_on_with_lab(self):
        """The lab that was connected before the tool was closed: the same folder, key and address. Only a person's click does this, as it can let other computers in."""
        x = lab.last()
        if not x:
            raise Problem("No lab was connected here.")
        if not pathlib.Path(x["folder"]).is_dir():
            raise Problem(f"The folder {x['folder']} cannot be found. Is its disk connected?")
        self.connect(x["folder"], x["object"], x["numbers"], x["results"])

    def prompt(self, where, port):
        with self.lock:
            if not self.door:
                raise Problem("Connect your lab first.")
            outside = self.outside()
            if where == "here":
                return lab.prompt(f"http://127.0.0.1:{port}", self.door.folder, self.store.run)
            if not outside:
                raise Problem("First let other computers send images.")
            if where == "else" and not outside["address"]:
                raise Problem("First save the address others use.")
            return lab.prompt(outside["address"] if where == "else" else outside["number"] or outside["name"], self.door.folder, self.store.run, outside["start"] or "")

    def signs(self, store, address, **more):
        if address:
            lab.where(address)
        if self.secret:
            lab.key(self.secret)
            if more and address:
                lab.keep(store.path, {**lab.kept(store.path), "address": address})
            return {"secret": self.secret, "shown": True, "old": []}
        return lab.signing(store.path, address, **more) if address else None

    def connect(self, folder, object, numbers=None, results=None):
        """The same from the page, while the tool is running: for the folder that is open, with what is judged and decided there, or for another.
        If a lab is connected already, the connection moves there, with its address, key and numbers. Should that fail, all stays as it was."""
        with self.lock:
            if not self.sample:
                raise Problem("The sample cannot be connected to a lab.")
            if self.wait:
                raise Problem(f"A program waits for your decisions here. To connect your lab, start {NAME} once more.")
            if self.door:
                self.may_leave()
            folder = pasted(folder)
            if not folder.is_absolute():
                raise Problem("Paste the whole path of the folder, from the start.")
            if not object:
                raise Problem("Choose what is in the images.")
            folder = lab.ready(folder)
            readers.scan(folder, empty=True)
            old = (self.store.run["folder"], *kinds.said(self.store.run), self.store.path) if self.door else None
            here = self.store and self.store.run.get("folder") == str(folder)
            results = results or self.store.path if here else results or folder / "results" if self.store and self.results else self.results or folder / "results"  # the place from --results is taken by the folder that is open
            new = kinds.kind(object, numbers, kinds.before(results))  # before anything is stopped
            if old and old[0] == str(folder) and (new["tag"], new["name"]) == (self.runner.kind["tag"], self.runner.kind["name"]):
                return
            after, theirs = self.outbox.upto() if old else None, None
            if old:
                self.leave(forget=False)
            elif self.runner:
                self.runner.stop()  # nothing is lost: the new run carries on where it was
            try:
                if old and not here:
                    to = pathlib.Path(results).expanduser().resolve()
                    theirs = lab.kept(to)
                    if not theirs["address"] and not theirs["open"]:
                        lab.keep(to, {**lab.kept(old[3]), "results": str(to)})
                self.serve(folder, object, results=results, after=after, change=True, numbers=numbers)
            except Problem:
                if theirs:
                    lab.keep(to, theirs)
                if old:
                    self.serve(old[0], old[1], results=old[3], change=True, numbers=old[2])
                raise

    def may_leave(self):
        if self.given or self.by_command:
            raise Problem("The command that started the tool connected it. Stop the tool, and start it with another folder or another --object.")

    def leave(self, forget=True):
        """No longer for a lab. What came in, what was decided and what waits to be sent is all on disk, and goes on when it is connected again."""
        with self.lock:
            if not self.door:
                raise Problem("Your lab is not connected.")
            self.may_leave()
            door, box = self.door, self.outbox
            self.door, self.outbox, self.address, self.way_in, self.knocks, self.refused = None, None, None, None, {}, None
            self.lock_up()
            self.runner.stop()
            if len(self.store.judged()) == len(self.store.cases) > 0:
                self.runner.status("finished")  # nothing is left to go on with
            box.stopping.set()
            box.thread.join(3)  # if a message is on its way for longer, it is sent once more later
            box.held.close()
            door.held.close()
            self.boot = secrets.token_hex(4)
            if forget:
                lab.note(None)

    def notify(self, address):
        """Set the lab's address, or with "" take it away. On disk first, so what the page was told also holds after a restart."""
        with self.lock:
            if not self.door:
                raise Problem("Connect your lab first.")
            if self.given:
                raise Problem("The address came with the command that started the tool, after --notify. Change it there.")
            address = address.strip()
            if not address:
                lab.forget(self.store.path)
            self.outbox.point(address, self.signs(self.store, address, use=True) if address else None)
            self.address = address

    def reveal(self, new=False):
        """The secret that signs messages to the lab, shown once. With new, another one takes its place."""
        with self.lock:
            if not self.door or not self.address:
                raise Problem("Save an address first.")
            if self.secret:
                raise Problem(f"The signing secret came with the command that started the tool, in {SECRET}. Change it there.")
            if new:
                lab.signing(self.store.path, self.address, new=True)
            secret = lab.show(self.store.path, self.address)
            self.outbox.signs = lab.signing(self.store.path, self.address)
            return secret

    # Other computers. It is off until a person turns it on at this computer's page, and then stays on, as a lab needs
    def let_in(self, where):
        """Open the second address. Returns the key, the only time anybody sees it: what is kept is its hash."""
        with self.lock:
            if not self.door:
                raise Problem("Connect your lab first.")
            if self.by_command or self.way_in:
                raise Problem("Other computers can send images already.")
            if BOXED:
                raise Problem(f"The tool runs in a container. Put a password in {PASSWORD} in its settings, and start it again.")
            if where not in FROM:
                raise Problem("Choose where your software runs.")
            key = f"key_{secrets.token_urlsafe(32)}"
            hash = hashlib.sha256(key.encode()).hexdigest()
            try:
                second = listen(self, f"{FROM[where]}:8400", hash=hash)
            except Problem:
                second = listen(self, f"{FROM[where]}:0", hash=hash)  # taken, so any free one. From now on it is always that one
            way_in = {"hash": hash, "start": key[:8], "where": where, "port": second.server_address[1], "address": None}
            try:
                lab.keep(self.store.path, {**lab.kept(self.store.path), "open": way_in})
            except Problem:
                second.server_close()
                raise
            self.way_in, self.second, self.shut, self.knocks = way_in, second, None, {}
            threading.Thread(target=second.serve_forever, daemon=True).start()
            return key

    def let_in_again(self):
        """After a start. If it does not work now, for example as another program has the port, it tries again by itself: the lab counts on it."""
        with self.lock:
            if not self.way_in or self.second:
                return
            try:
                self.second, self.shut = listen(self, f"{FROM[self.way_in['where']]}:{self.way_in['port']}", hash=self.way_in["hash"]), None
                threading.Thread(target=self.second.serve_forever, daemon=True).start()
            except Problem as e:
                self.shut = str(e)
                again = threading.Timer(10, self.let_in_again)
                again.daemon = True
                again.start()

    def change_way_in(self, **new):
        if self.by_command:
            raise Problem(f"The command that started the tool opened it to other computers, with --listen and {PASSWORD}. Change it there.")
        if not self.way_in:
            raise Problem("Other computers cannot send images yet.")
        way_in = {**self.way_in, **new} if new else None
        lab.keep(self.store.path, {**lab.kept(self.store.path), "open": way_in})
        self.way_in = way_in

    def keep_out(self):
        with self.lock:
            self.change_way_in()
            self.lock_up()

    def lock_up(self):
        second, self.second, self.shut = self.second, None, None
        if second:
            second.RequestHandlerClass.hash = ""  # fits no key, so a call on a line that is still open is refused too
            second.shutdown()
            second.server_close()

    def new_key(self):
        """Another key. The old one stops at once."""
        with self.lock:
            key = f"key_{secrets.token_urlsafe(32)}"
            self.change_way_in(hash=hashlib.sha256(key.encode()).hexdigest(), start=key[:8])
            if self.second:
                self.second.RequestHandlerClass.hash = self.way_in["hash"]
            return key

    def outer(self, address):
        """The address others use, if something in front passes calls on. Only for the examples on the page."""
        with self.lock:
            address = address.strip().rstrip("/").removesuffix("/cases") or None
            if address:
                url, _ = lab.where(address)
                if url.username or url.query or url.fragment:
                    raise Problem("Leave out everything after the name, such as a key or a password. It must look like https://masks.your-lab.example.")
            self.change_way_in(address=address)

    def knock(self, who, what, why=None):
        """Somebody came to the second address. One entry for each computer and kind, so a program that tries all day fills nothing."""
        with self.lock:
            old = self.knocks.pop((who, what), None) or {"from": who, "what": what, "first": now(), "times": 0}
            self.knocks[who, what] = {**old, "last": now(), "times": old["times"] + 1, "why": why}
            if len(self.knocks) > 50:
                self.knocks.pop(next(iter(self.knocks)))

    def outside(self):
        """How other computers get in, for the page."""
        if not self.second and not self.way_in:
            return None
        x, (number, name) = self.way_in or {"start": None, "address": None}, lab.mine()
        if BOXED:
            number, name = None, "lab-computer"
        host, port = self.second.server_address[:2] if self.second else (FROM[x["where"]], x["port"])
        return {"where": x.get("where") or ("else" if host.startswith("127.") else "network"), "port": port, "start": x["start"], "address": x["address"], "by_command": self.by_command, "shut": self.shut,
                "number": number and f"http://{number}:{port}", "name": f"http://{name}:{port}", "knocks": list(self.knocks.values())[::-1][:6]}

    def ends(self, port):
        """For the page "Connect your lab": does each end work, and what went through. Never the whole address of the lab, nor the key."""
        with self.lock:
            store, door, out = self.store, self.door, self.outbox
        run = store.run if store else {}
        if not door:
            here = run.get("folder", "")
            return {"on": False, "folder": here if here and pathlib.Path(here).is_dir() else "", "object": run.get("object"), **self.spoken(run), "decided": store.decided() if store else 0, "was": (x := lab.last()) and {k: x[k] for k in ("folder", "called", "since", "contact")}, "loop": LOOP.is_file(), "suggest": str(pathlib.Path.home() / "lab-images")}
        store.listen()
        outside = self.outside()
        bases = {"network": outside["number"] or outside["name"], "else": outside["address"] or "https://masks.your-lab.example"} if outside else {}
        quote = shlex.quote if os.name != "nt" else '"{}"'.format
        usual = store.path == door.folder / "results"
        what = quote(kinds.said(run)[0])
        said = (f" --numbers {quote(','.join(f'{n}={c}' for n, c in run['numbers'].items()))}" if run.get("numbers") else "")
        went = [{**x, "way": way} for way, some in (("out", out.sent), ("in", store.arrived)) for x in reversed(list(some))]
        came = [a for a in reversed(store.arrived) if a["posted"] or a["time"] > self.since]
        theirs, told = next((a for a in came if a["posted"] != "here"), None), max([x for x in (self.told, *out.sent) if x and x["outcome"] != "review"], key=lambda x: x["time"], default=None)
        return {"on": True, "refused": self.refused, "since": self.since, "theirs": theirs, "told": told, "contact": max([x for x in (self.contact, theirs and theirs["time"], told and told["time"]) if x], default=None), "folder": str(door.folder), "object": run.get("object"), **self.spoken(run), "decided": store.decided(), "fixed": self.given or self.by_command, "loop": LOOP.is_file(), "heard": (out.since(0)["decisions"] or [None])[-1], "judging": self.judging(), "outside": outside, "boxed": BOXED and PASSWORD, "system": sys.platform, "examples": {"here": lab.examples(f"http://127.0.0.1:{port}"), **({k: lab.examples(v, key=True) for k, v in bases.items()})},
                "command": f"{NAME} serve {quote(str(door.folder))} --object {what}{said} --port {port}" + ("" if usual else f" --results {quote(str(store.path))}"),
                "to": out.to, "given": self.given, "trouble": out.trouble, "stopped": out.stopped, "waiting": len(out.waiting),
                "secret": out.signs and ("given" if self.secret else "shown" if out.signs["shown"] else "new"),
                "log": sorted(went, key=lambda x: x["time"], reverse=True)[:8], "arrived": came[0] if came else None, "sent": out.sent[-1] if out.sent else None}

    def judging(self):
        """For the lab: is the run at work, or is what it sends only being kept?"""
        return bool(self.runner and self.runner.alive() and self.store.run.get("status") != "failed")

    def send_sample(self, port):
        """"Send a sample image for me": a real upload, so a person sees it come in and the decision go out before any software of theirs is ready."""
        if not self.door:
            raise Problem("Connect your lab first.")
        store = self.store
        with store.lock:
            n, run, deep = 1 + sum(id.startswith("sample-") for id in store.cases), dict(store.run), next((c["slices"] > 1 for c in store.cases.values() if c.get("slices")), bool(OBJECTS[store.run["object"]].get("deep")))
        name, ours = f"sample-{n}", self.door.ours
        ours.add(name)
        try:
            return lab.post(port, name, lab.sample(n, run, deep))
        finally:
            ours.discard(name)

    def play(self):
        """The canvas of the whole loop (shared/app/loop), as a program of its own. Only in the repository: an installed tool has none."""
        with self.lock:
            if not LOOP.is_file():
                raise Problem("The loop is not here.")
            if not self.loop or self.loop[0].poll() is not None:
                p = subprocess.Popen([sys.executable, str(LOOP), "--no-browser", "--port", "0"], stdout=subprocess.PIPE, encoding="utf-8")
                late = threading.Timer(30, p.kill)
                late.start()
                found = next(filter(None, (re.search(r"runs at (http://\S+)", line) for line in p.stdout)), None)  # None: it ended without a word of where
                late.cancel()
                if not found:
                    p.kill()
                    raise Problem("The loop could not start. The terminal says why.")
                self.loop = p, found[1]
            return self.loop[1]

    def close(self):
        if self.door:
            self.note()  # hear() writes it down once a minute at most
        self.way_in = None
        if self.loop:
            self.loop[0].terminate()
        if self.second:
            self.lock_up()
        if self.outbox:
            self.outbox.stopping.set()
            self.outbox.held.close()
        if self.door:
            self.door.held.close()
        for app in (self, self.sample):
            if app and app.runner:
                app.runner.stop()
            if app and app.temporary:
                app.store.approved.stop()
                app.temporary.cleanup()
            elif app and app.store:
                app.store.approved.settle()

    def show(self, path):
        with self.lock:
            store = Store(path)
            if store.run.get("format") != FORMAT:
                raise Problem(f"These results were made by another version of the tool. Run it again on {store.run.get('folder')}. Your answers and decisions are kept.")
            self.store, self.runner, self.boot = store, None, secrets.token_hex(4)
            store.approved.kick()
            self.opened()

    def open(self, folder, object, results=None, numbers=None, change=False):
        """Without an object: as the last time. change: the person sees what they chose, so it may be another object than before."""
        with self.lock:
            if self.wait:
                raise Problem(f"A program waits for your decisions about {self.store.run.get('folder')}. To check another folder, start {NAME} once more.")
            if self.door:
                raise Problem(f"This window works for your lab. To check another folder, start {NAME} once more, or disconnect your lab.")
            folder = readers.root(folder)
            readers.scan(folder)  # before anything is written
            if results and not pathlib.Path(results).expanduser().is_absolute():
                raise Problem("Paste the whole path of the place for the results, from the start.")
            to = pathlib.Path(results).expanduser() if results else self.place(folder)
            was = kinds.before(to)
            if not object and not was:
                raise Problem("Say what is in the images.")
            object = object or kinds.said(was)[0]
            kinds.kind(object, numbers, was)
            old, here = self.runner, bool(self.store) and same(self.store.path, to)
            if old and here:
                old.stop()
            store = Store(to, create=True)
            runner = Runner(store, folder, object, self.spec, self.workers, numbers=numbers, change=change)
            if old and not here:
                old.stop()  # not before the new one can begin, or a place that cannot be used would also stop what is at work
            self.store, self.runner, self.boot = store, runner.start(), secrets.token_hex(4)
            self.opened()

    def go_on(self):
        """Carry on with a run that was paused, stopped or failed."""
        with self.lock:
            if self.runner and self.runner.alive():
                return self.runner.again.set()  # it failed and waits to try again, so do it now
            run = self.store.run
            if judging.load_judge(self.spec)[1]["version"] != run["judge"]["version"]:
                raise Problem(f"This run was made with another judge, {run['judge']['name']}. Continue it with the command that started it.")
            self.runner = Runner(self.store, run["folder"], run["object"], self.spec, self.workers, door=self.door).start()

    def news(self):
        """After the run has ended: files that somebody replaced or added elsewhere are judged by themselves, so whoever comes back to the page finds them
        judged. Not while they are still being copied, and late masks get half a minute, as in plan() in results.py. Asked with every look of the page."""
        store, r, began = self.store, self.runner, time.time()
        if not self.sample or self.door or self.wait or not r or r.alive() or store.run.get("status") != "finished" or began < self.next_look or not self.looking.acquire(blocking=False):
            return
        try:
            found, new, late = readers.scan(r.folder, empty=True), {}, False
            for case in found["cases"]:
                files = readers.files_of(case)
                if not all(map(readers.known, files)) or readers.fingerprint(case, r.kind["tag"]) != store.cases.get(case["id"], {}).get("files"):
                    new[case["id"]] = [readers.identity(f) for f in files]
                    late |= len(case["masks"]) < len(found["sources"])
            if new != self.fresh:
                self.fresh, self.fresh_at = new, time.time()
            elif new and new != self.did and time.time() - self.fresh_at >= (30 if late else 3):
                self.did = new
                self.go_on()
        except (Problem, OSError):
            pass  # the folder is away, or holds nothing to judge: opening it again says why
        finally:
            self.next_look = time.time() + max(1.5, 20 * (time.time() - began))
            self.looking.release()

    def look(self, folder):
        folder = pasted(folder)
        if not folder.is_absolute():
            raise Problem("Paste the whole path of the folder, from the start.")
        found, folder = readers.scan(folder), readers.root(folder)
        return {"folder": str(folder), "images": len(found["cases"]), "most": max(len(c["masks"]) for c in found["cases"]), "sources": found["sources"], "guess": found["guess"], "notes": found["notes"],
                "results": str(self.place(folder)), "before": self.before(folder), "bare": sum(not c["masks"] for c in found["cases"])}

    def folders(self, typed):
        """The folders that begin with what somebody typed, for the list under the field. Only names, and only what this user can see anyway."""
        path, whole = pasted(typed) if typed.strip() else pathlib.Path.home(), not typed.strip() or typed.strip().strip("'\"").endswith(("/", "\\", "~"))
        at, first = (path, "") if whole else (path.parent, path.name)
        if not path.is_absolute():
            return {"at": "", "sep": os.sep, "names": []}
        try:
            names = sorted((d.name for d in at.iterdir() if d.name.lower().startswith(first.lower()) and d.name.startswith(".") == first.startswith(".") and readers.is_text(d.name) and d.is_dir()), key=readers.natural)
        except OSError:
            names = []  # not there, or not for this user
        return {"at": str(at), "sep": os.sep, "names": names[:200], "more": len(names) > 200}

    @staticmethod
    def spoken(run):
        """What was said about the images, for the question on the page."""
        return {"kind": kinds.said(run)[0], "called": run.get("called"), "numbers": run.get("numbers") or {}} if run.get("object") else {}

    def place(self, folder):
        """Where the results of this folder are, as far as this computer knows."""
        return self.store.path if self.store and self.store.run.get("folder") == str(folder) else place(folder, self.results)

    def before(self, folder):
        """What the person said about this folder the last time, so the page does not ask twice."""
        was = kinds.before(self.place(folder))
        return was and {k: was[k] for k in ("object", "called", "numbers")}

    def numbers(self, folder):
        """What is in the masks of this folder, for the question what their numbers mean. Reading them can take some seconds."""
        folder = pasted(folder)
        if folder.is_absolute() and not folder.exists():  # a new one, for a lab
            return {"numbers": [], "before": None}
        folder = readers.root(folder)
        was = kinds.before(self.place(folder))
        return {**kinds.survey(folder, was["failed"] if was else ()), "before": self.before(folder)}

    def state(self, since, boot):
        self.news()
        base = {"name": NAME, "recent": self.recent, "objects": {k: o["name"] for k, o in OBJECTS.items()}, "classes": {k: [] if o.get("free") else o["classes"] for k, o in OBJECTS.items()}}
        with self.lock:
            store, runner = self.store, self.runner
        if not store:
            return {**base, "open": False, "asks": self.asks}
        mine = bool(runner and runner.alive())
        store.listen() if mine else store.refresh()
        store.approved.again()
        with store.lock:
            since = since if boot == self.boot else 0
            run, said, all_ = store.run, store.said(), list(store.cases.values())
            waiting = store.waits(said)
            free = store.free(waiting, said)
            store.scenes.look(all_)
            ours = bool(judges.ours(run.get("judge", {}).get("name")))
            queue, why = upnext.choose(waiting, store.turn(), ours, lambda c: len(store.scenes.like(c, free)))
            series = store.series(free, said)
            judged = [c for c in all_ if c["status"] in ("done", "failed")]
            status = run.get("status", "stopped")
            if status in ("running", "watching") and not mine:
                try:
                    Lock(store.path / ".lock").close()
                    status = "stopped"  # nobody holds it, so whoever was running has gone
                except (Problem, OSError):
                    if store.run.get("updated") != getattr(store, "told", None):
                        store.told, store.moved = store.run.get("updated"), time.time()
            quiet, slowest = time.time() - store.moved, max([c.get("seconds") or 0 for c in judged], default=0)
            done = runner.done() if mine else len(judged)
            left = len(all_) - done
            pace = (time.time() - runner.began) / runner.finished if mine and runner.finished >= 5 else None  # the first ones also start the judge, so a guess from them is far too long
            return {**base, "open": True, "boot": self.boot, "rev": store.rev, "mode": store.mode(),
                    "run": {"status": status, "mine": mine, "error": run.get("error"), "folder": run.get("folder"), "results": str(store.path), "object": run.get("object"), "called": run.get("called"),
                            "judge": run.get("judge", {}).get("name"), "placeholder": run.get("placeholder_scores", True) or any(c["placeholder_scores"] for c in judged), "queue": queue, "why": why, "drop": store.drop(waiting, ours) if mine and runner.watch else None, "series": series and {"case": series[0]["id"], "like": sorted(series[1], key=queue.index), "later": store.later([series[0]["id"], *series[1]])}, "notes": run.get("notes", []), "other_models": run.get("other_models", False),
                            "warning": store.gone() or store.warning or store.approved.trouble, "approved": {"ready": store.approved.ready, "left": len(store.approved.left), "why": next(iter(store.approved.left.values()), ""), "open": has_screen() and (sys.platform == "darwin" or os.name == "nt" or bool(shutil.which("xdg-open")))}, "wait": self.wait and self.wait.state(), "serves": bool(self.door), "open": bool(self.second), "lab": self.outbox and self.outbox.to and {"to": self.outbox.to, "trouble": self.outbox.trouble, "stopped": self.outbox.stopped, "waiting": len(self.outbox.waiting)}, "total": len(all_), "done": done, "current": [c["id"] for c in all_ if c["status"] == "running"],
                            "quiet": round(quiet) if status == "running" and quiet > max(QUIET, 5 * slowest) else 0, "seconds_left": round(pace * left) if pace else None},
                    "cases": [{**c, "said": {**said.get(id, {}), **({"again": True} if id in store.same else {})}} for id, c in store.cases.items() if store.revs[id] > since]}

    def choose(self):
        """The computer's own folder window. {"folder": path}, or {"closed": true}, or {"none": true} where there is no such window."""
        if not self.choosing.acquire(blocking=False):
            return {"closed": True}
        try:
            ask = "Choose the folder with your images and masks"
            if sys.platform == "darwin":
                p = subprocess.run(["osascript", "-e", "activate", "-e", f'POSIX path of (choose folder with prompt "{ask}")'], capture_output=True, encoding="utf-8")
                gone = p.returncode and "-128" not in p.stderr  # -128: the person pressed Cancel
            else:
                code = f"import tkinter as t, tkinter.filedialog as f; r = t.Tk(); r.withdraw(); r.attributes('-topmost', True); print(f.askdirectory(title={ask!r}) or '')"
                p = subprocess.run([sys.executable, "-X", "utf8", "-c", code], capture_output=True, encoding="utf-8")
                gone = p.returncode
            path = p.stdout.strip()
            return {"folder": path} if path else {"none": True} if gone else {"closed": True}
        except OSError:
            return {"none": True}
        finally:
            self.choosing.release()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version, server_version, sys_version = "HTTP/1.1", NAME, ""
    app = None

    def log_message(self, *a):
        pass

    def send(self, body, kind="application/json", code=200, **headers):
        if not isinstance(body, bytes):
            body = json.dumps(body, separators=(",", ":")).encode()
        self.send_response(code)
        for k, v in {"Content-Type": kind, "Content-Length": len(body), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Cross-Origin-Resource-Policy": "same-origin",
                     "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; frame-ancestors 'none'", **{k.replace("_", "-"): v for k, v in headers.items()}}.items():
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def ours(self):
        """Only our own page may talk to us. Any website open in the same browser can send requests to this address too."""
        host, origin = self.headers.get("Host", ""), self.headers.get("Origin")  # any port, as a container or an SSH tunnel can give it another one
        return re.fullmatch(r"(127\.0\.0\.1|localhost)(:\d+)?", host) is not None and origin in (None, f"http://{host}")

    def answer(self, act):
        if not self.ours():
            self.close_connection = True
            return self.send({"error": "This address only answers its own page."}, code=403)
        try:
            return act()
        except Problem as e:
            return self.send({"error": str(e)}, code=400)
        except ConnectionError:
            return None  # the page was closed
        except OSError as e:
            store = self.where()[0].store
            return self.send({"error": store and store.gone() or f"That could not be saved or read. {e.strerror or e}."}, code=500)

    def do_GET(self):
        if self.path == "/healthz":  # for Docker, and programs that watch servers. It says nothing about the images
            ok = not (self.app.store and self.app.store.run.get("status") == "failed")
            return self.send({"ok": ok}, code=200 if ok else 503, **{f"X_{NAME}": whose()})  # see running()
        self.answer((self.tell if self.app.door else self.closed) if self.cases() is not None or self.news() else self.get)

    def do_POST(self):
        if self.cases() is not None:
            return self.take() if self.ours() else self.refuse("This address only answers programs on this computer, at 127.0.0.1 or localhost. For others, see \"Connect your lab\" on the page.", 403)
        self.answer(self.post)

    def cases(self):
        """"" for /cases, the name for /cases/<name>, None for anything else."""
        path = urllib.parse.unquote(self.path.partition("?")[0]).rstrip("/")
        return "" if path == "/cases" else path[7:] if path.startswith("/cases/") else None

    def news(self):
        return self.path.partition("?")[0] == "/decisions"

    def closed(self):
        """No lab is connected here. If one was, a person has to click once after a restart, so its software should go on trying: 503. With 404 it would give up."""
        if lab.last():
            return self.refuse("The tool runs, but a person has to click Go on at Connect your lab on its page. Try again later.", 503)
        return self.refuse(f"No lab is connected here. Click Connect your lab on the page, or start the tool with {NAME} serve.", 404)

    def tell(self):
        """For the lab's software: is the tool at work, what holds now for this case, and what was decided since it last asked."""
        app = self.app
        if self.news():
            after = urllib.parse.parse_qs(self.path.partition("?")[2], keep_blank_values=True).get("after", ["0"])[-1]
            if not (after.isascii() and after.isdecimal() and len(after) < 16):
                return self.send({"error": "Put the word that the last answer called next after after=, or leave it out to get all."}, code=400)
            x = app.outbox.since(int(after))
            app.hear(next((m for m in reversed(x["decisions"]) if m["event"] == "decided"), None))
            return self.send({**x, "judging": app.judging()})
        name = unicodedata.normalize("NFC", self.cases())
        name, _, file = name.partition("/")  # a case's name has no / in it
        if file:
            data = file == "corrected" and lab.corrected(app.store, name)
            return self.send(data, "image/tiff") if data else self.send({"error": "There is no corrected mask for this case." if file == "corrected" else "There is nothing here."}, code=404)
        if name:
            try:
                if app.judging():
                    app.runner.check(next((id for id in list(app.store.cases) if unicodedata.normalize("NFC", id) == name), name))
                x = lab.ask(app.store, app.outbox, name)
                app.hear(x)
                return self.send({**x, "judging": app.judging()})
            except Problem as e:
                return self.send({"error": str(e)}, code=404)
        with app.store.lock:
            return self.send({"message": "It works. Send images to this address." if app.judging() else "It works, but nothing is judged now. Images are kept.", "judging": app.judging(), "waiting": len(app.store.cases) - len(app.store.judged())})

    def take(self):
        """One case from the lab's software."""
        size = self.headers.get("Content-Length") or ""
        self.connection.settimeout(30)  # a sender that has gone quiet
        try:
            if not self.app.door:
                return self.closed()
            if self.cases():
                return self.no("Send cases to /cases, with the name in the field case.", 404)
            boundary = self.headers.get_boundary()
            if self.headers.get_content_type() != "multipart/form-data" or not boundary:
                return self.no("Send the files as multipart/form-data, as curl -F does.")
            if "Transfer-Encoding" in self.headers or not size.isdecimal():
                return self.no("Say how long the upload is, in Content-Length.", 411)
            if len(size) > 15 or int(size) > lab.LIMIT:
                return self.no(f"The upload is larger than {lab.LIMIT / 1e9:g} GB. Save big volumes in the watched folder instead.", 413)
            x = self.app.door.take(self.rfile, int(size), boundary)
            self.app.refused = None
            if x["case"] not in self.app.door.ours:
                self.app.hear()
            return self.send({**x, "judging": self.app.judging()}, code=202)
        except Problem as e:
            return self.no(str(e))
        except ConnectionError:
            return None  # the sender has gone
        except OSError as e:
            return self.no(f"The case could not be saved. {e.strerror or e}.", 500)
        except (ValueError, LookupError, AttributeError, TypeError):  # headers that Python's own reader trips over
            return self.no("The upload could not be understood. Send it as multipart/form-data, as curl -F does.")

    def no(self, error, code=400):
        """An upload that cannot be taken. The program hears why, and so does the person, on the page."""
        self.app.refused = {"time": now(), "why": error}
        return self.refuse(error, code)

    def refuse(self, error, code=400, **headers):
        """Say no to an upload. The rest of it is read and thrown away, or the sender sees a broken connection and not the reason."""
        try:
            self.send({"error": error}, code=code, Connection="close", **headers)
            self.connection.shutdown(socket.SHUT_WR)
            until = time.monotonic() + 30
            while time.monotonic() < until and self.rfile.read1(1 << 16):
                pass
        except OSError:
            pass

    def where(self):
        """Who is asked, for what, and with which options. Everything under /sample/ is about the sample."""
        url = urllib.parse.urlsplit(self.path)
        ask = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        return (self.app.sample, url.path[7:], ask) if url.path.startswith("/sample/") else (self.app, url.path, ask)

    def get(self):
        app, path, ask = self.where()
        store = app.store
        if path in WEB:
            name = WEB[path]
            if kind := KEPT.get(name.rpartition(".")[2]):
                return self.send((HERE / "web" / name).read_bytes(), kind, Cache_Control="private, max-age=86400")
            return self.send((HERE / "web" / name).read_bytes(), f"{DOCS[name.rpartition('.')[2]]}; charset=utf-8")
        if path == "/llms.txt":
            return self.send(docs(f"http://{self.headers['Host']}/docs/").encode(), "text/plain; charset=utf-8")
        if path == "/docs":
            return self.send(b"", "text/plain", 301, Location="/docs/")
        m = re.fullmatch(rf"/docs/([\w-]+\.({'|'.join(DOCS)}))?", path)
        if m and (f := HERE / "docs" / (m[1] or "index.html")).is_file():
            kind = DOCS[m[2] or "html"]
            return self.send(judges.page(f.read_text(encoding="utf-8"), (store and store.run.get("judge", {}).get("name")) or app.spec).encode() if m[2] == "md" else f.read_bytes(), kind if kind.startswith("image") else f"{kind}; charset=utf-8")
        if path == "/api/state":
            return self.send(app.state(int(ask.get("since", "0")) if ask.get("since", "0").isdigit() else 0, ask.get("boot")))
        if path == "/api/lab":
            return self.send(app.ends(self.server.server_address[1]))
        if store and path == "/api/models":
            return self.send(models.report(store))
        if store and path == "/results/correct-first.csv":
            return self.send(store.csv(models.table(store)).encode("utf-8-sig"), "text/csv; charset=utf-8", Content_Disposition='attachment; filename="correct-first.csv"')
        m = PICTURE.fullmatch(path)
        if store and m:
            f = store.path / "cases" / m[1]
            if f.is_file() and f.resolve().parent == store.path / "cases":  # a link in there may not lead out
                kind = "image/webp" if m[1].endswith("webp") else "application/octet-stream"
                return self.send(f.read_bytes(), kind, Cache_Control="private, max-age=86400")  # the page asks with ?v=, so a new result is a new address
        if store and path == "/results/approved.zip":
            store.approved.settle(look=True)
            return self.pack("approved", store.approved.zip)
        if store and path == "/api/export":  # what an export would hold now
            return self.send(exports.show(store, (ask.get("what") or "").split(","), ask.get("since") or "last", ask.get("until"), bool(ask.get("checked"))))
        if store and (m := re.fullmatch(r"/results/exports/([0-9a-f]{16})\.zip", path)):
            folder = exports.find(store, m[1])
            return self.pack(folder.name, lambda out: exports.pack(folder, out))
        m = re.fullmatch(r"/results/(decisions|scores|answers)\.csv", path)
        if store and m:
            with store.lock:
                return self.send(store.table(m[1]).encode("utf-8-sig"), "text/csv; charset=utf-8", Content_Disposition=f'attachment; filename="{m[1]}.csv"')
        return self.send({"error": "There is nothing here."}, code=404)

    def pack(self, name, make):
        """A folder of the results as one zip file, made while it is sent."""
        self.send_response(200)
        for k, v in {"Content-Type": "application/zip", "Content-Disposition": f'attachment; filename="{name}.zip"', "Transfer-Encoding": "chunked", "Cache-Control": "no-store"}.items():
            self.send_header(k, v)
        self.end_headers()
        out = Chunks(self.wfile)
        try:
            make(out)
            self.wfile.write(b"0\r\n\r\n")
        except (OSError, ValueError, Problem):
            out.write = len  # nothing after this counts, also not what zipfile adds when it is cleaned up
            self.close_connection = True

    def post(self):
        app, path, _ = self.where()
        if not path.startswith("/api/"):
            return self.send({"error": "There is nothing here." + (" Cases go to /cases." if self.app.door else "")}, code=404)
        size = self.headers.get("Content-Length") or "0"
        size = int(size) if size.isdecimal() and len(size) < 9 else 1e9
        if size > 1e6 or self.headers.get_content_type() != "application/json":
            self.close_connection = True
            return self.send({"error": "The page sent something the tool does not understand."}, code=400)
        try:
            ask = json.loads(self.rfile.read(size) or b"{}")
            assert isinstance(ask, dict) and all(isinstance(ask.get(k) or "", str) for k in ("folder", "object", "results", "address", "where", "what", "since", "until", "id"))
            numbers = ask.get("numbers")  # {number in the masks: what it means}
            assert numbers is None or isinstance(numbers, dict) and all(isinstance(v, str) for v in numbers.values())
        except (ValueError, AssertionError):
            return self.send({"error": "The page sent something the tool does not understand."}, code=400)
        if path == "/api/sample":
            self.app.try_sample()
            return self.send({"ok": True})
        if path == "/api/choose":
            return self.send(app.choose())
        if path == "/api/folders":
            return self.send(app.folders(ask.get("folder") or ""))
        if path == "/api/look":
            return self.send(app.look(ask.get("folder") or ""))
        if path == "/api/numbers":
            return self.send(app.numbers(ask.get("folder") or ""))
        if path == "/api/open":
            folder, results = pathlib.Path(app.look(ask.get("folder") or "")["folder"]), pasted(ask["results"]) if ask.get("results") else None
            try:
                app.open(folder, ask.get("object") or "", results, numbers, change=True)
            except Busy:  # another window or a command is at work there. This page shows the same results, as grounded FOLDER does
                app.show(results or app.place(folder))
            return self.send({"ok": True})
        if path == "/api/loop":
            return self.send({"address": app.play()})
        if path == "/api/connect":
            app.connect(ask.get("folder") or "", ask.get("object") or "", numbers)
            return self.send({"ok": True})
        if path == "/api/go-on":
            app.go_on_with_lab()
            return self.send({"ok": True})
        if not app.store:
            raise Problem("No folder is open.")
        if path == "/api/prompt":
            return self.send({"prompt": app.prompt(ask.get("where") or "here", self.server.server_address[1])})
        if path == "/api/export":
            line = exports.make(app.store, (ask.get("what") or "").split(","), ask.get("since") or "last", ask.get("until") or None, bool(ask.get("checked")))
            return self.send({"ok": True, "id": line["id"]})
        if path == "/api/show":
            folder = exports.find(app.store, ask.get("id"))
            try:
                show_folder(folder)
            except (OSError, subprocess.SubprocessError):
                raise Problem(f"The folder could not be opened. It is here: {folder}")
            return self.send({"ok": True})
        if path == "/api/handback":
            if not app.wait:
                raise Problem("Nobody waits for this page.")
            app.wait.stay, app.wait.back = not ask.get("now"), bool(ask.get("now"))
            return self.send({"ok": True})
        if path == "/api/folder":
            app.store.approved.kick(look=True)
            try:
                show_folder(app.store.approved.folder)
            except (OSError, subprocess.SubprocessError):
                raise Problem(f"The folder could not be opened. It is here: {app.store.approved.folder}")
            return self.send({"ok": True})
        if path == "/api/address":
            app.notify(ask.get("address") or "")
            return self.send({"ok": True})
        if path == "/api/leave":
            app.leave()
            return self.send({"ok": True})
        if path == "/api/send-sample":
            return self.send(app.send_sample(self.server.server_address[1]))
        if path == "/api/test":
            if not app.door:
                raise Problem("Connect your lab first.")
            return self.send(app.outbox.test())
        if path in ("/api/let-in", "/api/new-key", "/api/keep-out", "/api/outer"):
            if not app.door:
                raise Problem("Connect your lab first.")
            key = app.let_in(ask.get("where")) if path == "/api/let-in" else app.new_key() if path == "/api/new-key" else app.keep_out() if path == "/api/keep-out" else app.outer(ask.get("address") or "")
            return self.send({"ok": True, "key": key})
        if path == "/api/secret":
            return self.send({"secret": app.reveal(ask.get("new") is True)})
        if path == "/api/pause":
            if app.runner:
                app.runner.stop()
            return self.send({"ok": True})
        if path == "/api/continue":
            app.go_on()
            return self.send({"ok": True})
        if path == "/api/say":
            lines = ask.get("lines")
            if not isinstance(lines, list) or not all(isinstance(x, dict) for x in lines) or len(lines) > 1000:
                raise Problem("That is not an answer.")
            app.store.refresh()
            if app.door and app.judging():
                for id in {x.get("case") for x in lines if isinstance(x.get("case"), str)}:
                    app.runner.check(id)
            with app.store.lock:  # or the program could be told that all is done in the middle of this
                if app.wait and app.wait.over:
                    raise Problem("Your agent has carried on already. Open the folder again to change something.")
                app.store.say(lines)
            return self.send({"ok": True})
        return self.send({"error": "There is nothing here."}, code=404)


class Outside(Handler):
    """The second address, for the lab's other computers. With the key, it takes in cases and tells decisions, and nothing else: not the
    page, no picture, no answer of a person. Who comes and why they are refused is shown on the page, as whoever sets this up stands at
    the other computer and sees nothing."""
    timeout, hash, known = 30, "", False

    def handle(self):
        try:
            if self.connection.recv(1, socket.MSG_PEEK) == b"\x16":  # the start of https. Nothing here can answer that
                return self.app.knock(self.client_address[0], "https", "used https://, and this address only speaks http://")
        except OSError:
            return
        super().handle()

    def who(self):
        """The computer that calls. If a web server on this computer passes the call on, it says for whom."""
        peer = self.client_address[0]
        if peer.startswith("127."):
            try:
                return str(ipaddress.ip_address(self.headers.get("X-Forwarded-For", "").split(",")[-1].strip()))
            except ValueError:
                pass
        return peer

    def may(self):
        """True, or the status to refuse with. After a wrong key, a computer may try again a second later, and until then no key is looked at."""
        who, (kind, _, given) = self.who(), self.headers.get("Authorization", "").partition(" ")
        with self.server.guard:
            late = self.server.wrong
            if late.get(who, 0) > time.monotonic():
                return 429
            if kind.lower() == "bearer" and hmac.compare_digest(hashlib.sha256(given.strip().encode("latin-1", "replace")).hexdigest(), self.hash):
                return True
            if kind:  # without any key there is nothing to guess
                if len(late) > 1000:
                    late.clear()
                late[who] = time.monotonic() + 1
        self.app.knock(who, "key", "sent a wrong key" if kind.lower() == "bearer" else "sent no key" if not kind else "sent the key without the word Bearer before it")
        return 401

    def do_POST(self):
        self.known = False
        may = self.may()
        if may == 429:
            return self.refuse("This computer sent a wrong key a moment ago. Try again in a second.", 429, Retry_After=1)
        if may == 401:
            return self.refuse("The key or password is missing or wrong. Send it as Authorization: Bearer and the key.", 401, WWW_Authenticate="Bearer")
        self.known = True
        if self.cases() is None and not (self.news() and self.command == "GET"):
            return self.refuse("This address only knows /cases and /decisions.", 404)
        self.take() if self.command == "POST" else self.tell()

    do_GET = do_POST

    def send(self, body, kind="application/json", code=200, **headers):
        if self.known:
            good = code < 400
            self.app.knock(self.who(), "image" if code == 202 else "asked" if good else "refused", None if good else body["error"])
        super().send(body, kind, code, **headers)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads, allow_reuse_address, request_queue_size = True, os.name != "nt", 128  # the usual 5 is few when a lab sends many cases at once


    def handle_error(self, request, address):
        if not isinstance(sys.exception(), (ConnectionError, TimeoutError)):  # somebody hung up. That is their business, and no error of ours
            super().handle_error(request, address)


class Second(Server):
    """Open to a network, so it never uses up what the run and the page need. Those beyond the limit wait for a moment, then are dropped."""
    def __init__(self, *a):
        self.free, self.guard, self.wrong = threading.BoundedSemaphore(50), threading.Lock(), {}  # wrong: until when a computer that sent a wrong key has to wait
        super().__init__(*a)

    def process_request(self, request, address):
        if self.free.acquire(timeout=1):
            return super().process_request(request, address)
        self.shutdown_request(request)

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.free.release()


def listen(app, where, password=None, hash=None):
    """The second address, with a password or the hash of a key. Not open yet to anyone: the caller starts it."""
    host, _, port = where.rpartition(":")
    if not host or not port.isdecimal():
        raise Problem("Write --listen as HOST:PORT, for example 0.0.0.0:8400.")
    try:
        kind = type("Second", (Second,), {"address_family": socket.AF_INET6 if ":" in host else socket.AF_INET})
        return kind((host.strip("[]"), int(port)), type("Bound", (Outside,), {"app": app, "hash": hash or hashlib.sha256(password.encode()).hexdigest()}))
    except (OSError, OverflowError) as e:
        raise Problem(f"The tool cannot listen on {where}: {str(getattr(e, 'strerror', None) or e).rstrip('.')}.")


def serve(app, port=None):
    """A server that is ready to run. Without a port it takes the usual one, or any free one if that is taken."""
    handler = type("Bound", (Handler,), {"app": app})
    host = os.environ.get(f"{NAME.upper()}_HOST") or "127.0.0.1"  # only for the inside of a container, which nobody can reach unless Docker passes it on. So it is no option
    for p in (USUAL, 0) if port is None else (port,):
        try:
            return Server((host, p), handler)
        except (OSError, OverflowError):
            pass
    if port is None:
        raise Problem(f"This computer does not let the tool open a page. Use it without one: {NAME} run FOLDER --object lamella.")
    raise Problem(f"Port {port} is taken or not allowed. Leave out --port and the tool finds a free one.")
