# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "tifffile", "imagecodecs", "mrcfile>=1.5", "pillow", "scipy", "scikit-image"]
# ///
"""The whole loop on one canvas, for showing what the tool is for: uv run shared/app/loop/run.py

Real: the tool (the same page, judge and web calls as "grounded serve"), the images, the masks of three models, and each decision.
Replayed: the microscope and the segmentation. They hand out files we already have. In the first try of the images in SPOILED we plant a
mistake in each mask, so that a second try can be better. The page says so. Nothing here touches the tool's own files or a folder of yours."""
import argparse, base64, http.client, io, json, os, pathlib, random, re, secrets, sys, tempfile, threading, time, webbrowser

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage
from mask_inbox import HERE, OBJECTS, Problem, readers, server

PAGE = pathlib.Path(__file__).with_name("loop.html")
# The sample, in this order, so that each way out is seen early: accepted, sent back and better (SPOILED), a person decides, and never good (0034).
# SCENE is one place seen four times, as in real milling. The person looks at one, and the tool then offers the others together.
# An image that is new in the sample comes in the middle
# PERSON is the one that the person corrects in the film: the right answers are in loop.html, checked against the mask that a person corrected
SCENE, PERSON, MORE = [f"img_{n}" for n in "0019 0020 0115 0149".split()], "img_0146", PAGE.with_name("scene")
FIRST, LAST = "0004 0007 0034".split(), "0022 0018 0044 0054 0060 0102 0067 0059 0084 0127 0129 0096 0157 0147 0159 0169".split()
ORDER = sorted((f.stem for f in (HERE / "sample/images").glob("*.tif")), key=lambda i: (FIRST + [None] + LAST).index(i[4:] if i[4:] in FIRST + LAST else None))
ORDER[2:2] = [PERSON, *SCENE]
SPOILED = {"img_0007", "img_0044", "img_0102", "img_0129"}
PACE, QUICK, WORK = 5.5, 2.4, 2  # seconds between two images, after one of CLOSE, and for a segmentation
CLOSE = set(SCENE[:-1])
SLOW = 1     # --slow 4: everything at a quarter of the speed. A recording of that, played four times as fast, has no missing frames
TRIES = 2            # times the tool may send a case back before it goes on the pile for training. A person may as often as they like
COLOURS = np.array([[0, 0, 0], [0xf5, 0xa6, 0x23], [0x2e, 0x9e, 0x4f], [0xe5, 0x38, 0x3b], [0xf2, 0xd2, 0x1b]])  # --class-1 to 4 in style.css


def spoil(mask, k):
    """A stretch of the lamella missing, another one in each mask."""
    out, (ys, xs) = mask.copy(), np.nonzero(mask == 2)
    a, b = np.quantile(xs, [.1 + .28 * k, .34 + .28 * k])
    out[:, int(a):int(b)][out[:, int(a):int(b)] == 2] = 0
    return out


def tidy(mask):
    """What the segmentation can do better by itself in another try: small loose pieces go to the class around them."""
    keep = np.zeros(mask.shape, bool)
    for k in np.unique(mask):
        pieces, _ = ndimage.label(mask == k)
        big = np.bincount(pieces.ravel()) >= .005 * mask.size
        keep |= big[pieces] & (mask == k)
    return mask[tuple(ndimage.distance_transform_edt(~keep, return_distances=False, return_indices=True))] if keep.any() else mask


def small(image, mask=None):
    """A picture for the canvas, with the mask's colours over it if there is one."""
    grey = image[::3, ::3].astype(float)
    low, high = np.percentile(grey, [1, 99])
    rgb = np.repeat((np.clip((grey - low) / max(high - low, 1), 0, 1) * 255)[..., None], 3, 2)
    if mask is not None:
        m = mask[::3, ::3]
        rgb = np.where((m > 0)[..., None], .5 * rgb + .5 * COLOURS[m], rgb)
    out = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(out, "webp", quality=80)
    return out.getvalue()


def home(case):
    return MORE if case in (PERSON, *SCENE) else HERE / "sample"


class Loop:
    """The lab around the tool. It knows the tool only by its web calls: cases go to POST /cases, decisions come to /loop/decisions."""
    def __init__(self, port):
        self.port, self.lock, self.stopping, self.paused = port, threading.RLock(), threading.Event(), False
        self.id, self.events, self.pictures, self.have, self.tries, self.sent_back, self.heard, self.files = secrets.token_hex(4), [], {}, {}, {}, {}, {}, {}
        self.todo, self.later, self.next = list(ORDER), [], 1.0  # later: (when, what to do). All times are on our own clock, which stands still in a pause
        self.clock = 0.0
        self.folder = tempfile.TemporaryDirectory(prefix="loop-", ignore_cleanup_errors=True)
        self.app = server.App()
        self.app.secret = "whsec_" + base64.b64encode(secrets.token_bytes(32)).decode()  # given, so nothing is saved in the person's settings
        self.thread = threading.Thread(target=self.go, daemon=True)

    def start(self):
        self.app.serve(pathlib.Path(self.folder.name) / "cases", "lamella", notify=f"http://127.0.0.1:{self.port}/loop/decisions")
        self.thread.start()
        return self

    def close(self):
        self.stopping.set()
        if self.thread.is_alive():
            self.thread.join(5)
        self.app.close()
        self.folder.cleanup()

    def go(self):
        while not self.stopping.wait(.1):
            if self.paused:
                continue
            with self.lock:
                self.clock += .1 / SLOW
                due = [x for x in self.later if x[0] <= self.clock]
                self.later = [x for x in self.later if x[0] > self.clock]
                if self.todo and self.clock >= self.next:
                    case = self.todo.pop(0)
                    due.append((0, self.image, case))
                    self.next = self.clock + (QUICK if case in CLOSE else PACE)
            for _, act, *what in due:
                try:
                    act(*what)
                except Exception as e:  # say it on the page, and carry on with the other images
                    self.tell(what[0], "trouble", why=str(e))

    def tell(self, case, kind, **more):
        with self.lock:
            self.events.append({"n": len(self.events) + 1, "case": case, "try": self.tries.get(case, 1), "kind": kind, **more})

    def image(self, case, again=False):
        """The microscope. It has one picture of each place, so a new one is that picture with fresh noise."""
        self.tries[case] = self.tries.get(case, 0) + 1
        path = home(case) / "images" / f"{case}.tif"
        image, size = readers.image(path)
        if again:
            top = np.iinfo(image.dtype).max
            image = np.clip(image + np.random.default_rng().normal(0, .04 * image.std(), image.shape), 0, top).round().astype(image.dtype)
        self.have[case] = image, size
        self.pictures[case, self.tries[case], "image"] = small(image)
        self.tell(case, "image", again=again)
        self.later.append((self.clock + WORK, self.masks, case, False))

    def masks(self, case, how):
        """The segmentation: an automatic step, a model or an agent. Here it hands out what three models drew."""
        if how:
            self.tries[case] += 1
        image, size = self.have[case]
        got = {f"model_{k + 1}": tifffile.imread(home(case) / f"masks/model_{k + 1}/{case}.tif") for k in range(3)}
        planted = case in SPOILED and self.tries[case] == 1
        if planted:
            got = {name: spoil(m, k) for k, (name, m) in enumerate(got.items())}
        if how and case not in SPOILED:
            got = {name: tidy(m) for name, m in got.items()}
        self.pictures[case, self.tries[case], "masks"] = small(image, got["model_1"])
        self.tell(case, "masks", planted=planted)
        about = {"pixel_size": {"y": size[0] / 1e9, "x": size[1] / 1e9}} if size else {}
        files = self.send(case, {"image": image, **got}, json.dumps(about))
        if files == self.files.get(case):  # nothing new, so the tool has nothing to say: what it or a person decided still holds
            self.tell(case, "decision", to="pile", outcome="reject", person=False, mask=None, corrected=False, why="Another try gave the same masks.", version=None)

    def send(self, case, arrays, about):
        """POST /cases, the same call as in docs/sending-images.md."""
        mark, body = secrets.token_hex(16), io.BytesIO()
        body.write(f'--{mark}\r\nContent-Disposition: form-data; name="case"\r\n\r\n{case}\r\n'.encode())
        for name, a in arrays.items():
            file = io.BytesIO()
            tifffile.imwrite(file, a, description=about, metadata=None)
            body.write(f'--{mark}\r\nContent-Disposition: form-data; name="{name}"; filename="{case}.tif"\r\n\r\n'.encode() + file.getvalue() + b"\r\n")
        body.write(f"--{mark}--\r\n".encode())
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("POST", "/cases", body.getvalue(), {"Content-Type": f"multipart/form-data; boundary={mark}"})
            answer = c.getresponse()
            said = json.loads(answer.read())
            if answer.status != 202:
                raise Problem(said["error"])
            return said["files"]
        finally:
            c.close()

    def decided(self, m):
        """A message from the tool, the same as in docs/receiving-decisions.md. What happens next is the lab's rule, not the tool's."""
        case = m.get("case")
        with self.lock:
            if case not in self.tries or m["version"] <= self.heard.get(case, 0):  # a test message, or one that came twice
                return
            self.heard[case], self.files[case] = m["version"], m["files"]
            person, to = m["decided_by"] == "person", m["outcome"]
            if to == "reject":
                if person:
                    to = "image" if m["next_step"] == "image again" else "masks"
                else:
                    self.sent_back[case] = self.sent_back.get(case, 0) + 1
                    to = "masks" if self.sent_back[case] < TRIES else "pile"
            self.later = [x for x in self.later if x[2] != case]  # a person changed their mind
            self.tell(case, "decision", to=to, outcome=m["outcome"], person=person, mask=m["mask"], corrected=bool(m["corrected"]), why=m["why"], version=m["version"])
            if to == "image":
                self.later.append((self.clock + WORK, self.image, case, True))
            elif to == "masks":
                self.later.append((self.clock + WORK, self.masks, case, True))


class Handler(server.Handler):
    """The tool's own pages, the canvas beside them at /loop/, and leave for the canvas to show the tool inside it."""
    loop = None
    app = property(lambda self: type(self).loop.app)

    def send(self, body, kind="application/json", code=200, **headers):
        headers.setdefault("Content_Security_Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; frame-ancestors 'self'")
        super().send(body, kind, code, **headers)

    def get(self):
        loop, (path, _, ask) = self.loop, self.path.partition("?")
        if not path.startswith("/loop"):
            return super().get()
        if path == "/loop":
            return self.send(b"", "text/plain", 301, Location="/loop/")
        if path == "/loop/":
            return self.send(PAGE.read_bytes(), "text/html; charset=utf-8", Content_Security_Policy="default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:")
        if path == "/loop/state":
            since = int(ask) if ask.isdecimal() else 0
            with loop.lock:
                return self.send({"id": loop.id, "paused": loop.paused, "slow": SLOW, "left": len(loop.todo), "total": len(ORDER), "events": loop.events[since:]})
        m = re.fullmatch(r"/loop/(img_\d+)-(\d+)-(image|masks)\.webp", path)
        picture = m and loop.pictures.get((m[1], int(m[2]), m[3]))
        return self.send(picture, "image/webp") if picture else self.send({"error": "There is nothing here."}, code=404)

    def post(self):
        if not self.path.startswith("/loop/"):
            return super().post()
        body = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 100_000))
        if self.path == "/loop/decisions":
            # ponytail: not checked against the signature, as only this computer can call. A lab must: docs/receiving-decisions.md
            self.loop.decided(json.loads(body))
            return self.send({})
        if self.path == "/loop/pause":
            self.loop.paused = not self.loop.paused
            return self.send({"paused": self.loop.paused})
        if self.path == "/loop/again":
            cls = next(c for c in type(self).__mro__ if "loop" in vars(c))
            old, new = cls.loop, Loop(cls.loop.port)
            cls.loop = new  # before it starts, as the first message comes to us
            new.start()
            threading.Thread(target=old.close, daemon=True).start()
            return self.send({})
        return self.send({"error": "There is nothing here."}, code=404)


def start(port=8330):
    """(server, loop), running on this computer only."""
    bound = type("Bound", (Handler,), {})
    s = server.Server(("127.0.0.1", port), bound)
    bound.loop = Loop(s.server_address[1])
    threading.Thread(target=s.serve_forever, daemon=True).start()
    bound.loop.start()
    return s, bound


def check():
    """The judge does what the page says: planted mistakes are sent back and the second try is better, one is never good and is set aside, and the images the
    film needs wait for a person. Not more than that, as the judge may change."""
    global PACE, QUICK, WORK
    PACE, QUICK, WORK = .2, .2, .1
    s, bound = start(0)
    loop, until = bound.loop, time.monotonic() + 120
    def last():
        return {e["case"]: e for e in list(loop.events) if e["kind"] == "decision"}
    while time.monotonic() < until and (loop.todo or loop.later or len(last()) < len(ORDER) or any(e["to"] in ("masks", "image") for e in last().values())):
        time.sleep(.2)
    ends = {k: [c for c, e in last().items() if e["to"] == k] for k in ("accept", "review", "pile", "masks")}
    first = {e["case"]: e["to"] for e in reversed(loop.events) if e["kind"] == "decision"}
    trouble = [e for e in loop.events if e["kind"] == "trouble"]; print(ends, trouble)
    assert not trouble and not ends["masks"] and sum(map(len, ends.values())) == len(ORDER) and "img_0034" in ends["pile"] and len(ends["accept"]) >= 10
    assert {c for c, to in first.items() if to == "masks"} >= SPOILED and not SPOILED & set(ends["pile"]) and {PERSON, *SCENE} <= set(ends["review"])
    # what the film shows: clear places in PERSON, and after one of the scene is accepted, the tool offers the other three
    cases = loop.app.store.cases; assert sum(p["sure"] for p in cases[PERSON]["masks"][cases[PERSON]["order"][0]]["flags"]) == 4, "the answers in loop.html are for four places"
    c = cases[SCENE[0]]; loop.app.store.say([{"kind": "decision", "case": c["id"], "files": c["files"], "judge": c["judge"], "outcome": "accept", "mask": c["order"][0] + 1}]); until = time.monotonic() + 20
    while time.monotonic() < until and (last()[SCENE[0]]["to"] != "accept" or not loop.app.state(0, None)["run"]["series"]):
        time.sleep(.2)
    offered = loop.app.state(0, None)["run"]["series"]
    assert offered and set(offered["like"]) == set(SCENE[1:]), offered
    ends["review"] = [c for c in ends["review"] if c not in SCENE]
    # A person sends one back for new masks and one for a new image: both must come round and wait for them again
    for case, step in zip(ends["review"], ("segment again", "image again")):
        c, seen = loop.app.store.cases[case], len(loop.events)
        loop.app.store.say([{"kind": "decision", "case": case, "files": c["files"], "judge": c["judge"], "outcome": "reject", "mask": None, "next_step": step}])
        until = time.monotonic() + 20
        while time.monotonic() < until and [e.get("to", e["kind"]) for e in loop.events[seen:]][-1:] != ["review"]:
            time.sleep(.1)
        got = [e.get("to", e["kind"]) for e in loop.events[seen:]]
        print(step, got)
        assert got == (["masks", "masks", "review"] if step == "segment again" else ["image", "image", "masks", "review"])
    loop.close()
    s.shutdown()
    print("ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8330)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--check", action="store_true", help="run it fast, without a page, and check where each image ends")
    ap.add_argument("--short", action="store_true", help="only the six images of the short film")
    ap.add_argument("--slow", type=float, default=1, help="for a recording: play everything this many times slower, then speed the video up")
    args = ap.parse_args()
    SLOW = args.slow
    own = tempfile.TemporaryDirectory(prefix="loop-settings-", ignore_cleanup_errors=True)  # or its folder stands under "Go on" on the first page of whoever ran it
    os.environ["APPDATA" if os.name == "nt" else "XDG_CONFIG_HOME"] = own.name
    if args.short:
        ORDER, PACE, QUICK, WORK = ["img_0007", PERSON, *SCENE], 5.6, 1, 1.4  # the first one alone, so that people see it sent back and better
        CLOSE.add(PERSON)
    if args.check:
        sys.exit(check())
    s, bound = start(args.port)
    address = f"http://127.0.0.1:{s.server_address[1]}/loop/"
    print(f"The loop runs at {address}\nPress Ctrl-C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        bound.loop.close()
