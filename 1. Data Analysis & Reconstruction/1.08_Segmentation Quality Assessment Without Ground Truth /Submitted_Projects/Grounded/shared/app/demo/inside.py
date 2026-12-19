"""The tool inside a browser: the same Python as on a computer, run by Pyodide in a worker (inside.mjs), for somebody who opens their own
folder in the demo, and to write the exports of our samples there. Only what a browser lacks is replaced here: threads, processes, a folder window and the codec for LZW. Everything else, from
reading the files to the judge, the corrections and the zip, is mask_inbox as it is."""
import concurrent.futures, datetime, email.message, io, json, pathlib, re, shutil

from mask_inbox import Problem, approved, correct, exports, judging, models, readers, results, server

HERE = pathlib.Path(__file__).resolve().parent
MOST = 1.0e9  # bytes for one image, as counted below. A browser gives a page 4 GB at most, and the judge needs several times the image


# No threads and no processes: one image at a time, and between two images the page gets its answers
class Now:
    """Does at once what a pool would do later."""
    _processes = {}

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def map(self, do, items):
        return [do(x) for x in items]

    def submit(self, do, *a):
        f = concurrent.futures.Future()
        f.set_result(do(*a))
        return f

    def shutdown(self, **k):
        pass


readers.ThreadPoolExecutor = models.ThreadPoolExecutor = results.ProcessPoolExecutor = Now


class Steps(results.Runner):
    """A run that goes on only when step() is called."""
    going = False

    def start(self):
        self.going = True
        return self

    def alive(self):
        return self.going

    def stop(self):
        if self.going:
            self.stopping.set()
            self.step()

    def step(self):
        s = self.store
        try:
            if self.stopping.is_set():
                self.put_back({})
                self.end("paused")
            elif not self.todo:
                self.end("finished")
            elif s.cases[(case := self.todo[0])["id"]]["status"] != "running":
                s.put({**s.cases[case["id"]], "status": "running"})  # the page shows which one it is, and the next step does it
            else:
                busy = {}
                self.submit(self.todo.popleft(), busy)
                self.collect(next(iter(busy)), busy)
        except Exception as e:
            self.end("failed", str(e) if isinstance(e, Problem) else f"{type(e).__name__}: {e}")

    def end(self, *status):
        self.going = False
        self.status(*status)
        self.held.close()


server.Runner = Steps


def kick(self, look=False):
    self.due, self.look = True, self.look or look


def settle(self, look=False):
    self.kick(look)
    self.go()


_mark = approved.Approved.mark
approved.Approved.mark = lambda self, text="": _mark(self, re.sub(r"To go on: .*", "To go on: the page in your browser.", text))  # and not a command
approved.Approved.kick, approved.Approved.settle, approved.Approved.stop = kick, settle, lambda self: None


# Reading files
def lzw(data, out=None):
    """LZW as TIFF has it. Microscopes like to write it, and the package that reads it does not exist for browsers."""
    out, start = bytearray(), [bytes([n]) for n in range(256)] + [b"", b""]
    words, wide, bits, have, last = start[:], 9, 0, 0, None
    for byte in data:
        bits, have = bits << 8 | byte, have + 8
        if have < wide:
            continue
        have -= wide
        code, bits = bits >> have, bits & (1 << have) - 1
        if code == 257:
            break
        if code == 256:
            words, wide, last = start[:], 9, None
            continue
        word = words[code] if code < len(words) else last + last[:1]
        if last:
            words.append(last + word[:1])
        out += word
        last = word
        if len(words) >= (1 << wide) - 1 and wide < 12:
            wide += 1
    return bytes(out)


readers.tifffile.TIFF.DECOMPRESSORS._codecs[5] = lzw
readers.tifffile.memmap = lambda path, **k: readers.tifffile.imread(path)  # a page cannot map a file
_tif = readers._tif


def tif(path, what, *more):
    try:
        with readers.tifffile.TiffFile(path) as t:
            kind = t.pages[0].compression
    except Exception:
        return _tif(path, what, *more)  # it says what is wrong
    try:
        readers.tifffile.TIFF.DECOMPRESSORS[kind]
    except KeyError:
        raise Problem(f"{what} is compressed with {getattr(kind, 'name', kind)}. A browser cannot read that, the installed tool can.")
    return _tif(path, what, *more)


readers._tif = tif
_as_file = readers.as_file
readers.as_file = lambda path, size: size > 3e8  # a large file is told apart by its bytes, not by its pixels, as those would fill the page's memory
readers.memory = lambda: None  # what it says about the computer is not true here. Instead:
_arrays = judging.judge_arrays


def judge_arrays(case, *more):
    count, width = readers.voxels(case["image"])
    if (need := count * (width + 2 * len(case["masks"]) + 2)) > MOST:
        raise Problem("This volume is too big for a browser.", f"It needs {need / 1e9:.1f} GB, and {MOST / 1e9:.0f} GB is the most here.", "Judge it with the installed tool.")
    return _arrays(case, *more)


judging.judge_arrays = judge_arrays


# The files of the judges come without their comments. Their version is worked out from the files as they are in the tool, so build.py wrote it down
_load_judge = judging.load_judge


def load_judge(spec):
    judge, about = _load_judge(spec)
    return judge, {**about, "version": json.loads((HERE / "versions.json").read_text())[about["name"]]}


judging.load_judge = load_judge


# An export names no place that is only in this page
_about = exports.about


def about(cut, line, folder):
    _about(cut, line, folder)
    where, name = cut.store.run["folder"], getattr(cut.store, "title", pathlib.PurePath(cut.store.run["folder"]).name)
    f = folder / exports.README
    text = re.sub(r" What is always up to date: .*", "", f.read_text(encoding="utf-8"))
    text = text.replace(exports.quote(line["path"]), exports.quote(pathlib.PurePath(line["path"]).name)).replace(f"come from {where}.", f"come from {name}.")
    f.write_text(text, encoding="utf-8")
    f = folder / exports.ABOUT
    f.write_text(json.dumps({**json.loads(f.read_text(encoding="utf-8")), "folder": name}, indent=2, ensure_ascii=False), encoding="utf-8")


exports.about = about


# The page's calls, answered by the tool's own server code
class Ask(server.Handler):
    def __init__(self, app, method, path, body):
        self.app, self.path, self.out, self.status, self.kind = app, path, {}, 200, ""
        self.headers = email.message.Message()
        for k, v in {"Host": "127.0.0.1", "Content-Type": "application/json", "Content-Length": str(len(body))}.items():
            self.headers[k] = v
        self.rfile, self.wfile, self.close_connection = io.BytesIO(body), io.BytesIO(), False
        self.answer(self.get if method == "GET" else self.post)

    def ours(self):
        return True

    def send_response(self, code, message=None):
        self.status = code

    def send_header(self, name, value):
        self.out[name] = value

    def end_headers(self):
        pass

    def pack(self, name, make):
        self.out["Content-Type"] = "application/zip"
        make(self.wfile)


APP, IN, OUT = server.App(sample=False), pathlib.Path("/in"), pathlib.Path("/out")


def opened(name):
    """The page has put a folder at /in/NAME. Its results stay beside it, so the same folder opens with its answers while this page is open."""
    APP.results = OUT / name


def samples(name, text):
    """The results of our samples, as build.py judged them, and their files at /in/NAME. Only for the page Export: demo.js answers the rest."""
    data, out, folder = json.loads(text), OUT / name, IN / name
    shutil.rmtree(out, ignore_errors=True)
    (out / "cases").mkdir(parents=True)
    (out / "run.json").write_text(json.dumps({**data["run"], "folder": str(folder), "cases": data["cases"]}), encoding="utf-8")
    cases = {c["id"]: c for c in data["cases"]}
    for c in data["cases"]:
        for end in ("webp", "masks.gz", "marks.gz"):
            (out / f"cases/{c['file']}.{end}").symlink_to(folder / f"cases/{c['file']}.{end}")
    readers.as_file = _as_file  # as where they were judged, or the same file would count as another one
    for case in readers.scan(folder)["cases"]:  # what is in them is known, so nothing is fetched to find out
        files = cases[case["id"]]["files"]
        readers._stamps[readers.identity(case["image"])] = readers.parts(files)[0]
        for source, f in case["masks"]:
            readers._stamps[readers.identity(f)] = readers.content(files, source)
    APP.show(out)
    APP.store.title = "the samples of the demo on the web"
    APP.store.approved.kick = APP.store.approved.settle = lambda look=False: None  # nobody sees that folder here, and it would fetch every mask
    APP.store.approved.due = False


def told(text):
    """What they said about the samples, with the time they said it."""
    store, now = APP.store, results.now
    for x in json.loads(text):
        c = store.cases.get(x.get("case"))
        results.now = lambda: datetime.datetime.fromtimestamp(x["t"] / 1000).astimezone().isoformat(timespec="seconds")
        try:
            if x.get("corrected"):
                x["corrected"] = correct.fixes(c, store.said(c["id"]).get(c["id"], {}), x["mask"] - 1)[1]
            store.say([x if c is None else {**x, "files": c["files"], "judge": c["judge"]}])
        finally:
            results.now = now


def ask(method, path, body=""):
    a = Ask(APP, method, path, body.encode())
    return a.status, a.out.get("Content-Type", ""), a.wfile.getvalue()


def step():
    """Do a bit of work. False when there is nothing to do."""
    run, store = APP.runner, APP.store
    if run and run.going:
        run.step()
    elif store and store.approved.due:
        store.approved.go()
    else:
        return False
    return True
