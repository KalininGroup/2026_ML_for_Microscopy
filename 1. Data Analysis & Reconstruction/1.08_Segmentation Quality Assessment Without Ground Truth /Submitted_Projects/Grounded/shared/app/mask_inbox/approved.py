"""results/approved: one mask for each accepted image, named like the image, ready for the next program.

    approved/a.tif             a copy of the accepted mask. The corrected one, if a person corrected it. An MRC or PNG mask keeps its own ending
    approved/approved.csv      where each of them comes from
    approved/NOT-COMPLETE.txt  there for as long as an image waits for a person, is not judged yet, or a copy is missing

Copies, and no links. A program that writes into a hard link also changes the lab's own mask. A soft link breaks when the folder is moved, and
Windows does not let everyone make one. It costs the space of one mask for each image, and works the same on every disk.

How a wrong file is kept out:
- A copy is made in .approving, compared with what was judged (the pixels of the mask and of the image), and gets its name only then.
- What will not be accepted any more is taken away first, and the decision is written down after that. Both in a moment in which no other window can add a file.
- .approved.json says which files we made. It is written before a file gets its name, so a file of ours is always known as ours, also after a crash.
- A file that somebody changed here, or that was here before, is never overwritten or deleted. It is moved to not-approved.
"""
import contextlib, itertools, json, os, pathlib, shutil, threading, time, unicodedata, zipfile
from . import NAME, Problem, readers
from .judging import insist, swap_in

OPEN, TABLE = "NOT-COMPLETE.txt", "approved.csv"


def some(names, n=10):
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")


def count(n, what):
    return f"{n} {what}{'' if n == 1 else 's'}"


class Approved:
    """Works in a thread of its own, as a volume takes a while to copy. A person never waits for it, except to take a file away."""
    def __init__(self, store):
        self.store, self.folder, self.work, self.list = store, store.path / "approved", store.path / ".approving", store.path / ".approved.json"
        self.have, self.read = {}, None  # have: {case: what we put there for it}, as in .approved.json. read: which version of that file this is
        self.lock, self.thread, self.due, self.look, self.at, self.stopping = threading.Lock(), None, False, True, None, False
        self.paths, self.live, self.tried = {}, False, 0
        self.strange, self.looked, self.took = [], time.time(), 0  # strange: names of masks here that did not come from us. looked: when every file was last looked at. took: how long that was
        self.trouble, self.left, self.ready = None, {}, 0  # for the page. left: {case: why its accepted mask is not here}

    # When to work
    def kick(self, look=False):
        """Bring the folder up to date, soon. look: also check that nobody changed a file, here or in the person's own folder."""
        with self.lock:
            self.due, self.look = True, self.look or look
            if not self.thread and not self.stopping:
                self.thread = threading.Thread(target=self.go, daemon=True)
                self.thread.start()

    def again(self):
        """For the page, which asks all the time: what went wrong may be over, and somebody may have changed a file."""
        look = time.time() - self.looked > max(30, 20 * self.took)
        if look or self.trouble and time.time() - self.tried > 5:
            self.kick(look)

    def settle(self, look=False):
        """Come back when the folder is up to date."""
        self.kick(look)
        while t := self.thread:
            t.join()

    def stop(self):
        self.stopping = True
        while t := self.thread:
            t.join()

    def go(self):
        while True:
            with self.lock:
                if not self.due or self.stopping:
                    self.thread = None
                    return
                self.due = False
            try:
                self.bring()
            except (OSError, Problem) as e:
                self.fail(e)
            except BaseException as e:  # whatever it is, the page must say that the folder is behind
                self.fail(e)
                with self.lock:
                    self.thread = None
                raise

    def fail(self, e):
        self.at, self.look, self.tried = None, True, time.time()
        self.trouble = f"The folder approved is not up to date. {f'{e.strerror or e}.' if isinstance(e, OSError) else e}"

    # Who may work
    @contextlib.contextmanager
    def hold(self, name, secs):
        from .results import Busy, Lock
        held, until = None, time.monotonic() + secs
        while not held and time.monotonic() < until and not self.stopping:
            try:
                held = Lock(self.store.path / name)
            except Busy:
                time.sleep(.02)
            except Problem:
                break  # nothing can be written here, and whoever tries will say so
        try:
            yield
        finally:
            if held:
                held.close()

    def alone(self):
        """A moment in which no other window or program of ours changes the folder or a decision. Take store.lock first."""
        return self.hold(".approved.lock", 10)

    # What should be there
    def wanted(self, only=None):
        """{case: the mask that is accepted now}. digests: what the image, the mask, and the file to copy must hold."""
        s, out, mode = self.store, {}, self.store.mode()
        said = s.said() if only is None else {k: v for id in only for k, v in s.said(id).items()}
        for c in s.cases.values() if only is None else [s.cases[id] for id in only if id in s.cases]:
            if c["status"] not in ("done", "failed") or not c.get("masks"):
                continue
            mine = said.get(c["id"], {})
            outcome, by, mask, *_ = s.decision(c, mine, mode)
            if outcome != "accept" or not mask:
                continue
            source, fixed = c["masks"][mask - 1]["source"], mine.get("corrected", {})
            digests = [readers.parts(c["files"])[0], readers.content(c["files"], source)]
            digests.append(digests[1] if not fixed else fixed.get("digest") or readers.stamp(s.path / fixed["file"]))  # decisions of before this folder have no digest
            out[c["id"]] = {"digests": digests, "source": source, "by": by, "corrected": fixed.get("file", "")}
        return out

    @staticmethod
    def same(x, w):
        """Is what we put there still the accepted one?"""
        return bool(x and w) and (x["digests"], x["source"], x["corrected"]) == (w["digests"], w["source"], w["corrected"])

    def names(self, want={}, paths=None):
        """{case: the name of its file here}: that of the image, with the ending of the mask if that is of another type. On most disks A.tif and
        a.tif are one file, so the second gets another name."""
        out, taken = {}, set()
        for id, case in (self.paths if paths is None else paths).items():
            name, w = case["image"].name, want.get(id)
            if w and (file := pathlib.PurePath(w["corrected"] or dict(case["masks"]).get(w["source"], name))).suffix.lower() not in next(t for t in readers.ALIKE if case["image"].suffix.lower() in t):
                name = readers.stem(case["image"]) + file.suffix
            if (flat := unicodedata.normalize("NFC", name).casefold()) in taken:
                name = f"{case['image'].stem}-{readers.short(id, 8)}{pathlib.PurePath(name).suffix}"
            taken.add(flat)
            out[id] = name
        return out

    # What is there
    def load(self):
        new = readers.identity(self.list)
        if new != self.read or not new:
            try:
                self.have = json.loads(self.list.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self.have = {}
            self.read = new

    def save(self):
        swap_in(self.list, json.dumps(self.have, ensure_ascii=False, separators=(",", ":")).encode())
        self.read = readers.identity(self.list)

    def intact(self, x):
        """Is the file still as we made it? By its date and size, and else by what is in it: a copy of the whole folder gets new dates."""
        f = self.folder / x["file"]
        try:
            s = f.lstat()
        except OSError:
            return False
        return f.is_file() and not f.is_symlink() and ((s.st_size, s.st_mtime_ns) == (x["size"], x["time"]) or readers.stamp(f) == x["digests"][2])

    def mark(self, text=""):
        """Say in the folder itself that it is not complete. Without a text: only make sure that it says so, before something is taken away."""
        f = self.folder / OPEN
        if not text and f.exists() or text and f.is_file() and f.read_bytes() == text.encode():
            return
        self.folder.mkdir(exist_ok=True)
        self.work.mkdir(exist_ok=True)
        try:
            swap_in(f, (text or "This folder is not complete.\n").encode(), self.work)
        except OSError:
            f.touch()  # on a full disk an empty file often still fits, and its name says enough

    def clear(self, name, x=None):
        """Take a file away. One that is not as we made it is somebody's work, so it is kept."""
        f = self.folder / name
        if not os.path.lexists(f):
            return
        self.at = None
        self.mark()
        if x and self.intact(x):
            return insist(lambda: f.unlink(missing_ok=True))
        aside = self.store.path / "not-approved"
        aside.mkdir(exist_ok=True)
        to = next(p for n in itertools.count(1) if not os.path.lexists(p := aside / (f.name if n == 1 else f"{f.stem}-{n}{f.suffix}")))
        insist(lambda: os.rename(f, to))

    # Take away at once
    def before(self, lines):
        """These lines are about to be written down. What will not be accepted after them goes now. Called with the lock and alone()."""
        s = self.store
        self.load()
        ids = list(self.have) if any(x["kind"] == "mode" for x in lines) else [id for id in dict.fromkeys(x.get("case") for x in lines) if id in self.have]
        try:
            self.mark()  # the folder may have been complete until now
        except OSError:
            if self.have:
                raise
        if not ids:
            return
        was, s.lines = s.lines, [*s.lines, *lines]
        try:
            want = self.wanted(ids)
        finally:
            s.lines = was
        for id in ids:
            if not self.same(self.have[id], want.get(id)):
                try:
                    self.clear(self.have[id]["file"], self.have[id])
                except PermissionError:
                    raise Problem(f"The old mask, {self.have[id]['file']} in the folder approved, cannot be taken away. If another program has it open, close it there and try again.")

    def drop(self, entry):
        """The files of this case changed, or it is judged again. Called by Store.put, with the lock."""
        x = self.have.get(entry["id"])
        if not self.live or entry["status"] in ("done", "failed") and (not x or x["files"] == entry["files"]):
            return
        try:
            self.mark()
            if x:
                self.clear(x["file"], x)
        except OSError as e:  # the thread tries it again
            self.fail(e)

    # Bring it up to date
    def bring(self):
        s = self.store
        with s.lock:
            s.refresh()
            now = s.rev, len(s.lines)
            if now == self.at and not self.look:
                return
        self.tried = began_ = time.time()
        with self.hold(".approving.lock", 1e9):  # one window copies at a time. What another one leaves behind when it is killed is of no use
            if self.stopping:
                return
            look, self.look = self.look, False
            for f in self.work.glob("*"):
                f.unlink(missing_ok=True)
            with s.lock:
                want, folder = self.wanted(), s.run.get("folder")
            lost = None
            if look or any(id not in self.paths for id in want):
                try:
                    self.paths = {case["id"]: case for case in readers.scan(folder or "", empty=True)["cases"]}
                except Problem as e:
                    lost = str(e)
            changed = set()
            if look:  # a file that is gone is no reason to take its copy away, one that holds something else is
                readers.load_stamps(s.path / ".stamps.json")
                changed = {id for id, w in want.items() if id in self.paths and not self.still(w, self.paths[id], gone=True)}
            names = self.names(want)
            with s.lock, self.alone():
                self.load()
                here = {f.name for f in os.scandir(self.folder)} if self.folder.is_dir() else set()
                before = len(self.have)
                for id, x in list(self.have.items()):
                    if not self.same(x, want.get(id)) or id in changed or names.get(id, x["file"]) != x["file"] or x["file"] not in here or look and not self.intact(x):
                        self.clear(x["file"], x)
                        del self.have[id]
                if len(self.have) != before:
                    self.save()
                todo = [id for id in want if id not in self.have]
                if todo:
                    self.mark()
            self.left, batch, began = {id: lost or "Its files changed, so it must be judged again." for id in todo if id not in names or id in changed}, {}, time.monotonic()
            todo = [id for id in todo if id not in self.left]
            for n, id in enumerate(todo):
                if self.stopping:
                    return
                tmp = self.work / f"{n}{pathlib.PurePath(names[id]).suffix}"  # with the right ending, as it is read once more
                x = self.copy(want[id], self.paths[id], tmp)
                if x:
                    batch[id] = {**want[id], **x, "file": names[id]}, tmp
                else:
                    self.left[id] = "Its files changed or are gone, so run the tool again."
                if batch and time.monotonic() - began > 1:  # many small ones together, as each time the whole list is written
                    self.commit(batch)
                    batch, began = {}, time.monotonic()
            self.commit(batch)
            self.finish(now)
            if look:
                self.looked, self.took = time.time(), time.time() - began_

    def still(self, w, case, gone=False):
        """Do the person's own files still hold what was judged?"""
        files = [case["image"], dict(case["masks"]).get(w["source"])]
        return all(f is not None and readers.stamp(f) == d or gone and (f is None or not f.exists()) for f, d in zip(files, w["digests"]))

    def copy(self, w, case, to):
        """A copy that is sure to hold what was accepted, or None."""
        source = self.store.path / w["corrected"] if w["corrected"] else dict(case["masks"]).get(w["source"])
        if not self.still(w, case) or not source:
            return None
        try:
            with open(source, "rb") as a, open(to, "wb") as b:
                shutil.copyfileobj(a, b, 1 << 20)
                b.flush()
                os.fsync(b.fileno())  # or a power cut could leave an empty file under the final name
        except FileNotFoundError:
            return None
        if readers.stamp(to) != w["digests"][2]:
            return None
        even = int(time.time()) // 2 * 2 * 10 ** 9  # some disks only keep every other second
        os.utime(to, ns=(even, even))
        return {"size": to.stat().st_size, "time": even, "files": self.store.cases.get(case["id"], {}).get("files")}

    def commit(self, batch):
        """Give the copies their names, if they are still the accepted ones."""
        s = self.store
        if not batch:
            return
        with s.lock, self.alone():
            s.refresh()
            self.load()
            want = self.wanted(batch)
            batch = {id: b for id, b in batch.items() if self.same(b[0], want.get(id)) and s.cases[id]["files"] == b[0]["files"]}
            self.mark()
            for id, (x, _) in batch.items():
                self.clear(x["file"], self.have.get(id) or x)  # somebody else's file can have this name
            self.have.update({id: x for id, (x, _) in batch.items()})
            self.save()
            for x, tmp in batch.values():
                insist(lambda: os.replace(tmp, self.folder / x["file"]))

    def finish(self, now):
        """The table, and whether anything is still to come."""
        s = self.store
        with s.lock, self.alone():
            s.refresh()
            self.load()
            want, cases, said, mode = self.wanted(), list(s.cases.values()), s.said(), s.mode()
            rows = sorted((x["file"], id, x["source"], want[id]["by"], bool(x["corrected"])) for id, x in self.have.items() if self.same(x, want.get(id)))
            self.ready = len(rows)
            self.left = {id: self.left.get(id, "It is being copied.") for id in want if not self.same(self.have.get(id), want[id])}
            open_ = [c["id"] for c in s.judged() if c["id"] not in want and s.decision(c, said.get(c["id"], {}), mode)[0] != "reject"]
            early = len(cases) - len(s.judged()) + len([id for id in self.paths if id not in s.cases])
            if not cases:
                return
            table = s.csv([["file", "case", "source", "accepted_by", "corrected"], *map(list, rows)]).encode()
            self.folder.mkdir(exist_ok=True)
            self.work.mkdir(exist_ok=True)
            why = [*([f"{count(len(open_), 'image')} wait{'s' if len(open_) == 1 else ''} for a person: {some(open_)}."] if open_ else []),
                   *([f"{count(early, 'image')} {'is' if early == 1 else 'are'} not judged yet."] if early else []),
                   *(f"{id} is accepted, but its mask is not here. {x}" for id, x in list(self.left.items())[:10])]
            if why:
                self.mark("\n".join(["This folder is not complete.", "", *why, "", f"To go on: {to_open(s)}", "This file goes away by itself when nothing is left to do.", ""]))
            if not (f := self.folder / TABLE).is_file() or f.read_bytes() != table:
                swap_in(f, table, self.work)
            if not why:
                insist(lambda: (self.folder / OPEN).unlink(missing_ok=True))
            known = {x["file"] for x in self.have.values()}
            strange = sorted(f.name for f in os.scandir(self.folder) if f.name not in known and f.name.lower().endswith(readers.TYPES) and not f.name.startswith("."))
            self.strange = strange
            self.trouble = f"The folder approved also holds {some(strange, 3)}, which did not come from this tool." if strange else None
            self.at = now  # what came in meanwhile has another number, so it is not missed

    def sorted_out(self, accepted):
        """Of these accepted cases: the files that are here, and {case: why its mask is held back}. Together they are always all of them."""
        there = {id: self.have[id]["file"] for id in accepted if id in self.have and id not in self.left}
        return list(there.values()), {id: self.left.get(id) or self.trouble or "It is not copied yet." for id in accepted if id not in there}

    def zip(self, out):
        """All of it as one file, written to something that can only be written to."""
        with self.store.lock:
            files = sorted(x["file"] for x in self.have.values())
            small = {n: (self.folder / n).read_bytes() for n in (TABLE, OPEN) if (self.folder / n).is_file()}
        with zipfile.ZipFile(out, "w") as z:
            for n, data in small.items():
                z.writestr(f"approved/{n}", data)
            for n in files:
                z.write(self.folder / n, f"approved/{n}")


def to_open(store):
    """The command that opens the images which wait for a person."""
    folder = store.run.get("folder", "")
    return f"{NAME} {quote(folder)}" + ("" if str(store.path.parent) == folder and store.path.name == "results" else f" --results {quote(store.path)}")


def quote(path):
    import shlex
    return shlex.quote(str(path)) if os.name != "nt" else f'"{path}"'
