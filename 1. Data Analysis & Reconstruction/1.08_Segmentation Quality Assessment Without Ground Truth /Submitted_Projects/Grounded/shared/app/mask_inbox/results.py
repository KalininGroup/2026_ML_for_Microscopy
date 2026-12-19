"""The results folder, and the run that fills it.

    results/
      run.json         which judge, how far it is, and one entry per case
      cases/           per case: the entry (.json, written last, so it means "judged"), the picture, a thumbnail, the packed masks
      answers.jsonl    what the person said. Lines are only ever added
      corrected/       copies of accepted masks, with what the person said filled in (correct.py)
      approved/        the way out: one mask for each accepted image, kept up to date (approved.py)
      error-maps/      the error maps as files, when somebody asks for them (errormaps.py)
      pictures/        pictures to look at, the same way (pictures.py)
      scores.csv       one row per mask
      decisions.csv    one row per case: the tool's verdict and the person's, who wins
      exports/         copies that never change, of a window that is written on them (exports.py)
      messages.jsonl   for a lab: what it is told (lab.py)
      seen.jsonl       which image each mask came with, and when. Lines are only ever added
"""
import collections, contextlib, csv, datetime, io, itertools, json, multiprocessing, os, pathlib, sys, threading, time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from . import judge as judges
from . import FORMAT, NAME, OBJECTS, Problem, correct, home, judging, kinds, readers, upnext
from .approved import Approved
from .judging import MODES, insist, swap_in

NEXT = ("image again", "segment again")
SAYS = ("mask", "others", "else", "unsure")  # or the number of a class
OURS = ("run.json", "answers.jsonl", "messages.jsonl", "seen.jsonl", "scores.csv", "decisions.csv")


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


@contextlib.contextmanager
def one_at_a_time(f):
    """On Windows, two windows that add to a file at the same moment can write over each other's lines. Other systems prevent that."""
    if os.name != "nt":
        yield
        return
    import msvcrt
    with open(f, "ab") as held:
        for left in range(3000, -1, -1):  # half a minute: a slow computer may keep a line waiting
            os.lseek(held.fileno(), 1 << 30, os.SEEK_SET)  # far behind the end, as nobody can read a byte that is locked
            try:
                msvcrt.locking(held.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except PermissionError:
                if not left:
                    raise
                time.sleep(.01)
            except OSError:  # a network drive without locks
                yield
                return
        try:
            yield
        finally:
            msvcrt.locking(held.fileno(), msvcrt.LK_UNLCK, 1)


def add_lines(f, lines):
    """Add to a file of lines. Returns only once they are on disk. If that fails, none of them is in the file."""
    text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines).encode()
    with one_at_a_time(f), open(f, "ab+", buffering=0) as out:  # no buffer: closing the file would try to write the rest after all
        end = out.seek(0, os.SEEK_END)
        if end:
            out.seek(-1, os.SEEK_END)
            if out.read(1) != b"\n":
                text = b"\n" + text
        done = 0
        try:
            while done < len(text):  # a full disk may take a part
                done += out.write(text[done:])
            os.fsync(out.fileno())
        except BaseException:
            if os.fstat(out.fileno()).st_size == end + done:  # not if another process has added its own since
                out.truncate(end)
            raise


def read_lines(f):
    out = []
    for raw in (f.read_bytes() if f.exists() else b"").decode("utf-8", "replace").split("\n"):
        try:
            line = json.loads(raw)
            line["kind"]
            out.append(line)
        except (ValueError, KeyError, TypeError):
            pass  # the end of a line that was being written when the power went
    return out


def same(a, b):
    """Is this the same folder, also if it was typed with other capitals, or through a link?"""
    try:
        return str(a) == str(b) or os.path.samefile(a, b)
    except OSError:
        return False


# The folders that were opened on the page, the last one first: {"folder", "results"}. In a file of this user, as a browser forgets them with another port
def used():
    try:
        return [x for x in json.loads((home() / "folders.json").read_text(encoding="utf-8")) if isinstance(x["folder"], str) and isinstance(x["results"], str)]
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return []


def use(folder, results):
    try:
        f, new = home() / "folders.json", {"folder": str(folder), "results": str(results)}
        f.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        swap_in(f, json.dumps([new, *(x for x in used() if x["folder"] != new["folder"])][:100], ensure_ascii=False).encode())
    except (OSError, RuntimeError):
        pass  # then it is not offered the next time. Nothing else is lost


def place(folder, wish=None):
    """Where the results of this folder are. wish: the place that came with the command, unless it holds those of another folder. Else where they were the last time, or in the folder itself."""
    if wish and (not (was := kinds.before(wish)) or same(was["folder"], folder)):
        return pathlib.Path(wish)
    last = next((x["results"] for x in used() if x["folder"] == str(folder)), None)
    return pathlib.Path(last if last and (was := kinds.before(last)) and same(was["folder"], folder) else pathlib.Path(folder, "results"))


class Busy(Problem):
    pass


class Lock:
    """One run per results folder. The system lets go of it when the process ends, however it ends."""
    def __init__(self, path):
        self.path = path
        try:
            self.f = open(path, "ab")
        except OSError as e:
            raise Problem(f"Results cannot be saved in {path.parent}: {e.strerror or e}.")
        try:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # Windows
            import msvcrt
            try:
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            except PermissionError:
                self.busy()
            except OSError:
                pass  # as below
        except BlockingIOError:
            self.busy()
        except OSError:
            pass  # some network drives have no locks. Better to work without one than not at all

    def busy(self):
        self.f.close()
        raise Busy(f"Another run is working in {self.path.parent}. Stop that one first.")

    def close(self):
        self.f.close()


class Store:
    """What is in one results folder, in memory and on disk. Every change of a case gets a number, so the page can ask what is new."""
    def __init__(self, path, create=False):
        self.path, self.lock = pathlib.Path(path).expanduser().resolve(), threading.RLock()
        self.run, self.cases, self.revs, self.rev, self.lines, self.heard, self.seen, self.warning = {}, {}, {}, 0, [], 0, None, None
        self.moved, self.wrote, self.born, self.known, self.saved, self.given = time.time(), 0, {}, 0, 0, 0
        self.scenes = upnext.Scenes(self.path / "cases")
        self.arrived = []  # the last cases that came in, for the page
        self.same = set()  # sent back by a person, and then the same files came once more
        self.approved = Approved(self)
        try:
            if create:
                theirs = [n for n in OURS if (self.path / n).exists()]
                if theirs and not (self.path / "cases").is_dir():
                    raise Problem(f"{self.path} already holds a {theirs[0]} that this tool did not make. Choose another place for the results.")
                if not theirs and self.path.is_dir() and (self.path.name in ("masks", "segmentations") or readers.pictures(self.path)):
                    raise Problem(f"{self.path} holds images or masks. Choose another place for the results.")
                (self.path / "cases").mkdir(parents=True, exist_ok=True)
            elif not (self.path / "run.json").is_file():
                raise Problem(f"There are no results in {self.path}. Choose the folder that holds run.json.")
        except OSError as e:
            raise Problem(f"Results cannot be saved in {self.path}: {e.strerror or e}. Choose another place for them.")
        self.read()
        self.approved.load()
        self.approved.live = True

    def put(self, entry):
        with self.lock:
            if self.cases.get(entry["id"]) != entry:
                self.rev += 1
                self.cases[entry["id"]], self.revs[entry["id"]] = entry, self.rev
                self.approved.drop(entry)

    def read(self, deep=True):
        with self.lock:
            f = self.path / "run.json"
            try:
                stamp = f.stat().st_mtime_ns
                run = json.loads(f.read_text(encoding="utf-8"))
                for entry in run.pop("cases"):
                    self.put(entry)
                self.run, self.seen = run, stamp
            except FileNotFoundError:
                pass
            except (ValueError, KeyError, TypeError, AttributeError):
                if not deep:
                    return
                self.warning = "run.json was damaged, so it was made again from the cases."
            if deep:  # run.json can be a moment behind when the tool was killed. The case files are never behind
                for f in sorted((self.path / "cases").glob("*.json")):
                    try:
                        entry = json.loads(f.read_text(encoding="utf-8"))
                        new, old = self.run.get("judge", {}).get("version"), self.cases.get(entry["id"], {}).get("files")
                        if f.stem == entry["file"] == judging.file_name(entry["id"]) and entry["judge"] == (new or entry["judge"]) and entry["files"] == (old or entry["files"]):
                            self.put(entry)  # not if it is left from before the judge or the files changed
                    except (ValueError, KeyError, TypeError):
                        pass  # it counts as not judged
            self.listen()

    def gone(self):
        """A sentence if the whole folder is away, as with a stick that was pulled out."""
        return None if self.path.is_dir() else f"The results folder {self.path} cannot be found, so nothing can be saved. Was a disk or a stick taken out?"

    def refresh(self):
        """Pick up what another process did: a run without a page, or a second page."""
        with self.lock:
            was = self.rev
            try:
                if (self.path / "run.json").stat().st_mtime_ns != self.seen:
                    self.read(deep=False)
            except OSError:
                pass
            self.listen()
            if self.rev != was:
                self.approved.kick()  # the other one put masks there too, and the page says how many

    # What the person said
    def listen(self):
        with self.lock:  # another thread may be reading the same news. Without waiting for it, this one would go on with the old
            self.read_news()

    def read_news(self):
        f = self.path / "seen.jsonl"
        size = f.stat().st_size if f.exists() else 0
        if size != self.known:
            self.known = size
            lines = read_lines(f)
            for line in lines:
                if line.get("mask"):
                    self.born.setdefault(line.get("case"), {})[line["mask"]] = line.get("image")
            self.arrived = [{"time": t, "case": id, "posted": by} for t, id, by in dict.fromkeys((x["time"], x.get("case"), x.get("posted", False)) for x in lines if x.get("time"))][-20:]
            self.rev += 1
        f = self.path / "exports.jsonl"
        size = f.stat().st_size if f.exists() else 0
        if size != self.given:  # another window exported, so what is new since then is something else now
            self.given = size
            self.rev += 1
        f = self.path / "answers.jsonl"
        size = f.stat().st_size if f.exists() else self.heard
        if size == self.heard:
            return
        self.heard, self.lines = size, read_lines(f)
        for id in {line.get("case") for line in self.lines} & set(self.cases):
            self.rev += 1
            self.revs[id] = self.rev

    def mode(self):
        return next((line["mode"] for line in reversed(self.lines) if line["kind"] == "mode" and line.get("mode") in MODES), "balanced")

    def turn(self):
        """How many times the person has decided about an image."""
        return sum(line["kind"] == "decision" and bool(line.get("outcome")) and not line.get("like") for line in self.lines)

    def drop(self, waiting, ours):
        """The first waiting image of a drop in quality (upnext.py), or None. Not one that the person has put away: it only comes back for a drop that began later."""
        found = upnext.drop(self.cases.values(), ours)
        if not found or found[1] <= max((line["at"] for line in self.lines if line["kind"] == "drop" and type(line.get("at")) in (int, float)), default=-1):
            return None
        since = sorted((c["at"], c["id"]) for c in waiting if c.get("at", 0) >= found[1])
        return since[0][1] if since else None

    def waits(self, said):
        """The images that wait for the person."""
        mode = self.mode()
        return [c for c in self.judged() if self.decision(c, said.get(c["id"], {}), mode)[0] == "review"]

    def free(self, waiting, said):
        """Of those, the ones nobody has begun with, and that nothing speaks against. Only these may be shown in an overview (upnext.py)."""
        theirs = {line.get("case") for line in self.lines if line["kind"] in ("answer", "decision", "spot")}
        return [c for c in waiting if c["id"] not in theirs and c["status"] == "done" and "problem" not in c and not said.get(c["id"], {}).get("held")]

    def series(self, free, said):
        """(the image the person accepted last, those that look the same and are still free), or None."""
        last = next((self.cases.get(line.get("case")) for line in reversed(self.lines) if line["kind"] == "decision" and line.get("outcome") and not line.get("like")), None)
        return (last, like) if last and last["status"] == "done" and upnext.leads(last, said.get(last["id"], {})) and (like := self.scenes.like(last, free)) else None

    def later(self, ids):
        """Did the person put the overview of this scene off?"""
        return any(line["kind"] == "later" and not set(ids).isdisjoint(line.get("cases") or []) for line in self.lines)

    def said(self, only=None):
        """For each case: what the person said that still holds, and why the tool may not accept it ("held"). An answer is about one
        place, so it holds while the files are the same and the judge marks that place. A decision holds while the files are the same."""
        out, decided, found, spots, reopened = {}, {}, {}, {}, set()

        def stale(id, files):  # say() refuses this, but a file from before it did may hold it: the mask that was accepted is not the one on the screen any more
            if decided.get(id, {}).get(files, {}).get("corrected"):
                del decided[id][files]
                reopened.add((id, files))
        for line in self.lines:
            c = self.cases.get(line.get("case"))
            if not c or line["kind"] == "mode" or not c.get("files") or only and c["id"] != only:
                continue
            s, files = out.setdefault(c["id"], {"flags": {}}), line.get("files")
            if line["kind"] == "spot":  # a mistake they drew around themselves. It is about the image, so it holds for every judge
                image = readers.parts(files)[0]
                spots.setdefault(c["id"], {}).pop(line["spot"], None)
                stale(c["id"], files)
                if line.get("says") is not None and image == readers.parts(c["files"])[0]:
                    spots[c["id"]][line["spot"]] = line
                continue
            if line["kind"] == "decision":  # only the last one about the same files counts. Undone, the ones about other files stand as before
                d = decided.setdefault(c["id"], {})
                d.pop(files, None)
                d[files] = line
                reopened.discard((c["id"], files))
                continue
            stale(c["id"], files)
            found.setdefault(c["id"], {})[files, line.get("source"), line.get("slice"), *line.get("box", ())] = line.get("says") in ("others", "else") or type(line.get("says")) is int and line.get("person_says") != line.get("mask_says")
            m = self.which(c, line)
            if files == c["files"] and c.get("masks") and m is not None and (p := self.same_place(c, m, line)) is not None:
                key = f"{m}:{p}"
                s["flags"].pop(key, None)
                if line.get("says") is not None:  # 0 is a class too: the background
                    s["flags"][key] = line["says"]
        for id, c in [(only, self.cases[only])] if only in self.cases else self.cases.items():
            stand = [line for line in decided.get(id, {}).values() if line.get("outcome")]
            if stand and stand[-1].get("files") == c["files"] and (stand[-1]["outcome"] != "accept" or self.which(c, stand[-1]) is not None):
                line, m = stand[-1], self.which(c, stand[-1])
                out[id].update(outcome=line["outcome"], next=line.get("next_step") or "", **({} if m is None else {"mask": m}), **({"like": line["like"]} if line.get("like") else {}))
                if line.get("corrected"):
                    out[id]["corrected"] = {k: line["corrected"][k] for k in ("file", "places", "pixels", "key", "digest") if k in line["corrected"]}
            elif held := "answers" if (id, c.get("files")) in reopened else self.held(c, stand, found.get(id, {}), spots.get(id, {})):
                out.setdefault(id, {"flags": {}})["held"] = held
                if held in ("changed", "kind"):
                    out[id]["earlier"] = stand[-1]["outcome"]
            mine = {n: line for n, line in sorted(spots.get(id, {}).items()) if line["files"] == c["files"]}  # by their numbers, as the page can only have them in that order: the later one is on top. About other masks it only counts in held()
            if mine and c.get("masks"):
                out[id]["spots"] = {n: {**line["shape"], "says": line["says"], "by": [line["by"].get(m["source"]) for m in c["masks"]]} for n, line in mine.items()}
        return out

    def held(self, c, stand, found, spots):
        """Why the tool may not accept this case by itself, or None. stand: the decisions of a person that nobody took back, about
        earlier files. found: their answers. All of them count, not only the last: what a person turned down once, the tool never takes."""
        image, masks = readers.parts(c.get("files"))
        if stand:
            last = stand[-1]
            was, old = readers.parts(last.get("files"))
            came = was and (image != was if last.get("next_step") == "image again" else set(masks.values()) - set(old.values()))
            if was == image and old == masks:
                return "kind"  # the same files. They said something else about what is in them
            if last["outcome"] == "accept" or not came:
                return "changed"  # since they decided, and not in the way they asked for
        if not c.get("order"):
            return None
        best = readers.content(c["files"], c["masks"][c["order"][0]]["source"])
        for line in stand:
            was, old = readers.parts(line.get("files"))
            if was == image and line.get("next_step") == "image again":
                return "sent back"
            if was == image and line.get("next_step") == "segment again" and best in old.values():
                return "turned down"
        for (files, source, *_), wrong in found.items():
            if wrong and (readers.parts(files)[0], readers.content(files, source)) == (image, best):
                return "mistake"
        for line in spots.values():
            if any(k != line["says"] and readers.content(line["files"], source) == best for source, k in line["by"].items()):
                return "mistake"
        return "old masks" if self.old_masks(c["id"], c["files"]) else None

    # Which image each mask came with. Kept for ever, as the files in the folder do not say it
    def old_masks(self, id, files):
        """The masks that came with another image than the one that is there now."""
        image, masks = readers.parts(files)
        born = self.born.get(id, {})
        return [m for m in masks.values() if not m.startswith("bad") and born.get(m, image) != image]

    def remember(self, cases, posted=False):
        """Write down which image the masks of these cases came with. The first time counts, also when a lab sends an old mask together
        with a new image: two images do not give the same mask to the last pixel. An upload (posted) leaves a line also if nothing in it
        is new, as the lab wants to see that it came. "here": a sample that the page sent itself."""
        new, time_ = [], now()
        for id, files in cases:
            image, masks = readers.parts(files)
            born = self.born.setdefault(id, {})
            if image and not image.startswith("bad"):
                for m in set(masks.values()):
                    if not m.startswith("bad") and m not in born:
                        born[m] = image
                        new.append({"time": time_, "kind": "came", "case": id, "image": image, "mask": m, **({"posted": posted} if posted else {})})
            if posted and not new:
                new.append({"time": time_, "kind": "came", "case": id, "posted": posted})
        if new:
            add_lines(self.path / "seen.jsonl", new)

    def came_again(self, id):
        """Somebody brought the files of this case once more, and they hold the same. After a person sent it back, the page says so."""
        with self.lock:
            if self.said(id).get(id, {}).get("outcome") == "reject":
                self.same.add(id)
                self.rev += 1
                self.revs[id] = self.rev

    def same_place(self, c, m, line):
        """The number that the place of an answer has now, or None. An answer is about a spot in the image, so it stays with that spot when
        the list gets another order, or another judge marks the same spot."""
        words = {k: line.get(k) for k in ("slice", "box", "mask_says", "others_say")}
        here = lambda p: {k: v for k, v in self.in_words(c, m, p, None).items() if k in words} == words
        return next((p for p in range(len(c["masks"][m]["flags"])) if here(p)), None)

    @staticmethod
    def which(c, line):
        """The mask a line is about. By the name of its source, as the numbers shift when a mask cannot be read for once."""
        if not line.get("mask") or "masks" not in c:
            return line["mask"] - 1 if line.get("mask") else None
        return next((i for i, m in enumerate(c["masks"]) if m["source"] == line.get("source")), None)

    def say(self, lines):
        """Check what the page sends and write it down. Returns only once it is on disk."""
        with self.lock:
            done, open_, series = [], {}, None
            for line in lines:
                kind = line.get("kind")
                if kind == "mode":
                    if line.get("mode") not in MODES:
                        raise Problem("There is no such mode.")
                    done.append({"time": now(), "kind": "mode", "mode": line["mode"]})
                    continue
                if kind == "later":  # "Not now" about the overview of a scene: it does not open by itself again, in no window and on no later day
                    if not isinstance(line.get("cases"), list) or not all(isinstance(id, str) and id in self.cases for id in line["cases"]):
                        raise Problem("There is no such image.")
                    done.append({"time": now(), "kind": "later", "cases": line["cases"]})
                    continue
                if kind == "drop":  # they have seen it
                    done.append({"time": now(), "kind": "drop", "at": max((c.get("at", 0) for c in self.cases.values()), default=0)})
                    continue
                c = self.cases.get(line.get("case"))
                if not c or c["status"] not in ("done", "failed") or line.get("files") != c["files"] or line.get("judge") != c["judge"]:
                    raise Problem("This image or its masks changed since you opened it. Look at it again before you decide.")
                if kind == "decision" and "saw" in line and line["saw"] != self.said(c["id"]).get(c["id"], {}).get("outcome"):
                    raise Problem("This image was decided in another window a moment ago. Look at it again.")
                if kind == "decision":
                    open_[c["id"]] = not line.get("outcome")
                elif not open_.get(c["id"], not self.said(c["id"]).get(c["id"], {}).get("outcome")):  # else the mask that was accepted and the one on the screen are two
                    raise Problem("You decided about this image. Undo that first, then change your answers.")
                new = {"time": now(), "kind": kind, "case": c["id"]}
                if kind == "spot":
                    done.append({**new, **self.spot(c, line), "files": c["files"], "judge": c["judge"], "placeholder_scores": c["placeholder_scores"]})
                    continue
                m = line.get("mask")
                if m is not None and not (type(m) is int and 1 <= m <= len(c["masks"])):
                    raise Problem("There is no such mask.")
                if kind == "decision":
                    outcome, step = line.get("outcome"), line.get("next_step")
                    if outcome not in ("accept", "reject", None) or (outcome == "accept") != (m is not None) or (outcome == "reject") != (step in NEXT):
                        raise Problem("That is not a decision.")
                    new.update(outcome=outcome, mask=m, source=m and c["masks"][m - 1]["source"], next_step=step if outcome == "reject" else "")
                    if line.get("like") is not None:  # one of an overview: ticked, or taken out of it
                        if series is None:
                            self.scenes.look([x for x in self.judged() if x["id"] == line["like"] or x["id"] in {y.get("case") for y in lines}], 60)
                            said = self.said()
                            series = self.series(self.free(self.waits(said), said), said) or ({"id": None}, [])
                        if line["like"] != series[0]["id"] or c["id"] not in series[1] or outcome == "reject" or line.get("corrected") or m not in (None, c["order"][0] + 1):
                            raise Problem("These images changed since you opened them. Look at them again.")
                        new["like"] = line["like"]
                    if line.get("corrected"):
                        new["corrected"] = correct.write(self, c, m - 1, line["corrected"])
                elif kind == "answer":
                    p, says = line.get("place"), line.get("says")
                    if m is None or type(p) is not int or not 1 <= p <= len(c["masks"][m - 1]["flags"]) or not (says in (*SAYS, None) if type(says) is not int else 0 <= says < len(c["classes"])):
                        raise Problem("That is not an answer.")
                    new.update(mask=m, source=c["masks"][m - 1]["source"], place=p, **self.in_words(c, m - 1, p - 1, says), says=says)
                else:
                    raise Problem("That is neither an answer nor a decision.")
                done.append({**new, "files": c["files"], "judge": c["judge"], "placeholder_scores": c["placeholder_scores"]})
            # The last corrected file of each case, also if its decision does not hold any more
            stuck, before = [], {x["case"]: next((y["corrected"] for y in reversed(self.lines) if y["kind"] == "decision" and y.get("case") == x["case"] and y.get("corrected")), None) for x in done if x["kind"] == "decision"}
            try:
                with self.approved.alone():
                    self.approved.before(done)  # a mask that is not accepted any more leaves the folder first
                    f = self.path / "answers.jsonl"
                    add_lines(f, done if f.exists() else self.lines + done)  # somebody deleted it while the tool was open: what it held still counts
            except BaseException:
                self.approved.kick()  # nothing was said, so what left comes back
                raise
            self.listen()
            self.same -= {x["case"] for x in done if x["kind"] == "decision"}
            for id, old in before.items():  # a corrected mask that is not accepted any more must not lie there as if it were
                new = self.said(id).get(id, {}).get("corrected")
                if old and (not new or new["file"] != old["file"]):
                    try:
                        insist((self.path / old["file"]).unlink, True)
                    except PermissionError:
                        stuck.append(old["file"])
            self.tables(scores=False)
            if stuck:  # what they said is saved, so this must not look like an error
                self.warning = f"{stuck[0]} is not accepted any more, and could not be deleted. Is it open in another program? Delete it yourself."

    def spot(self, c, line):
        """A mistake that a person drew around, checked, with what each mask has inside it."""
        n, says, path, (X, Y, _) = line.get("spot"), line.get("says"), line.get("path"), c.get("raw", (0, 0, 0))
        if says is None and type(n) is int:
            return {"spot": n, "says": None}
        if c.get("slices") != 1 or type(says) is not int or not 0 <= says < len(c["classes"]):
            raise Problem("That cannot be marked here.")
        if not (isinstance(path, list) and 3 <= len(path) <= 5000 and all(isinstance(p, list) and len(p) == 2 and all(type(v) in (int, float) and 0 <= v <= most for v, most in zip(p, (X, Y))) for p in path)):
            raise Problem("That outline cannot be used. Draw it again.")
        shape, by = correct.look(self, c, path, says)
        if type(n) is not int:
            n = 1 + max((x["spot"] for x in self.lines if x["kind"] == "spot" and x.get("case") == c["id"]), default=0)
        return {"spot": n, "says": says, "person_says": c["classes"][says], "path": [[round(v, 1) for v in p] for p in path], "shape": shape, "by": by}

    @staticmethod
    def in_words(c, m, p, says):
        """The same answer for someone who reads the file: which slice and pixels of the original, and which class."""
        f, names, (step, deep) = c["masks"][m]["flags"][p], c["classes"], c["step"]
        here, there = names[f["says"]], None if f["others"] is None else names[f["others"]]
        return {"slice": f["z"] * deep + 1, "box": [min(v * step, c["raw"][i % 2]) for i, v in enumerate(f["box"])], "mask_says": here, "others_say": there or "",
                "person_says": {"mask": here, "others": there or f"not {here}", "else": "a mix, or something else", "unsure": "not sure"}.get(says) if type(says) is not int else names[says]}

    # Files for people and other programs
    def judged(self):
        return [c for c in self.cases.values() if c["status"] in ("done", "failed")]

    def decision(self, c, said, mode):
        tool = c.get("verdict", {}).get(mode, "")  # none yet: it is waiting to be judged again
        if said.get("outcome"):
            return said["outcome"], "person", "" if said.get("mask") is None else said["mask"] + 1, said.get("next", ""), tool
        if said.get("held") in ("changed", "kind", "answers") or said.get("held") and tool == "accept":
            return "review", "", "", "", tool
        return tool, "" if tool == "review" else "tool", c["order"][0] + 1 if tool == "accept" else "", "", tool

    def decided(self):
        """How many decisions of a person hold."""
        with self.lock:
            return sum(bool(s.get("outcome")) for s in self.said().values())

    def count(self):
        """How many cases went where, and how many of those that wait for a person had a file or a judge that failed."""
        said, mode = self.said(), self.mode()
        went = [(self.decision(c, said.get(c["id"], {}), mode)[0], c) for c in self.judged()]
        n = collections.Counter(k for k, _ in went)
        return {**{k: n[k] for k in ("accept", "review", "reject")}, "broken": sum(k == "review" and (c["status"] == "failed" or "problem" in c) for k, c in went)}

    def table(self, name, cases=None):
        said, mode, pc = self.said(), self.mode(), lambda x: "" if x is None else round(100 * x, 1)
        if name == "decisions":
            rows = [["case", "outcome", "decided_by", "mask", "next_step", "tool_said", "mode", "placeholder_scores", "source", "corrected", "looks_like"]]
            listed = [c for c in self.cases.values() if c["status"] in ("done", "failed") or said.get(c["id"], {}).get("outcome")]
            for c in listed:
                what = self.decision(c, said.get(c["id"], {}), mode)
                source = c["masks"][what[2] - 1]["source"] if what[2] and c.get("masks") else ""  # none while the case is being judged again
                rows.append([c["id"], *what, mode, c.get("placeholder_scores", self.run.get("placeholder_scores", True)), source, said.get(c["id"], {}).get("corrected", {}).get("file", ""), said.get(c["id"], {}).get("like", "")])
        elif name == "scores":
            # One column for each reason the judge gave, whatever they are called, after the columns that are always there
            cases = self.judged() if cases is None else cases
            keys = list(dict.fromkeys(r["key"] for c in cases for m in c["masks"] for r in m["reasons"]))
            rows = [["case", "rank", "mask", "source", "rank_score", "quality", "places_to_check", "placeholder_scores", *keys]]
            for c in cases:
                for i in c["order"]:
                    m = c["masks"][i]
                    rows.append([c["id"], judging.rank(c, i), i + 1, m["source"], pc(m["rank_score"]), pc(m["quality"]),
                                 "" if m.get("blind") else len(m["flags"]), c["placeholder_scores"], *(pc({r["key"]: r["score"] for r in m["reasons"]}.get(k)) for k in keys)])
        else:
            rows = [["case", "mask", "place", "slice", "box_x0_y0_x1_y1", "mask_says", "others_say", "person_says", "placeholder_scores"]]
            for id, s in said.items() if cases is None else [(c["id"], said.get(c["id"], {"flags": {}})) for c in cases]:
                for key, says in s["flags"].items():
                    (m, p), c = map(int, key.split(":")), self.cases[id]
                    w = self.in_words(c, m, p, says)
                    rows.append([id, m + 1, p + 1, w["slice"], " ".join(map(str, w["box"])), w["mask_says"], w["others_say"], w["person_says"], c["placeholder_scores"]])
                for n, f in s.get("spots", {}).items():  # drawn by the person
                    c = self.cases[id]
                    rows.append([id, "", f"drawn {n}", 1, " ".join(str(min(v * c["step"][0], c["raw"][i % 2])) for i, v in enumerate(f["box"])), "", "", c["classes"][f["says"]], c["placeholder_scores"]])
        return self.csv(rows)

    @staticmethod
    def csv(rows):
        buf = io.StringIO()
        # A cell that starts like a formula would run in a spreadsheet, and file names come from anywhere
        csv.writer(buf, lineterminator="\n").writerows([f"'{v}" if isinstance(v, str) and v[:1] in ("=", "+", "-", "@") else v for v in row] for row in rows)
        return buf.getvalue()

    def tables(self, scores=True):
        with self.lock:
            self.listen()  # the person may be deciding in another process, on the page
            self.warning = None
            for name in ("decisions", "scores")[:2 if scores else 1]:
                try:
                    swap_in(self.path / f"{name}.csv", self.table(name).encode())
                except OSError as e:  # never an error for the person: it is made from the other files, so nothing is lost
                    why = f"{e.strerror or e}." if not isinstance(e, PermissionError) else "It is open in another program. Close it there." if os.name == "nt" else f"This account may not write in {self.path}."
                    self.warning = f"{name}.csv could not be updated. {why}"
            self.approved.kick()

    def write(self, force=True):
        """run.json and the two tables. They hold every case, so during a run they are written once a second at most."""
        with self.lock:
            if not force and time.time() - self.wrote < 1:
                return
            self.wrote, self.run["updated"] = time.time(), now()
            self.listen()
            self.saved = self.rev
            swap_in(self.path / "run.json", json.dumps({**self.run, "cases": list(self.cases.values())}, separators=(",", ":"), ensure_ascii=False).encode())
            self.seen = (self.path / "run.json").stat().st_mtime_ns
            self.tables()


class Runner:
    """Judges what is not judged yet, a few cases at a time, in processes of their own. With a door (lab.py), cases also come in by web call."""
    def __init__(self, store, folder, object, spec="built-in", workers=None, watch=False, on_case=None, door=None, change=False, numbers=None):
        self.kind = kinds.kind(object, numbers, store.run)  # with the name and numbers of an earlier run, if they are not given
        object = self.kind["object"]
        self.ours = judges.shipped(spec) if spec != "sample" else None  # the name of a judge that comes with the tool
        self.kind["deep"] = OBJECTS[object].get("deep") if judges.shipped(spec) else None  # a judge of their own may take both
        self.store, self.object, self.spec, self.watch, self.on_case = store, object, spec, watch or bool(door), on_case or (lambda c: None)
        self.folder, self.door = pathlib.Path(folder).expanduser().resolve(), door
        self.workers = min(60, workers or max(1, min(4, (os.cpu_count() or 2) - 1)))  # Windows cannot wait for more at once
        before = store.run.get("folder")
        if before and not same(before, self.folder) and pathlib.Path(before).is_dir() and store.path.parent != self.folder:  # in the folder itself they came along with a copy of it, and what was decided is about what is in the files
            raise Problem(f"{store.path} holds the results of another folder, {before}. Choose another place for these.")
        name = store.run.get("judge", {}).get("name")
        if self.ours and store.run.get("placeholder_scores") is False and not judges.ours(name):
            raise Problem(f"{store.path} holds the results of another judge, {name}. Start the tool with that one, --judge FILE.py:{name}, or choose another place for these results.")
        was = store.run.get("object", object), store.run.get("called", self.kind["name"])  # with change, the person said so. Their decisions were about the other kind, so each comes back to them: see held()
        if not change and (was[0] != object or was[1].casefold() != self.kind["name"].casefold()) and any(s.get("outcome") for s in store.said().values()):
            raise Problem(f"{store.path} holds your decisions about {judging.as_word(was[1])}. Choose that kind, or another place for these results.")
        found = readers.scan(self.folder, empty=self.watch)  # says at once if the folder is no good
        self.judge = judging.load_judge(spec)[1]
        was, self.renewed = store.run.get("judge", {}), []
        if store.judged() and was.get("version") != self.judge["version"]:  # nobody should wonder why the lists look different today
            before, now_ = judges.ours(was.get("name")) or was.get("name"), self.judge["name"]
            self.renewed = [("The judge has changed since the last time" if before == now_ else f"The judge is another one: {now_}. Before it was {before}") + ". So all images are judged again. Your decisions stay. "
                            "So does each answer about a place that this judge marks too."]
        self.held, self.stopping, self.tried, self.alone, self.settling = Lock(store.path / ".lock"), threading.Event(), set(), set(), {}
        self.redo = set()  # on the list with their old result, and tried again now. So they do not count as done
        for f in [*(f for n in OURS for f in store.path.glob(f"{n}.*.tmp")), *(store.path / "cases").glob("*.tmp")]:
            f.unlink(missing_ok=True)  # left by one that was killed
        self.pool, self.began, self.finished, self.first, self.again, self.news = None, time.time(), 0, True, threading.Event(), threading.Event()
        store.run.update(format=FORMAT, tool=NAME, folder=str(self.folder), object=object, called=self.kind["name"], classes=self.kind["classes"], numbers=self.kind["numbers"], judge={k: self.judge[k] for k in ("name", "version")},
                         placeholder_scores=self.judge["placeholder"], started=now())
        if door:
            door.run = self
        self.todo = collections.deque(self.look())
        self.status("running")
        self.thread = threading.Thread(target=self.go, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def alive(self):
        return self.thread.is_alive()

    def done(self):
        return sum(c["id"] not in self.redo for c in self.store.judged())

    def status(self, status, error=None):
        with self.store.lock:
            self.store.run.update(status=status, error=error)
            self.store.moved = time.time()
            self.store.write()

    def look(self, busy=()):
        with self.door.lock if self.door else contextlib.nullcontext():  # no upload is moved in while we look
            if self.door:
                self.door.finish()
            return self.plan(readers.scan(self.folder, empty=self.watch), busy)

    def person_note(self):
        free = OBJECTS[self.object].get("free")
        return ["You decide about every image. The tool only ranks the masks and marks places."] if free else []

    def plan(self, found, busy):
        """The cases still to judge. A case is done when the same files were judged by the same judge. One that failed gets another
        chance in a new run, as the disk or the judge may have recovered."""
        here, todo = {case["id"] for case in found["cases"]}, []
        gone = [id for id in self.store.cases if id not in here]
        self.redo &= here
        with self.store.lock:
            for id in [id for id in gone if self.store.cases[id]["status"] not in ("done", "failed") and id not in busy]:
                old = self.store.cases[id]
                if old.get("was") in ("done", "failed"):  # its image went away before we could look at it again
                    self.store.put({k: v for k, v in old.items() if k != "was"} | {"status": old["was"]})
                else:
                    gone.remove(id); del self.store.cases[id], self.store.revs[id]
        # The limits of our judge were set on the masks we had. People must know that when the tool accepts masks from models of their own
        self.store.run["other_models"] = bool(self.ours) and self.object not in judges.card(self.ours).get("holds", []) and not OBJECTS[self.object].get("free") and not found.get("ours")
        odd = kinds.unfit(self.kind["name"], self.kind["deep"], found["cases"])
        self.store.run["notes"] = ([odd] if odd else []) + self.renewed + found["notes"] + self.person_note() + ([f"{len(gone)} image{'s are' if len(gone) > 1 else ' is'} no longer in the folder. The results are kept."] if gone else [])
        queued, came, touched = {case["id"] for case in self.todo} if not self.first else (), [], set()
        if self.first:
            every = [f for case in found["cases"] for f in readers.files_of(case)]
            readers.load_stamps(self.store.path / ".stamps.json")
            touched = {case["id"] for case in found["cases"] if not all(map(readers.known, readers.files_of(case)))}
            touched = touched if len(touched) < len(found["cases"]) else set()  # all of them: that is another copy of the folder, and no answer to a decision
            readers.warm(every)
            swap_in(self.store.path / ".stamps.json", readers.save_stamps(every))
        for case in found["cases"]:
            id, old = case["id"], self.store.cases.get(case["id"], {})
            if id in busy or id in queued:  # what was really read is compared at the end
                continue
            posted = bool(self.door) and id in self.door.posted
            if posted:
                self.door.posted.remove(id)
            rest, known = self.rest(case), all(readers.known(f) for f in readers.files_of(case))
            if not self.first and not known:
                touched.add(id)
            whole = posted or old.get("whole", False)  # it came in one upload, so nothing is late
            if self.watch and not whole and not known and rest < 1.9:  # still being written. Nobody decides about it meanwhile
                self.store.put({**old, "id": id, "object": self.object, "status": "moving", "was": old.get("was", old.get("status"))})
                continue
            case["files"] = readers.fingerprint(case, self.kind["tag"])
            came.append((id, case["files"]))
            by = self.door and self.door.missed.pop(id, None)
            if by:
                self.store.remember([(id, case["files"])], posted=by)
            same = old.get("files") == case["files"] and old.get("judge") == self.judge["version"]
            if same and id in touched:
                self.store.came_again(id)
            if same and old["status"] == "moving" and old.get("was") in ("done", "failed"):  # the same again
                old = {k: v for k, v in old.items() if k != "was"} | {"status": old["was"]}
                self.store.put(old)
            if same and (old["status"] == "done" and "problem" not in old or old["status"] in ("done", "failed") and (id, case["files"]) in self.tried):
                continue
            whole = posted or whole and old.get("files") == case["files"]
            need = 3 if len(case["masks"]) >= len(found["sources"]) and not self.store.old_masks(id, case["files"]) else 30
            if not (same and old["status"] in ("done", "failed")):  # one that had a problem stays on the list while it is tried again
                self.store.put(self.waits(case, whole))
            else:
                self.redo.add(id)
            if self.watch and not whole and rest < need:  # late masks get half a minute. One that came with another image is as good as missing
                continue
            self.tried.add((id, case["files"]))
            todo.append(case)
        self.store.remember(came)
        self.first = False
        return todo

    def rest(self, case):
        """For how many seconds the files of a case have been as they are. When the tool starts, their age says it."""
        seen = [readers.identity(f) for f in readers.files_of(case)]
        was = self.settling.get(case["id"])
        if not was or was[0] != seen:
            now_ = time.time()
            self.settling[case["id"]] = was = seen, min(now_, max(max(x[3:]) / 1e9 for x in seen)) if self.first and all(seen) else now_
        return time.time() - was[1]

    def waits(self, case, whole=False):
        return {"id": case["id"], "status": "waiting", "object": self.object, "files": case["files"], **({"whole": True} if whole else {})}

    def came(self, id):
        """An upload for this case is in the folder. From now on its old result counts for nothing: nobody can decide about it any more,
        and the lab is not told about it. On disk before the lab gets its answer."""
        case = next((c for c in readers.scan(self.folder, empty=True)["cases"] if c["id"] == id), None)
        if not case:
            return None
        case["files"] = readers.fingerprint(case, self.kind["tag"])
        with self.store.lock:
            self.store.remember([(id, case["files"])], posted="here" if id in self.door.ours else True)
            if self.store.cases.get(id, {}).get("files") != case["files"]:
                self.store.put(self.waits(case, True))
                if not self.alive():
                    self.store.write()
        self.news.set()
        return case["files"]

    def check(self, id):
        """Right before somebody decides or asks: are the files still the ones we know? The run itself only looks every two seconds."""
        c = self.store.cases.get(id)
        if c and c["status"] in ("done", "failed"):
            case = next((x for x in readers.scan(self.folder, empty=True)["cases"] if x["id"] == id), None)
            if case and (not all(map(readers.known, readers.files_of(case))) or readers.fingerprint(case, self.kind["tag"]) != c["files"]):
                self.unsure(id)
                self.news.set()

    def unsure(self, id):
        """Something went wrong while new files were moved in. Until the run has looked again, nothing holds for this case."""
        old = self.store.cases.get(id, {})
        self.store.put({**old, "id": id, "object": self.object, "status": "moving", "was": old.get("was", old.get("status"))})

    def go(self):
        """For a lab nobody may be there to press a button, so a run that failed tries again by itself."""
        try:
            for pause in itertools.chain((5, 15, 30), itertools.repeat(60)):
                if self.cycle() or not self.door:
                    return
                print(f"The run stopped and tries again in {pause} seconds. {self.store.run.get('error')}", file=sys.stderr, flush=True)
                self.again.wait(pause)
                self.again.clear()
                if self.stopping.is_set():
                    return
        finally:
            self.held.close()

    def cycle(self):
        """Judge until there is nothing left to do, or until stopped. False if something went wrong."""
        busy, looked = {}, time.time()
        try:
            if self.store.run["status"] == "failed":
                self.todo.clear()
                self.todo = collections.deque(self.look())
                self.status("running")
            while not self.stopping.is_set():
                while self.todo and self.room(busy):
                    self.submit(self.todo.popleft(), busy)
                if busy:
                    for f in wait(busy, timeout=.5, return_when=FIRST_COMPLETED).done:
                        if f in busy:
                            self.collect(f, busy)
                elif not self.watch:
                    self.status("finished")
                    return True
                else:
                    if self.store.run["status"] != "watching":
                        self.status("watching")
                    self.news.wait(2)  # an upload ends the wait
                    self.news.clear()
                if self.watch and (not self.todo or time.time() - looked > 2):
                    looked = time.time()
                    self.todo.extend(self.look({b["id"] for b in busy.values()}))
                    if self.todo and self.store.run["status"] != "running":
                        self.began, self.finished = time.time(), 0
                        self.status("running")
                if busy or self.store.rev != self.store.saved:  # also what another window decided, and cases that turned out to be unchanged
                    self.store.write(force=False)
            self.put_back(busy)
            self.status("paused")
            return True
        except Exception as e:
            import errno, traceback
            if not isinstance(e, (Problem, OSError)):
                traceback.print_exc()
            self.put_back(busy)
            try:
                self.status("failed", "The disk is full." if getattr(e, "errno", None) == errno.ENOSPC else str(e) if isinstance(e, Problem) else f"{type(e).__name__}: {e}")
            except OSError:  # nothing can be written any more. The page still hears it from memory
                self.store.run.update(status="failed", error="Results can no longer be saved. Is the disk full, or was it taken out?")
            return False
        finally:
            self.kill()

    def room(self, busy):
        """Big cases run alone, so memory stays bounded. So does a case that was running when a process died."""
        case = self.todo[0]
        if "big" not in case:
            n, width = readers.voxels(case["image"])
            case["big"] = n * (width + len(case["masks"])) > 200e6
        big = lambda c: c["big"] or c["id"] in self.alone
        return not busy or len(busy) < self.workers and not big(case) and not any(map(big, busy.values()))

    def submit(self, case, busy):
        if not self.folder.is_dir():
            raise Problem(f"The folder {self.folder} cannot be found any more.")
        self.pool = self.pool or ProcessPoolExecutor(self.workers, multiprocessing.get_context("spawn"), judging.start_worker)
        with self.store.lock:
            old = self.store.cases.get(case["id"], {})
            if old.get("status") == "waiting":
                self.store.put({**old, "status": "running"})
            self.store.moved = time.time()
        sent = {k: case[k] for k in ("id", "image", "masks", "files")}
        try:
            busy[self.pool.submit(judging.work, sent, self.kind, self.spec, str(self.store.path / "cases"))] = case
        except BrokenProcessPool:  # it broke a moment ago, and the cases in it are about to say so
            self.kill()
            self.todo.appendleft(case)

    def collect(self, f, busy):
        case = busy.pop(f)
        try:
            entry = f.result()
        except BrokenProcessPool:
            lost = [case, *busy.values()]
            busy.clear()
            self.kill()
            if len(lost) > 1:  # one of these did it. Run each by itself to find out which
                self.alone.update(c["id"] for c in lost)
                self.todo.extendleft(reversed(lost))
                return
            entry = self.crashed(case)
        if entry["judge"] != self.judge["version"]:  # it would count as out of date, and be judged again for ever
            raise Problem("The tool or the judge was changed while it ran. Start the tool again.")
        there = readers.fingerprint(case, self.kind["tag"])
        case["odd"] = case.get("odd", 0) + (there == case["files"] != entry["files"])
        if case["odd"] > 3:  # the files do not change, and still it reads something else each time. A disk that fails? Not for the tool to settle
            entry = self.crashed(case, "The files of this image give something else each time they are read.", "", "Check the disk, or copy the files again.")
        with self.store.lock:
            if not entry["files"] == there == case["files"]:  # replaced meanwhile, so this is about other files. Judge it again
                insist((self.store.path / "cases" / f"{entry['file']}.json").unlink, True)
                if self.store.cases.get(case["id"], {}).get("files") == case["files"]:
                    case["files"] = there
                    self.store.put(self.waits(case))
                self.store.remember([(case["id"], entry["files"]), (case["id"], there)])  # for a moment these were together, so that is where they belong
                if not self.watch:
                    self.todo.append(case)
                return
            self.store.put(entry)
            self.redo.discard(case["id"])
            self.finished += 1
            self.store.moved = time.time()
            self.store.write(force=False)
        self.on_case(entry)

    def crashed(self, case, why="The judge crashed on this image.", error="Its process stopped without a message. Often the computer ran out of memory.",
                fix="Fix the judge, or close other programs, and run the tool again."):
        entry = {"id": case["id"], "file": judging.file_name(case["id"]), "status": "failed", "object": self.object, "files": case["files"], "judge": self.judge["version"],
                 "placeholder_scores": self.judge["placeholder"], "classes": self.kind["classes"], "masks": [], "order": [], "verdict": dict.fromkeys(MODES, "review"),
                 "why": why, "error": error, "fix": fix, "seconds": 0}
        swap_in(self.store.path / "cases" / f"{entry['file']}.json", json.dumps(entry, separators=(",", ":")).encode())
        return entry

    def put_back(self, busy):
        self.kill()
        with self.store.lock:
            for c in list(self.store.cases.values()):
                if c["status"] == "running":
                    self.store.put({**c, "status": "waiting"})

    def kill(self):
        if self.pool:
            for p in list((self.pool._processes or {}).values()):
                p.kill()
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None

    def stop(self):
        """Stop now. A case that was half done is judged again next time."""
        self.stopping.set()
        self.again.set()
        self.news.set()
        if self.thread.ident:
            self.thread.join()
