"""An export: a copy that never changes, of a window that is written on it. For a person, or to hand on. What is always up to date is results/approved.

    results/exports/2026-12-16 1402/
        README.txt         what this is, which window, what is not in it
        export.json        the same for a program
        masks/approved/    the accepted masks, in the lab's file type and with its class numbers. Named like the image, so this tool opens the export
        images/            the lab's own images of those masks
        decisions.csv      one row for each image. "change": new, changed, taken back
        answers.csv        one row for each place where a person said what is there, if they did
        ranking.csv        one column, the files of the masks, best first for each image. scores.csv: the numbers behind it
        error-maps/        as in errormaps.py
        pictures/
    results/exports.jsonl  what each export gave for each image. Lines are only ever added

How the window is cut: at one moment, with the lock, each image has one state. What is new is what differs from what an earlier export gave. No clock is asked,
so nothing is lost or given twice, whoever decides meanwhile. Only exports that held at least the same parts count: who took pictures yesterday has no masks yet.
It is written beside its place and moved there when it is complete, so there is never half of one."""
import contextlib, datetime, errno, itertools, json, os, pathlib, re, secrets, shutil, zipfile
from . import NAME, SHOWN, OBJECTS, Problem, errormaps, readers, version
from .approved import count, quote, some
from .judging import insist, swap_in

PARTS = {"masks": "approved masks", "decisions": "decisions", "ranking": "ranking and scores", "error-maps": "error maps", "pictures": "pictures", "images": "images"}
README, ABOUT, LIST = "README.txt", "export.json", "exports.jsonl"
NONE = "open"  # the state of an image that has no decision now


def parts(words):
    got = [w for w in PARTS if w in words]
    if not got or set(words) - set(PARTS):
        raise Problem(f"Choose what to export: {', '.join(PARTS)}.")
    return got


def moment(text, end=False):
    """A day or a time, as the person wrote it, in seconds. end: the end of that day."""
    try:
        t = datetime.datetime.fromisoformat(text.strip())
        if end and len(text.strip()) <= 10:
            t += datetime.timedelta(days=1)
        return t.timestamp()
    except (ValueError, OverflowError, OSError):
        raise Problem(f"{text!r} is no date. Write it like 2026-12-16, or 2026-12-16T14:30.") from None


def when(text):
    return text[:16].replace("T", " ")


class Cut:
    """What an export holds: one state for each image, all of one moment. Made in an instant, so the page can show the numbers before anything is written.
    since: "last", "all", or a day. until: a day. checked: of the accepted masks only those that a person accepted."""
    def __init__(self, store, what, since="last", until=None, checked=False, without=()):
        from .results import now, read_lines
        self.store, self.parts, self.checked = store, parts(what), checked
        first, last = since not in ("last", "all") and since and moment(since), until and moment(until, True)
        self.days = None if since in ("last", "all") and not until else {"from": since if first else None, "until": until}
        try:
            self.paths = {c["id"]: c for c in readers.scan(store.run.get("folder") or "", empty=True)["cases"]}
        except Problem:
            self.paths = {}  # the images are away. What was copied to results/approved can still be exported
        with store.lock:
            store.refresh()
            self.time, self.mode, self.said = now(), store.mode(), store.said()
            said = self.said
            self.want, self.earlier = store.approved.wanted(), history(store)
            self.number = reached(read_lines(store.path / "messages.jsonl"))
            before = [x for x in self.earlier if set(self.parts) <= set(x["parts"])]
            self.last, given = before[-1] if before else None, {k: v for x in before for k, v in x["states"].items()}
            self.all, self.waiting, self.early, self.rows, self.states = 0, 0, 0, [], {}  # waiting: for the person. early: not judged yet
            self.judged = [c for c in store.cases.values() if c["status"] in ("done", "failed")]
            times = self.times(said)
            self.span = [datetime.datetime.fromtimestamp(f(times.values())).strftime("%Y-%m-%d") for f in (min, max)] if times else None  # the first and the last day with a decision
            for c in store.cases.values():
                id, mine = c["id"], said.get(c["id"], {})
                judged = c["status"] in ("done", "failed")
                d = store.decision(c, mine, self.mode) if judged else ("review", "", "", "", "")
                state, was = self.state(c, d), given.get(id)
                self.all += state != NONE
                self.waiting += judged and state == NONE
                self.early += not judged
                change = "" if state == was or state == NONE and was is None else "new" if was is None else "taken back" if was.startswith("accept") and not state.startswith("accept") else "changed"
                if since == "last" and not until and not change or state == NONE and (not change or self.days or since == "all") or checked and state != NONE and d[1] != "person" or id in without:
                    continue
                if self.days and not (first or 0) <= times[id] < (last or 1e12):
                    continue
                self.states[id] = state
                self.rows.append({"case": c, "said": mine, "decision": d, "change": change, "time": times.get(id) if state != NONE else None})
        self.window = "days" if self.days else "all" if since == "all" or not self.last else "last"
        self.accepted = [r["case"]["id"] for r in self.rows if r["decision"][0] == "accept"]
        self.names = {**{id: x["file"] for id, x in store.approved.have.items() if id not in self.paths}, **store.approved.names(self.want, self.paths)}

    def state(self, c, d):
        """One word for what holds now. Two exports that gave the same word gave the same mask."""
        outcome, by, _, step, _ = d
        if outcome == "accept" and c["id"] in self.want:
            w = self.want[c["id"]]
            return f"accept {by} {w['digests'][0]} {w['digests'][2]} {w['source']}"
        return f"reject {by} {step} {c.get('files')}" if outcome == "reject" else NONE

    def times(self, said):
        """When each decision that holds now was made. The tool decides when it has judged, and once more when the person chooses another mode."""
        mode = max((moment(x["time"]) for x in self.store.lines if x["kind"] == "mode" and "time" in x), default=0)
        out = {c["id"]: max(c.get("at", 0), mode if len(set(c.get("verdict", {}).values())) > 1 else 0) for c in self.judged}
        for x in self.store.lines:
            id = x.get("case")
            if x["kind"] == "decision" and x.get("outcome") and said.get(id, {}).get("outcome") and x.get("files") == self.store.cases[id].get("files") and "time" in x:
                out[id] = moment(x["time"])
        return out

    def ranked(self):
        """The images in the ranking. With the window "all" also those that wait: the order is the tool's, and needs no decision."""
        return [c for c in (self.judged if self.window == "all" and not self.checked else [r["case"] for r in self.rows]) if c.get("masks") and c.get("order") and c["status"] == "done"]

    def files(self):
        """How many files or rows each part has, and about how many bytes."""
        size = lambda f: f.stat().st_size if f and f.is_file() else 0
        here = {id: (self.paths[id]["image"], self.source(id)) for id in self.accepted if id in self.paths}
        out, drawn = {}, [r["case"] for r in self.rows if r["case"].get("masks")]
        small = {c["id"]: size(self.store.path / "cases" / f"{c['file']}.masks.gz") for c in drawn}
        maps = [c for c in drawn if not c["masks"][c["order"][0]].get("blind")]
        red = lambda c: sum(c["masks"][c["order"][0]].get("profile", ()))  # in blocks of the page's copy. The factors are from five vesicle volumes, one of placenta and the sample
        out["masks"] = len(self.accepted), sum(size(here[id][1]) if id in here else size(self.store.approved.folder / self.names.get(id, "")) for id in self.accepted)
        out["decisions"] = len(self.rows), 120 * len(self.rows)
        out["ranking"] = sum(len(c["masks"]) for c in self.ranked()), 100 * sum(len(c["masks"]) for c in self.ranked())
        out["error-maps"] = len(maps), sum(red(c) * (3.1 + 2.6 * c["step"][1] ** .5) if c["slices"] > 1 else 3 * small[c["id"]] / len(c["masks"]) for c in maps)
        out["pictures"] = len(drawn), sum(1.1 * 2 * c["size"][0] * c["size"][1] * min(3, c["slices"]) for c in drawn)  # two for each slice, three slices of a volume, and about a byte for each pixel: 0.9 for vesicles, 1 for the sample, 1.3 for placenta
        out["images"] = len(here), sum(size(a) for a, _ in here.values())
        return {k: (n, round(size)) for k, (n, size) in out.items()}

    def source(self, id):
        w = self.want[id]
        return self.store.path / w["corrected"] if w["corrected"] else dict(self.paths[id]["masks"]).get(w["source"]) if id in self.paths else None

    def count(self, what):
        return sum(r["decision"][0] == what for r in self.rows) if what in ("accept", "reject") else sum(r["change"] == what for r in self.rows)

    def open(self):
        """What has no decision, in words. "" if there is none."""
        return " ".join([*([f"{count(self.waiting, 'image')} still need{'s' if self.waiting == 1 else ''} a person."] if self.waiting else []), *([f"{count(self.early, 'image')} {'is' if self.early == 1 else 'are'} not judged yet."] if self.early else [])])

    def undecided(self):
        """How many of the images in the ranking wait for a person."""
        return sum(self.state(c, self.store.decision(c, self.said.get(c["id"], {}), self.mode)) == NONE for c in self.ranked()) if "ranking" in self.parts else 0

    def nothing(self):
        """Why there is nothing to export, or None."""
        if self.rows or self.parts == ["ranking"] and self.ranked():
            return None
        left = f" {self.open()}" if self.open() else ""
        return (f"Nothing was decided in these days.{left}" if self.days else f"Nothing is decided yet.{left}" if not self.all else f"No mask was checked by a person.{left}" if self.checked
                else f"Nothing changed since the last export, {when(self.last['time'])}.{left}")


def reached(lines):
    """The number for GET /decisions?after= of a connected lab: all before it is in this export. None without a lab. As Outbox in lab.py counts."""
    n = 0
    for x in lines:
        n = max(n, x.get("count", 0)) if x["kind"] == "from" else n + (x["kind"] == "message")
    return n or None


def show(store, what, since="last", until=None, checked=False):
    """What the page shows before anything is written."""
    cut = Cut(store, what, since, until, checked)
    new = cut if since == "last" and not until else Cut(store, what, "last", None, checked)
    n = cut.files()
    return {"images": len(cut.rows), **{k.replace(" ", "_"): cut.count(k) for k in ("accept", "reject", "changed", "taken back")}, "waiting": cut.waiting, "early": cut.early, "why": cut.nothing(), "all": cut.all, "new": len(new.rows), "newer": new.count("changed") + new.count("taken back"),
            "last": new.last and {"time": new.last["time"], "latest": new.last["id"] == cut.earlier[-1]["id"]}, "span": cut.span, "ranked": len(cut.ranked()) if "ranking" in cut.parts else 0, "undecided": cut.undecided(), "files": {k: v[0] for k, v in n.items()}, "size": sum(n[p][1] for p in cut.parts), "earlier": listed(store, cut)}


def find(store, id):
    """The folder of an earlier export. Only one of ours is ever opened or sent."""
    x = next((x for x in history(store) if x["id"] == id), None)
    if not x or not x["there"]:
        raise Problem("This export is not there any more.")
    return pathlib.Path(x["path"])


def place(store, x):
    """Where an export is now, or None if it is gone. One in results/exports moves along when the folder is renamed or copied, and then the place that was
    written down is an old one, or that of the folder it was copied from. By its id, as a later one can have the name of one that was deleted."""
    for at in (store.path / "exports" / re.split(r"[\\/]", x["path"])[-1], pathlib.Path(x["path"])):
        with contextlib.suppress(OSError, ValueError, KeyError):
            if json.loads((at / ABOUT).read_text(encoding="utf-8"))["id"] == x["id"]:
                return at
    return None


def history(store):
    """What was exported, the oldest first. One that was killed after it was put in place, and before that was written down, is written down now."""
    from .results import add_lines, read_lines
    lines, done = read_lines(store.path / LIST), set()
    for x in lines:
        if x["kind"] == "done":
            done.add(x.get("id"))
    out = []
    for x in lines:
        if x["kind"] != "export":
            continue
        at = place(store, x)
        x = {**x, "path": str(at or x["path"]), "there": bool(at)}
        if x["id"] not in done and at:
            with contextlib.suppress(OSError):
                add_lines(store.path / LIST, [{"kind": "done", "id": x["id"]}]); done.add(x["id"])
        if x["id"] in done:
            out.append(x)
    return out


def listed(store, cut):
    """The earlier exports for the page, the newest first. changed: for how many of its images something else holds now. One that the person deleted is left out."""
    now_ = {}
    with store.lock:
        for c in store.cases.values():
            now_[c["id"]] = cut.state(c, store.decision(c, cut.said.get(c["id"], {}), cut.mode)) if c["status"] in ("done", "failed") else NONE
    return [{k: x[k] for k in ("id", "time", "path", "parts", "window", "images", "since", "days")} | {"changed": sum(now_.get(id, NONE) != s for id, s in x["states"].items())}
            for x in reversed(cut.earlier) if x["there"]]


def make(store, what, since="last", until=None, checked=False, to=None):
    """Write one. Returns its line in exports.jsonl, or raises Problem, and then there is nothing new on the disk."""
    from .results import Busy, Lock, add_lines
    try:
        lock = Lock(store.path / ".exports.lock")
    except Busy:
        raise Problem("Another export of this folder is being made. Try again when it is ready.") from None
    beside = None
    try:
        without = set()
        while True:
            cut = Cut(store, what, since, until, checked, without)
            if why := cut.nothing():
                raise Problem(f"{files_changed(without)} Run the tool again, then export." if without else why)
            home = store.path / "exports"
            if not beside:
                at, beside = target(home, cut.time, to)
                home.mkdir(exist_ok=True)
                for old in [beside, *home.glob(".making*")]:  # of one that was killed
                    shutil.rmtree(old, ignore_errors=True)
                need, free = sum(cut.files()[p][1] for p in cut.parts), shutil.disk_usage(beside.parent).free
                if need > free:
                    raise Problem(f"This export needs about {size(need)}, and {beside.parent} has {size(free)} left. Nothing was exported.")
            beside.mkdir()
            moved = fill(cut, beside)
            if not moved:
                break
            without |= moved  # their files changed while this was made, so they wait to be judged again. They come with the next export
            shutil.rmtree(beside)
        line = {"time": cut.time, "kind": "export", "id": secrets.token_hex(8), "path": str(at), "parts": cut.parts, "window": cut.window, "days": cut.days, "checked": checked, "since": cut.last["time"] if cut.window == "last" else None,
                "images": len(cut.rows), "states": cut.states, "moved": sorted(without)}
        about(cut, line, beside)
        if hasattr(os, "sync"):
            os.sync()  # or a power cut could leave empty files in an export that is written down as made
        add_lines(store.path / LIST, [line])  # first what it holds, then its place, then that it is there: see history()
        if to and at.is_dir():
            at.rmdir()  # it is empty: see target()
        insist(os.rename, beside, at)
        with contextlib.suppress(OSError):  # it is there and complete. history() writes this down later
            add_lines(store.path / LIST, [{"kind": "done", "id": line["id"]}])
        return line
    except BaseException as e:
        if beside:
            shutil.rmtree(beside, ignore_errors=True)
        if isinstance(e, OSError):
            raise Problem(f"Nothing was exported. {'The disk is full' if e.errno == errno.ENOSPC else e.strerror or e}.") from e
        raise
    finally:
        lock.close()


def files_changed(ids):
    return f"The files of {count(len(ids), 'image')} changed or are gone, so {'it is' if len(ids) == 1 else 'they are'} left out: {some(sorted(ids), 3)}."


def target(home, time, to):
    """(where the export goes, where it is written until it is complete). Both on the same disk, so that the last step is a moment."""
    if to:
        at = pathlib.Path(to).expanduser().resolve()
        if at.exists() and (not at.is_dir() or any(at.iterdir())):
            raise Problem(f"{at} is there already. Choose a new folder.")
        if not at.parent.is_dir():
            raise Problem(f"There is no folder {at.parent}.")
        return at, at.parent / f".{at.name}.making"
    name = time[:16].replace("T", " ").replace(":", "")
    return next(p for n in itertools.count(1) if not os.path.lexists(p := home / (name if n == 1 else f"{name}-{n}"))), home / ".making"


def fill(cut, folder):
    """Write the parts. Returns the images whose files changed meanwhile. Then all is done again without them, so that each part is about the same images."""
    store, moved = cut.store, set()
    if "masks" in cut.parts or "images" in cut.parts:
        for id in cut.accepted:
            name, case = cut.names.get(id), cut.paths.get(id)
            if "masks" in cut.parts and not (name and mask(cut, id, sub(folder, "masks/approved") / name)) or "images" in cut.parts and not (case and image(cut, id, case["image"], sub(folder, "images"))):
                moved.add(id)
    if moved:
        if not cut.paths and "images" in cut.parts:
            raise Problem(f"The folder with the images, {store.run.get('folder')}, cannot be found, so they cannot be exported.")
        return moved
    for what in ("error-maps", "pictures"):
        if what in cut.parts and cut.files()[what][0]:
            errormaps.write(store, what=what, folder=folder / what, cases=[(r["case"], r["said"], r["decision"]) for r in cut.rows])
    if "decisions" in cut.parts:
        swap_in(folder / "decisions.csv", decisions(cut).encode())
        if (answers := store.table("answers", [r["case"] for r in cut.rows])).count("\n") > 1:
            swap_in(folder / "answers.csv", answers.encode())
    if "ranking" in cut.parts:
        ranking(cut, folder)
    with store.lock:
        same = lambda c: all(store.cases.get(c["id"], {}).get(k) == c.get(k) for k in ("files", "judge", "status"))
        return {r["case"]["id"] for r in cut.rows if not same(r["case"])} if {"error-maps", "pictures"} & set(cut.parts) else set()


def sub(folder, name):
    (folder / name).mkdir(parents=True, exist_ok=True)
    return folder / name


def mask(cut, id, to):
    """The accepted mask: from the lab's own file, or our corrected one, or else the copy in results/approved. Compared with what was accepted."""
    w, ours = cut.want[id], cut.store.approved
    if id in cut.paths and ours.copy(w, cut.paths[id], to):
        return True
    x = ours.have.get(id)
    return bool(x and ours.same(x, w)) and copied(ours.folder / x["file"], to, w["digests"][2])


def image(cut, id, file, folder):
    name = cut.names[id]  # two images that differ only in their ending have names of their own there, so the same ones here
    return copied(file, folder / (file.name if readers.stem(pathlib.PurePath(name)) == readers.stem(file) else f"{file.stem}-{readers.short(id, 8)}{file.suffix}"), cut.want[id]["digests"][0])


def copied(file, to, digest):
    try:
        shutil.copyfile(file, to)
    except FileNotFoundError:
        return False
    return readers.stamp(to) == digest


def decisions(cut):
    """As results/decisions.csv, with what is new in it, when it was decided, and the name of the mask in this export."""
    rows = [["case", "outcome", "decided_by", "mask", "next_step", "tool_said", "mode", "placeholder_scores", "source", "corrected", "change", "decided_at", "file"]]
    for r in cut.rows:
        c, d, accepted = r["case"], r["decision"], r["decision"][0] == "accept"
        rows.append([c["id"], *d, cut.mode, c.get("placeholder_scores", True), c["masks"][d[2] - 1]["source"] if d[2] and c.get("masks") else "", bool(accepted and cut.want[c["id"]]["corrected"]), r["change"],
                     datetime.datetime.fromtimestamp(r["time"]).astimezone().isoformat(timespec="seconds") if r["time"] else "", f"masks/approved/{cut.names[c['id']]}" if accepted and "masks" in cut.parts else ""])
    return cut.store.csv(rows)


def ordered(cut):
    """ranking.csv as the hackathon wants it: one column, the files of the masks, best first for each image. In the organisers' lamella set, the paths are those of its data.csv."""
    cases = cut.ranked()
    name = {(c["id"], s): f.name for c in cases for s, f in cut.paths.get(c["id"], {}).get("masks", [])}
    if len(set(name.values())) < len(name):  # each model has a mask of the same name, so the folder is needed too
        name = {(id, s): f"{s}/{n}" for (id, s), n in name.items()}
    name.update({(c["id"], s): n for c in cases for s, n in cut.paths.get(c["id"], {}).get("written", {}).items()})
    files = [[name.get((c["id"], c["masks"][j]["source"]), c["masks"][j]["source"])] for c in cases for j in c["order"]]
    return cut.store.csv([["file"], *files]).encode()


def picks(store):
    """One row for each image: which mask comes first, all of them in order, by the names of scores.csv, and in words what could not be read or judged."""
    rows = [["image", "pick", "order", "problem"]]
    for c in store.cases.values():
        names = [c["masks"][j]["source"] for j in c["order"]] if c.get("order") and c["status"] == "done" else []
        rows.append([c["id"], names[0] if names else "", " > ".join(names), trouble(c)])
    return rows


def trouble(c):
    """What was wrong with an image or one of its masks, in words. Empty if nothing was."""
    return " ".join(filter(None, [c.get("why"), c.get("error")])) if c["status"] == "failed" else c.get("problem") or ("" if c["status"] == "done" else "It was not judged.")


def ranking(cut, folder):
    swap_in(folder / "ranking.csv", ordered(cut))
    swap_in(folder / "scores.csv", cut.store.table("scores", cut.ranked()).encode())  # as in results


def size(n):
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB" if n < 9.95e6 else f"{n / 1e6:.0f} MB"


def said(cut):
    """The window in words: "37 images, new since 2026-12-16 14:02, the last export with masks and decisions"."""
    n = count(len(cut.rows), "image")
    if cut.window == "days":
        return f"{n}, decided " + " ".join(f"{k} {v}" for k, v in (("from", cut.days["from"]), ("until", cut.days["until"])) if v)
    return f"{n}, new since {when(cut.last['time'])}, the last export with {names(cut.parts)}" if cut.window == "last" else f"All images with a decision: {len(cut.rows)}"


def names(what):
    *most, last = [PARTS[p] for p in what]
    return f"{', '.join(most)} and {last}" if most else last


def about(cut, line, folder):
    """README.txt for a person and export.json for a program. Who opens this in a month has only these two."""
    s, n = cut.store, {k: cut.count(k) for k in ("accept", "reject", "new", "changed", "taken back")}
    judge, run = s.run.get("judge", {}), s.run
    waits = cut.undecided()
    flat = sum(len(c["masks"]) > 1 and len({m["rank_score"] for m in c["masks"]}) == 1 for c in cut.ranked()) if "ranking" in cut.parts else 0
    text = [f"{said(cut)}. Exported on {when(cut.time)} with {SHOWN} {version()}.",
            f"{n['accept']} accepted{' (only those that a person accepted)' if cut.checked else ''}, {n['reject']} sent back. It holds: {names(cut.parts)}.",
            *([f"{count(n['taken back'], 'image')} in decisions.csv {'is' if n['taken back'] == 1 else 'are'} marked \"taken back\": you had a mask of {'it' if n['taken back'] == 1 else 'them'} in an earlier export. Do not use it any more."] if n["taken back"] else []),
            f"What is in the images: {run.get('called') or run.get('object')}. Judge: {judge.get('name')} {judge.get('version')}, mode {cut.mode}.",
            f"Left out: {cut.open()}" if cut.open() else "Nothing waited for a decision.",
            *([files_changed(line["moved"])] if line["moved"] else []),
            *([f"The ranking holds all {len(cut.ranked())} images, also {waits} that still need{'s' if waits == 1 else ''} a person."] if waits else []),
            *([f"For {count(flat, 'image')} the tool gives no order: all masks of one image have rank 1 in scores.csv."] if flat else []),
            f"The images come from {run.get('folder')}. Nothing changes in here any more. What is always up to date: {s.approved.folder}"]
    if {"masks", "images"} <= set(cut.parts) and cut.accepted:
        kind = run.get("object", "") + (f":{run.get('called')}" if OBJECTS.get(run.get("object"), {}).get("free") else "")
        text.append(f"To open it: {NAME} {quote(line['path'])} --object {quote(kind) if ':' in kind else kind}")
    swap_in(folder / README, ("\n".join(text) + "\n").encode())
    swap_in(folder / ABOUT, json.dumps({"id": line["id"], "tool": NAME, "version": version(), "exported": cut.time, "window": {"kind": cut.window, "since": line["since"], "days": cut.days, "checked_only": cut.checked}, "holds": cut.parts,
                                        "images": len(cut.rows), "accepted": n["accept"], "sent_back": n["reject"], "new": n["new"], "changed": n["changed"], "taken_back": n["taken back"], "left_out": {"need_a_person": cut.waiting, "not_judged": cut.early, "files_changed": line["moved"]},
                                        "object": run.get("object"), "called": run.get("called"), "numbers": run.get("numbers"), "classes": run.get("classes"), "judge": judge, "mode": cut.mode, "placeholder_scores": run.get("placeholder_scores", True),
                                        "folder": run.get("folder"), "decisions_after": cut.number}, indent=2, ensure_ascii=False).encode())


def pack(folder, out):
    """The same as one zip file, written to something that can only be written to."""
    folder = pathlib.Path(folder)
    with zipfile.ZipFile(out, "w") as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                z.write(f, f"{folder.name}/{f.relative_to(folder)}", zipfile.ZIP_DEFLATED if f.suffix == ".csv" else None)
