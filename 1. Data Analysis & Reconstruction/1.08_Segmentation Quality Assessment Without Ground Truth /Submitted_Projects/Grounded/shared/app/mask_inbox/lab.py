"""The two ends that a lab's own software holds: cases come in by web call (Door), decisions go out to the lab's address (Outbox).

    FOLDER/.incoming/   uploads that are not complete yet
    FOLDER/replaced/    files that a newer upload took the place of. Nothing a lab sent is ever deleted
    results/messages.jsonl   every message made, and every one delivered. Lines are only ever added
    ~/.config/grounded/     the lab's address, if it was set on the page, the secret that signs messages,
                             and the key for other computers as a hash. Only this user can read it. last.json: which
                             lab was connected last, so that the first page can offer to go on. No secrets in it
"""
import base64, collections, contextlib, email, email.utils, hashlib, hmac, http.client, io, json, math, os, pathlib, random, re, secrets, shutil, socket, ssl, sys, tempfile, threading, time, unicodedata, urllib.parse
import numpy as np
import tifffile
from . import HERE, NAME, PASSWORD, SECRET, Problem, home, readers
from .judging import insist
from .results import Lock, add_lines, now, read_lines

LIMIT = 1_000_000_000  # bytes in one upload. Bigger volumes go through the folder
MOST = 100             # files in one upload


def ready(folder):
    """The folder to watch, with images and masks in it. Made if it is not there yet."""
    folder = pathlib.Path(folder).expanduser().resolve()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        inside = {f.name for f in folder.iterdir() if not f.name.startswith(".")}
        if not {"images", "masks"} <= inside and inside - {"images", "masks", "results", "replaced"}:
            # Not only to be tidy: with an images folder in it, one of the hackathon's sets would no longer open as what it is
            raise Problem(f"{folder} has other things in it. Choose an empty folder, or one that holds the folders images and masks.")
        for name in ("images", "masks", ".incoming"):
            (folder / name).mkdir(exist_ok=True)
        if len({(folder / name).stat().st_dev for name in ("images", "masks", ".incoming")}) > 1:
            raise Problem("The folders images and masks must be on the same disk as the folder they are in.")  # or a file could not be moved there in one step
    except OSError as e:
        raise Problem(f"{folder} cannot be used: {e.strerror or e}.")
    return folder


def plain_name(name, what):
    """A name from outside that becomes a file name here. Refused, not repaired: two names must never turn into one."""
    name = unicodedata.normalize("NFC", name)
    if not name:
        raise Problem(f"{what} is empty.")
    if len(name) > 100 or len(name.encode("utf-8", "replace")) > 200:
        raise Problem(f"{what} is too long. Use at most 100 characters.")
    if any(unicodedata.category(c)[0] == "C" or c in '/\\:*?"<>|' for c in name) or name[0] in ". " or name[-1] in ". " or re.fullmatch(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", name, re.I):
        raise Problem(f"{what} cannot be used as a file name. Use letters, numbers, - and _.")
    if name.lower().endswith(readers.TYPES):
        raise Problem(f"{what} ends in {name[name.rindex('.'):]}. Leave that out.")
    return name


def head(f):
    with open(f, "rb") as h:
        return h.read(256)


def alike(a, b):
    """On a Mac or Windows these two are the same file."""
    return unicodedata.normalize("NFC", a).casefold() == unicodedata.normalize("NFC", b).casefold()


class Body:
    """A multipart/form-data upload, read piece by piece, so its size does not matter. Python has no reader for this that does not
    load all of it into memory."""
    def __init__(self, f, size, boundary):
        self.f, self.left, self.mark, self.buffer = f, size, b"\r\n--" + boundary.encode("latin-1", "replace"), b"\r\n"  # the first mark has no line before it

    def more(self):
        got = self.f.read1(min(self.left, 1 << 16)) if self.left else b""
        if not got:
            raise Problem("The upload stopped before its end.")
        self.left -= len(got)
        self.buffer += got

    def until(self, mark):
        """What comes before the mark, in pieces. Afterwards the buffer starts behind it."""
        while (at := self.buffer.find(mark)) < 0:
            safe = len(self.buffer) - len(mark) + 1  # the mark may be half here
            if safe > 0:
                yield self.buffer[:safe]
                self.buffer = self.buffer[safe:]
            self.more()
        yield self.buffer[:at]
        self.buffer = self.buffer[at + len(mark):]

    def little(self, mark, most):
        out = b""
        for piece in self.until(mark):
            out += piece
            if len(out) > most:
                raise Problem("The upload has a field that is too long.")
        try:
            return out.decode()
        except UnicodeDecodeError:
            raise Problem("The upload has a name in it that is not UTF-8 text.")

    def fields(self):
        """(name, file name or None) for each field. Its content must be read before the next one."""
        for _ in self.until(self.mark):
            pass
        while True:
            while len(self.buffer) < 2:
                self.more()
            if self.buffer[:2] == b"--":
                break
            about = email.message_from_string(self.little(b"\r\n\r\n", 8000).strip())
            name, file = about.get_param("name", header="content-disposition"), about.get_filename()
            yield email.utils.collapse_rfc2231_value(name or ""), file
        while self.left:  # or it would be taken for the start of the next request
            self.more()
            self.buffer = b""


def tag(files):
    """The short form of a case's fingerprint that the lab sees: in the answer to an upload, and in each message about it."""
    return readers.short(files, 12)


class Door:
    """POST /cases. An upload is saved beside the folder's images, and moved in among them only when it is complete. From there on it
    is a case like any other: the run finds it in the folder. The run looks only while it holds the lock, so it never sees half a case."""
    def __init__(self, folder):
        self.folder, self.lock, self.posted = folder, threading.Lock(), set()  # posted: complete as they are, no need to wait for late masks
        self.run = None  # told at once when a case has new files
        self.incoming = folder / ".incoming"
        self.ours = set()  # names of samples that the page sends itself
        self.missed = {}  # {case: whose}: an upload that nobody could write down yet, as moving it in failed. The run does it
        self.held = Lock(folder / ".incoming.lock")
        for half in self.incoming.glob("*.part"):  # the tool was killed during the upload. The lab got no answer, so it sends it again
            shutil.rmtree(half, ignore_errors=True)

    def take(self, f, size, boundary):
        """Save one upload. Returns {"case": its name, "files": which files it has now}, once they are on disk and in the folder."""
        part = self.incoming / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}-{secrets.token_hex(3)}.part"
        part.mkdir()
        try:
            case, sources = self.unpack(Body(f, size, boundary), part)
            with self.lock:
                self.finish()  # should an earlier one have failed half-way
                case = self.known(case, sources)
                for k, source in enumerate(sources):
                    to = part / ("images" if source is None else f"masks/{source}") / f"{case}{readers.type_of(head(part / str(k)))}"
                    to.parent.mkdir(parents=True)
                    insist(os.rename, part / str(k), to)
                insist(os.rename, part, part.with_suffix(""))  # from here on it counts, also if the tool is killed
                self.posted.add(case)
                was = self.run and self.run.store.cases.get(case, {}).get("files")
                try:
                    self.finish()
                    files = self.run and self.run.came(case)
                    self.missed.pop(case, None)
                except (OSError, Problem):  # it is safe on disk, so the answer is yes. The run moves it in later
                    files, self.missed[case] = None, "here" if case in self.ours else True
                    if self.run:
                        self.run.unsure(case)
            return {"case": case, "files": files and tag(files), "unchanged": bool(files) and files == was}
        finally:
            shutil.rmtree(part, ignore_errors=True)

    def unpack(self, body, part):
        """The files of an upload, saved as 0, 1, 2. Returns the case's name and the source of each file, None for the image."""
        case, named, sources = None, "", []
        for name, file in body.fields():
            if file is None:
                if name != "case":
                    raise Problem(f"The field {name[:100]} holds text and not a file. With curl, put an @ in front of the file's name.")
                if case is not None:
                    raise Problem("The upload has two names for the case.")
                case = plain_name(body.little(body.mark, 2000), "The name of the case")
                continue
            if name == "case":
                raise Problem("The field case is for the name of the case, not for a file.")
            source = None if name == "image" else plain_name(name, f"The mask name {name[:100]!r}")
            if any(source is s or source and s and alike(source, s) for s in sources):
                raise Problem(f"The upload has two files for {name}.")
            if len(sources) == MOST:
                raise Problem(f"The upload has more than {MOST} files.")
            if source is None:
                named = file
            with open(part / str(len(sources)), "wb+") as out:
                for piece in body.until(body.mark):
                    out.write(piece)
                out.seek(0)
                if not readers.type_of(out.read(256)):
                    raise Problem(f"The file for {name} is not a TIFF, MRC or PNG file.")
                out.flush()
                os.fsync(out.fileno())
            sources.append(source)
        if not any(sources):
            raise Problem("There is no mask. Send each mask in a field with the name of its model, for example model_1.")
        if case is None:
            if None not in sources:
                raise Problem("There is no image. To add masks to a case you sent before, put its name in the field case.")
            if not (named or "").lower().endswith(readers.TYPES):  # many programs call every upload "image" or "blob", and then each would take the place of the last
                raise Problem("The case has no name. Put one in the field case.")
            case = plain_name(readers.stem(pathlib.PurePath(named)), "The image's file name")
        return case, sources

    def known(self, case, sources):
        """The case's name as the folder has it. Refuses a name that would land on the files of another case."""
        there = self.like(self.folder / "images", case)
        if len(there) > 1 or there and unicodedata.normalize("NFC", readers.stem(there[0])) != case:
            raise Problem(f"The name {case} is too close to {' and '.join(sorted(f.name for f in there))[:300]}, which is already here. Use another name.")
        if not there and None not in sources:
            raise Problem(f"There is no case called {case}, so send its image too, in the field image.")
        for d in (self.folder / "masks").iterdir():
            if not d.is_dir() and any(s and alike(d.name, s) for s in sources):
                raise Problem(f"There is a file called {d.name} in the folder masks, so no model can have that name.")
        for d in self.models():
            for s in sources:
                if s and alike(d.name, s) and unicodedata.normalize("NFC", d.name) != s:
                    raise Problem(f"The mask name {s} is too close to {d.name}, which is already here. Use one of the two.")
        return readers.stem(there[0]) if there else case

    def models(self):
        return [d for d in (self.folder / "masks").iterdir() if d.is_dir() and not d.name.startswith(".")]

    @staticmethod
    def like(place, case):
        return [f for f in place.iterdir() if not f.name.startswith(".") and f.suffix.lower() in readers.TYPES and alike(readers.stem(f), case)] if place.is_dir() else []

    def finish(self):
        """Move complete uploads into the folder. Also the one that was on its way when the tool was killed: everything old goes before
        the new image comes, and the image comes before the masks, so it can be done again from any point."""
        for new in sorted(d for d in self.incoming.glob("*") if d.is_dir() and d.suffix != ".part"):
            for f in [f for f in (*new.glob("images/*"), *new.glob("masks/*/*")) if not f.name.startswith("._")]:  # a Mac leaves those beside files on some disks
                to = self.folder / f.relative_to(new)
                places = [to.parent, *self.models()] if to.parent.name == "images" and to.parent.parent == self.folder else [to.parent]
                for old in [old for p in places for old in self.like(p, readers.stem(f))]:
                    keep = self.folder / "replaced" / new.name / old.relative_to(self.folder)
                    keep.parent.mkdir(parents=True, exist_ok=True)
                    insist(os.rename, old, keep)
                to.parent.mkdir(exist_ok=True)
                insist(os.rename, f, to)
            shutil.rmtree(new)


HELD = {"answers": "A person accepted a corrected mask and changed the answers after that.", "changed": "A person decided about this image before, and the files have changed since.", "kind": "A person decided about this image before, as another object or with other numbers.", "sent back": "A person sent this same image back before.",
        "turned down": "The best mask is one that a person turned down before.", "mistake": "A person found a mistake in the mask the tool ranks first.",
        "old masks": "The image changed after its masks came, so they may not belong to it."}


def message(store, c, said, mode):
    """What the lab is told about a case. "files" says which files it is about: the same word as in the answer to the upload."""
    outcome, by, mask, step, tool = store.decision(c, said, mode)
    if by == "person":
        why = ("A person corrected it and accepted it." if said.get("corrected") else "A person accepted it.") if outcome == "accept" else f"A person asked for {'a new image' if step == 'image again' else 'new masks'}."
    elif outcome == "review" and said.get("held") in HELD and (tool == "accept" or said["held"] in ("changed", "kind", "answers")):
        why = HELD[said["held"]]
    else:
        why = c["why"] if outcome != "accept" else "The best mask scores above the limit of this mode."  # the judge's sentence can be a question
    return {"event": "needs_person" if outcome == "review" else "decided", "case": c["id"], "version": None, "files": tag(c["files"]), "outcome": outcome, "mask": c["masks"][mask - 1]["source"] if mask else None,
            "decided_by": by or None, "next_step": step or None,
            "corrected": {k: said["corrected"][k] for k in ("places", "pixels")} if outcome == "accept" and said.get("corrected") else None, "mode": mode, "why": why, "placeholder_scores": c["placeholder_scores"]}


def corrected(store, name):
    """The corrected mask that holds now, as a TIFF file, or None."""
    with store.lock:
        store.listen()
        name = next((id for id in store.cases if unicodedata.normalize("NFC", id) == name), name)
        said = store.said(name).get(name, {}) if name in store.cases else {}
        file = store.path / said["corrected"]["file"] if said.get("outcome") == "accept" and said.get("corrected") else None
        return file.read_bytes() if file and file.is_file() else None


def ask(store, outbox, name):
    """What holds now for one case, for GET /cases/<name>. The same as the newest message, or that it has not been judged yet."""
    if outbox:
        outbox.make()
    with store.lock:
        store.listen()
        name = next((id for id in store.cases if unicodedata.normalize("NFC", id) == name), name)
        c = store.cases.get(name)
        if not c:
            raise Problem(f"There is no case called {name[:100]}.")
        if c["status"] not in ("done", "failed"):
            return {"event": "waiting", "case": name, "files": tag(c["files"]) if c["status"] != "moving" else None}
        told = outbox and outbox.last.get(name)
        return told["message"] if told and told["message"]["files"] == tag(c["files"]) else message(store, c, store.said(name).get(name, {}), store.mode())


def where(address):
    """The lab's address, taken apart, and the start of it. The start is all that is ever shown: the rest may hold a secret."""
    try:
        assert address.isascii() and address.isprintable() and " " not in address and len(address) <= 2000
        url = urllib.parse.urlsplit(address)
        assert url.scheme in ("http", "https") and url.hostname
        return url, f"{url.scheme}://{url.hostname}{f':{url.port}' if url.port else ''}"
    except (AssertionError, ValueError):
        raise Problem("The lab's address cannot be used. It must look like https://lab.example/decisions.") from None  # or the address would be in the error


def keeps(results):
    """The file with the lab's address for one results folder. Not in that folder, as people share it. One file for each, so two windows
    never write the same one."""
    try:
        own = home()
    except RuntimeError:
        raise Problem("This account has no home folder, so the lab's address cannot be kept. Give it with --notify.")
    return own / f"lab-{hashlib.sha256(str(results).encode()).hexdigest()[:16]}.json"


def kept(results):
    """What was saved for this results folder: the address that was set on the page, or None, and a signing secret for each address there was."""
    f = keeps(results)
    try:
        all_ = json.loads(f.read_text(encoding="utf-8"))
        if all_["address"]:
            where(all_["address"])
        for x in all_["secrets"].values():
            key(x["secret"])
        if all_.setdefault("open", None):
            assert all_["open"]["where"] in ("network", "else") and len(all_["open"]["hash"]) == 64 and 0 < all_["open"]["port"] < 65536
        return all_
    except FileNotFoundError:
        return {"results": str(results), "address": None, "secrets": {}, "open": None}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, AssertionError, Problem):  # not taken for "no address": then nobody would notice that the lab hears nothing
        raise Problem(f"The connection to your lab was saved in {f}, and cannot be read from there. Delete that file, and set it up again.") from None


def keep(results, all_):
    f, new = keeps(results), None
    try:
        f.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd, new = tempfile.mkstemp(dir=f.parent)  # made so that only this user can read it
        with open(fd, "w", encoding="utf-8") as out:
            json.dump(all_, out)
            out.flush()
            os.fsync(out.fileno())
        insist(os.replace, new, f)
    except OSError as e:
        if new:
            pathlib.Path(new).unlink(missing_ok=True)
        raise Problem(f"The connection to your lab could not be saved in {f.parent}: {e.strerror or e}. Make that folder one you may write in, or give all of it when you start the tool: --notify with {SECRET}, and --listen with {PASSWORD}.")


def last():
    """The lab that was connected last on this page: {"folder", "object", "numbers", "called", "results", "since", "contact", "told"}. None if there is none."""
    try:
        x = json.loads((keeps("").parent / "last.json").read_text(encoding="utf-8"))
        assert all(isinstance(x[k], str) for k in ("folder", "object", "called", "results", "since")) and isinstance(x["numbers"], dict) and {"contact", "told"} <= x.keys()
        return x
    except (OSError, ValueError, KeyError, TypeError, AttributeError, AssertionError, Problem):
        return None


def note(x):
    """Write that down, or forget it with None. Only a help for the next start, so nothing fails if it cannot be written."""
    with contextlib.suppress(OSError, Problem):
        f = keeps("").parent / "last.json"
        if x is None:
            return f.unlink(missing_ok=True)
        f.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        new = f.with_name(f"last.{secrets.token_hex(4)}.tmp")
        new.write_text(json.dumps(x), encoding="utf-8")
        insist(os.replace, new, f)


def prompt(base, folder, run, start=None):
    """What to paste into a coding agent: the general text of the docs (coding-agent.md), and what is true of the tool that runs here. start:
    how the key for other computers begins, or "" if it is the password that came with the command. The key itself is never in it: the person puts it into the environment."""
    text = (HERE / "docs/coding-agent.md").read_text(encoding="utf-8").split("## Wire it into my pipeline")[1].split("```prompt\n")[1].split("\n```")[0]
    first, rest = text.split("\n\n", 1)
    numbers = ", ".join(f"{n} is {c}" for n, c in run["numbers"].items()) if run.get("numbers") else "the tool's own for this object"
    return f"""{first}

THE TOOL RUNS ALREADY, and I have its page open. Connect my code to this one:
- Address: {base}   (images to /cases, decisions from /decisions{", its docs at /docs/" if start is None else ""})
- It keeps the images in {folder}
- In the images: {run["called"]}. The numbers in the masks: {numbers}. If my masks say something else, stop and tell me: I change it on the page.
{f"- {f'The key begins with {start}.' if start else 'The key is the password I gave the tool.'} I put it into the environment variable {NAME.upper()}_KEY where my code runs. If it is not there, ask me to do that. Do not ask for the key itself." if start is not None else "- It needs no key, as my code runs on the same computer."}
Never start, stop or change this one, and write nothing into its folder by hand. For the tests with sample images start a copy of your own, on another new folder and with --port 0, which takes any free port. When you start it again for test 5, give it the port it had. Stop only that copy. The last step, with one of my own images, goes to the one that runs: send it there and fetch its decision from there. Its page then shows both, so I see that it works. If my code has a receiver instead, tell me its address. I save it on the page.

{rest}"""


def key(secret):
    """The bytes of a signing secret, in the form that Standard Webhooks gives it."""
    try:
        assert secret.startswith("whsec_")
        out = base64.b64decode(secret[6:], validate=True)
        assert 24 <= len(out) <= 64
        return out
    except (AssertionError, ValueError):
        raise Problem(f"The signing secret cannot be used. It must be whsec_ and then 24 to 64 random bytes in base64. Is {SECRET} right?") from None


def signing(results, address, new=False, use=False):
    """The secret for this address, made the first time. With new it gets another one, and for a day both sign, so the lab can change over
    without missing a message. use: this is the address of the page from now on."""
    all_ = kept(results)
    at = hashlib.sha256(address.encode()).hexdigest()[:16]  # not the address: one that was taken away should be gone
    was = all_["secrets"].get(at)
    if new or not was:
        old = [x for x in was["old"] if x["until"] > time.time()] + [{"secret": was["secret"], "until": time.time() + 86400}] if was else []
        all_["secrets"][at] = {"secret": f"whsec_{base64.b64encode(secrets.token_bytes(32)).decode()}", "shown": False, "old": old}
    if use:
        all_["address"] = address
    if new or not was or use:
        keep(results, all_)
    return all_["secrets"][at]


def forget(results):
    """The address is taken away. Its secret stays, so it still fits if the same address comes back."""
    keep(results, {**kept(results), "address": None})


def show(results, address):
    """The secret, for the person to put in their software. Only once: after that they can only make a new one."""
    if signing(results, address)["shown"]:
        raise Problem("This signing secret was shown before. Make a new one.")
    all_ = kept(results)
    x = all_["secrets"][hashlib.sha256(address.encode()).hexdigest()[:16]]
    x["shown"] = True
    keep(results, all_)
    return x["secret"]


# A message that tries the connection. Every field of a real one is there, but with no case and no outcome, so nobody can act on it.
# Version 0 is older than any real message
TEST = {"event": "test", "case": None, "version": 0, "files": None, "outcome": None, "mask": None, "decided_by": None, "next_step": None, "corrected": None, "mode": None,
        "why": "A test of the connection. This is not a decision.", "placeholder_scores": True}
WAIT = 20  # seconds for an answer. Standard Webhooks says 15 to 30
BUSY = (429, 502, 503, 504)  # it has too much to do, so no message is sent for a while. Any other error is about one message
WRONG = ((socket.gaierror, "has a name that this computer cannot find"), (ConnectionRefusedError, "does not answer, as no program is listening there"), (TimeoutError, "does not answer within 20 seconds"),
         (ssl.SSLCertVerificationError, "has a certificate that this computer does not trust"), (ssl.SSLError, "does not speak HTTPS"), ((ConnectionError, http.client.HTTPException), "ends the call without an answer"))
NOBODY = tuple(WRONG[i][1] for i in (0, 1, 3, 4))  # nobody read the message, so it is not the message's fault


def mine():
    """This computer's number in its network, or None, and its name. Nothing is sent to find out."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # an address that belongs to nobody
            number = s.getsockname()[0]
    except OSError:
        number = None
    return number if number and not number.startswith(("127.", "0.")) else None, socket.gethostname()


def examples(base, key=False):
    """What to copy for this address, in a terminal and in Python: to try it, to send a case, and to ask for the decisions. With key, YOUR-KEY
    stands where the key goes."""
    curl, line = "curl.exe" if os.name == "nt" else "curl", " " if os.name == "nt" else " \\\n  "
    head = ['-H "Authorization: Bearer YOUR-KEY"'] if key else []
    first = f'''import json, pathlib, time, urllib.error, urllib.request

TOOL = "{base}"
KEY = "{"YOUR-KEY" if key else ""}"{"" if key else "  # not needed on the same computer"}

def call(path, body=None, kind="text/plain"):
    headers = {{"Authorization": "Bearer " + KEY, "Content-Type": kind}}
    while True:
        try:
            with urllib.request.urlopen(urllib.request.Request(TOOL + path, body, headers), timeout=120) as answer:
                return json.load(answer)
        except urllib.error.HTTPError as e:
            if e.code < 429:
                raise SystemExit(e.read().decode())  # it says what is wrong
        except OSError:
            pass  # no answer, for example as the tool is being started again
        print("The tool does not answer now. Trying again.", flush=True)
        time.sleep(5)

def send(case, files):
    body = f'--edge-of-file\\r\\nContent-Disposition: form-data; name="case"\\r\\n\\r\\n{{case}}\\r\\n'.encode()
    for name, path in files.items():
        body += f'--edge-of-file\\r\\nContent-Disposition: form-data; name="{{name}}"; filename="file.tif"\\r\\n\\r\\n'.encode()
        body += pathlib.Path(path).read_bytes() + b"\\r\\n"
    return call("/cases", body + b"--edge-of-file--\\r\\n", "multipart/form-data; boundary=edge-of-file")

'''
    every = f'{curl} "{base}/decisions?after=0"'
    return {"try": " ".join([curl, f"{base}/cases", *head]),
            "send": {"curl": line.join([f"{curl} {base}/cases", *head, "-F case=my-image", "-F image=@image.tif", "-F model_1=@mask.tif"]),
                     "python": first + 'print(send("my-image", {"image": "image.tif", "model_1": "mask.tif"}))'},
            "ask": {"curl": f"# One image\n{line.join([f'{curl} {base}/cases/my-image', *head])}\n\n# All decisions. Next time, put the answer's \"next\" in place of 0\n{line.join([every, *head])}",
                    "python": first + '''# Send all images, and remember which files each decision must be about
waiting = {}
for case in ["my-image"]:
    waiting[case] = send(case, {"image": "image.tif", "model_1": "mask.tif"})["files"]

# Ask until each one is decided. A person may have to look first
after = "0"
while waiting:
    news = call("/decisions?after=" + after)
    for d in news["decisions"]:
        if waiting.get(d["case"]) != d["files"]:
            continue  # about other files than yours
        if d["event"] == "needs_person":
            print(d["case"], "waits for a person", flush=True)
        else:
            print(d["case"], d["outcome"], d["mask"] or d["next_step"] or "", flush=True)  # your next step goes here
            del waiting[d["case"]]
    after = news["next"]
    if waiting and not news["more"]:
        time.sleep(5)'''}}


def sample(n, run, deep):
    """The files of a sample image, for "Send a sample image for me". For lamellae three real ones in turn: accepted, for a person, sent back.
    For anything else a made-up grey ball, flat or deep as the other images are."""
    if run["object"] == "lamella" and not run.get("numbers"):
        id = ("img_0004", "img_0022", "img_0034")[(n - 1) % 3]
        return {"image": (HERE / f"sample/images/{id}.tif").read_bytes(), **{f"model_{k}": (HERE / f"sample/masks/model_{k}/{id}.tif").read_bytes() for k in (1, 2, 3)}}
    shape = (24, 96, 96) if deep else (192, 192)
    far = np.sqrt(sum(np.square((a - s / 2) * 96 / shape[-1] * (2 if deep and i == 0 else 1)) for i, (a, s) in enumerate(zip(np.ogrid[tuple(map(slice, shape))], shape))))
    number = next((int(k) for k, c in (run.get("numbers") or {}).items() if c != "Background"), 1)
    image = (np.random.default_rng(n).normal(90, 10, shape) + 60 * (far < 20)).clip(0, 255).astype(np.uint8)

    def tiff(a):
        out = io.BytesIO()
        tifffile.imwrite(out, a, compression="zlib")
        return out.getvalue()
    return {"image": tiff(image), **{f"model_{k}": tiff((far < 18 + k).astype(np.uint8 if number < 256 else np.uint16) * number) for k in (1, 2, 3)}}


def post(port, case, files):
    """The same web call as the lab's software makes, to our own address."""
    mark, body = secrets.token_hex(16), io.BytesIO()
    body.write(f'--{mark}\r\nContent-Disposition: form-data; name="case"\r\n\r\n{case}\r\n'.encode())
    for name, data in files.items():
        body.write(f'--{mark}\r\nContent-Disposition: form-data; name="{name}"; filename="file.tif"\r\n\r\n'.encode() + data + b"\r\n")
    body.write(f"--{mark}--\r\n".encode())
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        c.request("POST", "/cases", body.getvalue(), {"Content-Type": f"multipart/form-data; boundary={mark}"})
        answer = c.getresponse()
        said = json.loads(answer.read())
    finally:
        c.close()
    if answer.status != 202:
        raise Problem(said["error"])
    return said


def asked(rest):
    """Retry-After in seconds: a number, or a date. At most a day, so a mistake there does not silence us."""
    try:
        rest = int(rest) if rest.strip().isdecimal() else email.utils.parsedate_to_datetime(rest).timestamp() - time.time()
    except (ValueError, TypeError, OverflowError):
        return 0
    return min(max(rest, 0), 86400)


class Outbox:
    """Tells the lab what was decided. What to tell is worked out from the results, by comparing each case with the last message about
    it. So it does not matter who decided, in which window, or whether this was running at the time. Without an address the messages are
    made all the same, and wait for one."""
    SAME = ("outcome", "mask", "decided_by", "next_step", "corrected", "placeholder_scores")

    def __init__(self, store, address=None, signs=None, after=None):
        self.point(address, signs)
        self.store, self.file, self.held = store, store.path / "messages.jsonl", Lock(store.path / ".notify.lock")
        self.last, self.waiting, self.looked, self.making, self.stopping = {}, {}, None, threading.Lock(), threading.Event()  # waiting: the newest message about a case, if it has not arrived
        self.sent, made = collections.deque(maxlen=20), {}  # sent: the last ones that arrived, for the page
        self.base = 0  # no version is lower than this: see upto()
        self.behind = 0  # how many of those that wait are passed over, as the address failed at them
        self.count, self.at = 0, {}  # how many messages were ever made, and which of them is the newest about each case: for software that asks
        for line in read_lines(self.file):
            try:
                if line["kind"] == "from":
                    self.base, self.count = max(self.base, line["version"]), max(self.count, line["count"])
                    continue
                if line["kind"] == "message":
                    self.last[line["message"]["case"]] = self.waiting[line["message"]["case"]] = made[line["message"]["case"], line["message"]["version"]] = line
                    self.number(line["message"]["case"])
                    continue
                if line["case"] in self.waiting and self.waiting[line["case"]]["message"]["version"] == line["version"]:
                    del self.waiting[line["case"]]
                self.sent.append(self.brief(line["time"], made[line["case"], line["version"]]["message"]))
            except (KeyError, TypeError):
                pass
        if after and (after["version"] > self.base or after["count"] > self.count):
            add_lines(self.file, [{"time": now(), "kind": "from", **after}])
            self.base, self.count = max(self.base, after["version"]), max(self.count, after["count"])
        self.thread = threading.Thread(target=self.go, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def upto(self):
        """How far the numbers went. If the connection moves to another folder, they go on from here. Starting at 1 again, the lab's software
        would take new decisions for old ones."""
        return {"version": max([self.base, *(x["message"]["version"] for x in self.last.values())]), "count": self.count}

    def point(self, address, signs=None):
        """Where messages go from now on, and the secret they are signed with. What still waits goes there too, and what another address has
        confirmed does not. With None, all of it waits."""
        self.signs = signs
        self.url, self.to = where(address) if address else (None, None)
        self.failing = False  # what the terminal was told about this address
        self.down, self.later = (0, 1, None), {}  # (not before, then wait this long, what is wrong): for the whole address, and for a case it refuses

    @property
    def stopped(self):
        """It said 410 Gone: it wants no more messages. They wait until a person tries it again."""
        return self.down[0] == math.inf

    @staticmethod
    def brief(time, message):
        return {"time": time, "case": message["case"], "outcome": message["outcome"]}

    def test(self):
        """Send TEST, and say what came back."""
        url, to = self.url, self.to
        if not url:
            raise Problem("Save an address first.")
        began = time.monotonic()
        trouble, code, _ = self.send(TEST, url, f"msg_{secrets.token_hex(16)}")
        if not trouble and url is self.url:  # it is back, so what waits need not wait longer
            self.down, self.later = (0, 1, None), {}
            self.report(arrived=True)
        return {"to": to, "trouble": trouble, "status": code, "seconds": round(time.monotonic() - began, 1)}

    def report(self, arrived=False):
        """One line in the terminal when the address starts to fail, and one when it works again, as nobody may look at the page of a server."""
        wrong = self.trouble
        if wrong and not self.failing:
            print(f"Decisions do not reach {self.to}: it {wrong}. They wait here. {'The tool has stopped sending, see the page Connect your lab' if self.stopped else 'The tool keeps trying'}.", file=sys.stderr, flush=True)
        elif self.failing and arrived and not wrong:
            print(f"{self.to} takes decisions again.", file=sys.stderr, flush=True)
        self.failing = bool(wrong) or self.failing and not arrived

    def go(self):
        """Send each case's newest message. If nobody answers, all wait. If the lab's software refuses one, only that case waits."""
        while not self.stopping.wait(.3):
            try:
                self.make()
                waits, self.behind = sorted(self.waiting, key=lambda id: self.at.get(id, 0)), self.behind % max(1, len(self.waiting))  # in the order they were decided
                for case in waits[self.behind:] + waits[:self.behind]:
                    url = self.url
                    if not url or self.stopping.is_set() or time.monotonic() < self.down[0]:
                        break
                    due, pause, _ = self.later.get(case, (0, 1, None))
                    if time.monotonic() < due:
                        continue
                    self.make()  # a person may have decided a moment ago. Never send what is already out of date
                    line, c = self.waiting.get(case), self.store.cases.get(case)
                    if not c or c["status"] not in ("done", "failed") or tag(c["files"]) != line["message"]["files"]:
                        continue  # the case has new files, is judged again, or its image is gone. What we know about it is out of date
                    trouble, code, rest = self.send(line["message"], url)
                    if trouble and url is not self.url:
                        continue  # the address was changed meanwhile, and this says nothing about the new one. The message still waits
                    if not trouble:
                        if self.waiting.get(case) is line:
                            del self.waiting[case]  # before it is written down: if that fails, better twice after a restart than again and again now
                        self.later.pop(case, None)
                        back, self.down = bool(self.down[2]), (0, 1, None)
                        self.sent.append(self.brief(now(), line["message"]))
                        add_lines(self.file, [{"time": now(), "kind": "delivered", "case": case, "version": line["message"]["version"]}])
                        again, self.behind = back and self.behind, 0
                    elif code == 410:
                        self.down = math.inf, 1, "answers that it wants no more messages (410 Gone)"
                    elif code and code not in BUSY:
                        self.later[case], self.down = (time.monotonic() + self.pause(pause, rest), min(2 * pause, 60), trouble), (0, 1, None)
                    else:
                        self.down = time.monotonic() + self.pause(self.down[1], rest), min(2 * self.down[1], 60), trouble
                        self.behind += trouble not in NOBODY  # another one is tried next, in case it is only this one
                    self.report(arrived=not trouble)
                    if not trouble and again:  # it works again: from the oldest
                        break
            except OSError:
                pass  # the disk is full or gone, which the run reports. Nothing is lost, as it is all worked out again

    @property
    def trouble(self):
        """What the page says is wrong, or None."""
        stuck = dict(self.later)
        if self.down[2] or not stuck:
            return self.down[2]
        case, (*_, wrong) = next(iter(stuck.items()))
        return f"{wrong} to the message about {case}" if len(stuck) == 1 else f"{wrong} to the messages about {len(stuck)} images"

    def number(self, case):
        self.count += 1
        self.at[case] = self.count

    def since(self, after, most=1000):
        """For software that asks: the newest message about each case, of those made after this number, and the number for the next time.
        One that is out of date, as the case has new files, is left out as in go(). The number then stays before it, so nothing is ever
        missed. The others can come twice."""
        self.make()
        with self.making:
            out, reached, hold, more = [], self.count, None, False
            for case, at in sorted(self.at.items(), key=lambda x: x[1]):
                c, m = self.store.cases.get(case), self.last[case]["message"]
                if at <= (after if after <= self.count else 0) or not c:  # larger than any: messages.jsonl was deleted, so all from the start
                    continue
                if c["status"] not in ("done", "failed") or tag(c["files"]) != m["files"]:
                    hold = at - 1 if hold is None else hold
                elif len(out) == most:
                    more = True
                    break
                else:
                    out.append(m)
                    last = at
            if more:
                reached = last
        return {"decisions": out, "next": str(reached if hold is None else hold), "more": more and hold is None}

    def make(self):
        """A message for each case whose outcome is not the one the lab was last told, or that was judged again on new files."""
        s, new = self.store, []
        with self.making:
            with s.lock:
                s.listen()  # the person may be deciding in another process
                state = s.rev, s.heard
                if state == self.looked:
                    return
                said, mode = s.said(), s.mode()
                for c in s.judged():
                    m, old = message(s, c, said.get(c["id"], {}), mode), self.last.get(c["id"])
                    if not old or old["message"].get("files") != m["files"] or any(old["message"].get(k) != m[k] for k in self.SAME):
                        m["version"] = max(self.base, old["message"]["version"] if old else 0) + 1
                        new.append({"time": now(), "kind": "message", "message": m})
                said_at = {line.get("case"): n for n, line in enumerate(s.lines)}
                new.sort(key=lambda x: said_at.get(x["message"]["case"], -1))  # in the order a person decided, also when several came at once or before there was a lab
            if new:
                add_lines(self.file, new)  # on disk before it is sent, so a version is never used for two things
                for line in new:
                    case = line["message"]["case"]
                    self.last[case] = self.waiting[case] = line
                    self.number(case)
                    self.later.pop(case, None)
            self.looked = state

    @staticmethod
    def pause(usual, asked):
        """How long to wait: as long as it asked for with Retry-After, or longer. A bit more by chance, so not everything comes back at once."""
        return max(usual, asked) * random.uniform(1, 1.25)

    def name(self, message):
        """The webhook-id: one word for this version of this case, the same each time it is sent. Made from all of the message and the results
        folder, so that two folders with the same names never share one. No dot in it, as the signature puts dots between its parts."""
        return "msg_" + hashlib.sha256(f"{self.store.path}\n{json.dumps(message, sort_keys=True)}".encode()).hexdigest()[:32]

    def send(self, message, url=None, id=None):
        """(None, 204, 0) if it arrived, else what is wrong, the error it answered with, if it did, and how many seconds it asks us to wait.
        Never much longer than WAIT, also for an address that answers one letter at a time. Signed as Standard Webhooks says:
        https://github.com/standard-webhooks/standard-webhooks/blob/main/spec/standard-webhooks.md"""
        url, id, at, body = url or self.url, id or self.name(message), int(time.time()), json.dumps(message, ensure_ascii=False).encode()
        headers = {"Content-Type": "application/json", "webhook-id": id, "webhook-timestamp": str(at)}
        if self.signs:
            all_ = [self.signs["secret"], *(x["secret"] for x in self.signs["old"] if x["until"] > at)]
            headers["webhook-signature"] = " ".join("v1," + base64.b64encode(hmac.digest(key(x), f"{id}.{at}.".encode() + body, "sha256")).decode() for x in all_)
        if url.username:
            headers["Authorization"] = "Basic " + base64.b64encode(f"{urllib.parse.unquote(url.username)}:{urllib.parse.unquote(url.password or '')}".encode()).decode()
        out = []
        t = threading.Thread(target=lambda: out.append(self.call(url, body, headers)), daemon=True)
        t.start()
        t.join(WAIT + 1)
        return out[0] if out else ("does not answer within 20 seconds", None, 0)

    @staticmethod
    def call(u, body, headers):
        """Not urllib: that follows a redirect, and would take the page it ends on for a yes."""
        try:
            c = (http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection)(u.hostname, u.port, timeout=WAIT)
            try:
                c.request("POST", (u.path or "/") + (f"?{u.query}" if u.query else ""), body, headers)
                r = c.getresponse()
                code, rest = r.status, r.headers.get("Retry-After", "")
            finally:
                c.close()
        except Exception as e:  # whatever it is, it did not arrive. Not printed, as the address could be in the text
            return next((words for kind, words in WRONG if isinstance(e, kind)), "cannot be reached"), None, 0
        return (None, code, 0) if 200 <= code < 300 else (f"answers with error {code}", code, asked(rest))
