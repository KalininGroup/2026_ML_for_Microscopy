"""What is in the images of a run: the kind of object, its name, its classes, and what the numbers in the masks mean.

A lab's masks may use other numbers than ours, and may be about something we have no settings for. The person says it once, on the start
page or with --object other:Nucleus and --numbers. It is kept in run.json, and the files stay as they are: the numbers are changed while a mask is read."""
import base64, io, json, pathlib, time, unicodedata
import numpy as np
from PIL import Image
from . import OBJECTS, Problem, readers

MOST = 7        # things with a name, next to the background. More colours than that cannot be told apart by everyone
LARGEST = 65535 # the highest number that can have a meaning of its own
ASK = 20        # with more different numbers than this in a mask, each thing has a number of its own, and there is nothing to ask


def plain(text, what):
    """A name that somebody typed. It is shown on the page and written in tables, so nothing in it may mean something there."""
    text = " ".join(unicodedata.normalize("NFC", str(text)).split())
    if not text:
        raise Problem(f"{what} is empty.")
    if len(text) > 40:
        raise Problem(f"{what} is too long. Use at most 40 characters.")
    if any(unicodedata.category(c)[0] == "C" or c in '<>&"=,' for c in text):
        raise Problem(f"{what} has a character in it that cannot be used. Leave out < > & = , and quotes.")
    return text


def pairs(text):
    """What comes after --numbers: "10=lamella,20=platinum" -> {"10": "lamella", "20": "platinum"}."""
    out = {}
    for one in text.split(","):
        number, is_, name = one.partition("=")
        if not is_ or not number.strip().isdecimal():
            raise Problem(f"Write --numbers as number=name, with commas between them, for example 10=lamella,20=platinum. This part does not fit: {one.strip()[:60] or 'an empty one'}.")
        if out.setdefault(number.strip(), name) != name:
            raise Problem(f"--numbers gives two meanings to {number.strip()}.")
    return out


def kind(object, numbers=None, before=None):
    """object: one of OBJECTS, or "other:Nucleus" for anything else. Returns {"object", "name", "classes", "numbers", "tag", "thin"}. numbers: {number in the files: name of the class}, or {} if they are ours.
    What is left out (None) is taken from before, an earlier run in the same place, if that was about the same kind of object.
    tag: what a result or a decision depends on. thin: see OBJECTS."""
    object, _, name = object.partition(":")
    if object not in OBJECTS or name and not OBJECTS[object].get("free"):
        raise Problem(f"There is no kind of object called {object}{_}{name}. Choose one of {', '.join(k for k, o in OBJECTS.items() if not o.get('free'))}, or other:NAME for anything else.")
    if before and before.get("object") == object:
        name, numbers = name or before.get("called"), before.get("numbers") if numbers is None else numbers
    about, free = OBJECTS[object], OBJECTS[object].get("free")
    if free and name and name.strip().casefold() == "background":  # both answers to every question would read the same
        raise Problem("The object cannot be called Background, as that is the name for everything around it.")
    if free and not name:
        raise Problem(f"Say what the object is, for example {object}:Nucleus.")
    name = plain(name, "The name of what is in the images") if free else about["name"]
    classes = ["Background", name] if free else about["classes"]
    meaning = {}
    for n, said in (numbers or {}).items():
        if not str(n).isdecimal() or int(n) > LARGEST:
            raise Problem(f"{str(n)[:20]} cannot be a number in a mask. Use whole numbers from 0 to {LARGEST}.")
        meaning[int(n)] = plain(said, f"The name of number {int(n)}")
    if meaning:
        meaning = dict(sorted({0: "Background", **meaning}.items()))
        if free:
            classes = ["Background"]
            for said in meaning.values():
                if said.casefold() not in [c.casefold() for c in classes]:
                    classes.append(said)
            if len(classes) > MOST + 1:
                raise Problem(f"Those are {len(classes) - 1} different names, and the page can show {MOST}. Give some numbers the same name, or call them background.")
        known = {c.casefold(): c for c in classes}
        for n, said in meaning.items():
            if said.casefold() not in known:
                raise Problem(f"Number {n} cannot be {said}. {name} has: {', '.join(c.lower() for c in classes)}.")
            meaning[n] = known[said.casefold()]
        if set(meaning.values()) == {"Background"}:
            raise Problem("All numbers are background, so nothing would be left to check.")
        if meaning == dict(enumerate(classes)) and not free and len(classes) > 2:
            meaning = {}  # they are ours after all
    return {"object": object, "name": name, "classes": classes, "numbers": {str(n): c for n, c in meaning.items()}, "thin": bool(about.get("thin") or free and len(classes) == 2),
            "tag": [object, classes, {str(n): c for n, c in meaning.items()}] if meaning or free else object}


def unfit(name, deep, cases, some=20):
    """One sentence if our judge cannot take these images: flat ones of something it knows as volumes, or the other way round. Looks at the first ones."""
    if deep is None:
        return None
    forms = [readers.depth(c["image"]) for c in cases[:some]]
    wrong = [n for n in forms if n == (2 if deep else 3)]
    return misfit(name, deep, "these images are" if len(wrong) == len(forms) else "some of these images are") if wrong else None


def misfit(name, deep, these="this image is"):
    many = not these.startswith("this")
    return f"The object {name.lower()} needs {'volumes' if deep else 'flat images'}, and {these} {'flat' if deep else 'volumes' if many else 'a volume'}. Is it the right object?"


def said(run):
    """The object and the numbers of a run, as they were said: ("other:Nucleus", {...})."""
    return f"{run['object']}:{run['called']}" if OBJECTS[run["object"]].get("free") else run["object"], run.get("numbers") or {}


def ours(kind):
    """{number in the files: our class number}, or None if the numbers are ours."""
    return {int(n): kind["classes"].index(c) for n, c in kind["numbers"].items()} or None


def before(results):
    """What was said about the images of this results folder, and which cases went wrong. None if it is new."""
    try:
        run = json.loads((pathlib.Path(results) / "run.json").read_text(encoding="utf-8"))
        return {"folder": run["folder"], "object": run["object"], "called": run.get("called") or "", "numbers": run.get("numbers") or {}, "failed": [c["id"] for c in run["cases"] if c["status"] == "failed" or "problem" in c]}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def count(a):
    """{number: how many pixels have it} for a mask, or None if these are not class numbers, or too many different ones."""
    out = {}
    for p in [a] if a.ndim == 2 else a:
        if p.dtype.kind not in "uib":
            if p.dtype.kind != "f" or not np.isfinite(p).all() or (p != np.floor(p)).any():
                return None
        if p.min() < 0 or p.max() > LARGEST:
            return None
        n = np.bincount(p.astype(np.uint16).ravel())
        for k in np.flatnonzero(n).tolist():
            out[k] = out.get(k, 0) + int(n[k])
        if len(out) > ASK + 1:
            return None
    return out


def survey(folder, failed=(), seconds=4):
    """Which numbers are in the masks, and one image to see them on: {"numbers", "case", "source", "mixed": only one of the two is
    an MRC file, "size", "grey", "at"}. {"numbers": None} if there is nothing to ask. It reads the first image, those that went wrong before, and then as many others as fit in a few seconds."""
    cases, until = [c for c in readers.scan(folder, empty=True)["cases"] if c["masks"]], time.monotonic() + seconds
    cases = [c for _, c in sorted(enumerate(cases), key=lambda x: (x[0] > 0, x[1]["id"] not in failed, x[0]))]
    found, best = set(), None
    for k, case in enumerate(cases):
        for source, path in case["masks"]:
            if k and time.monotonic() >= until:
                break
            try:
                n = count(readers._read(path, "The mask")[0])
            except Problem:
                continue  # the run says what is wrong with it
            if n is None:
                continue
            found |= set(n)
            if not best or len(n) > len(best[2]):
                best = case, source, n, path
    if not best or len(found) > ASK + 1:
        return {"numbers": None}
    out = {"numbers": sorted(found), "case": best[0]["id"], "source": best[1], "mixed": readers.mixed([best[0]])}
    try:
        return {**out, **picture(best[0]["image"], best[3], out["numbers"])}
    except Problem:
        return out


def picture(image, mask, numbers):
    """The image as the page shows it, and for each of its pixels which of the numbers the mask has there. Of a volume the slice with most in it."""
    m, _ = readers._read(mask, "The mask")
    a, _ = readers._read(image, "The image", m.shape)
    if a.dtype.kind not in "uif":
        raise Problem("The image does not hold plain numbers.")
    if m.ndim == 3:
        z = max(range(0, len(m), max(1, len(m) // 16)), key=lambda z: (len(np.unique(m[z, ::4, ::4])), np.count_nonzero(m[z, ::4, ::4])))
        a, m = a.reshape(m.shape)[z], m[z]
    f = -(-max(m.shape) // 400)
    a, m = np.nan_to_num(a.reshape(m.shape)[::f, ::f].astype(np.float32)), m[::f, ::f]
    lo, hi = np.percentile(a, (.5, 99.5))
    buf = io.BytesIO()
    Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)).save(buf, "webp", quality=80)
    words = lambda b: base64.b64encode(b).decode()
    return {"size": [m.shape[1], m.shape[0]], "grey": "data:image/webp;base64," + words(buf.getvalue()), "at": words(np.searchsorted(numbers, m).astype(np.uint8).tobytes())}
