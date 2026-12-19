"""One case, start to finish: read the files, ask the judge, check its answer, find the places, write the pictures and the result.

Runs in a process of its own, so a judge that crashes takes one case with it and not the run. Whatever goes wrong with the files
or the judge, the case goes to a person with the reason. Only a failure to write the result stops the run.
"""
import gzip, hashlib, importlib.util, io, json, os, pathlib, sys, threading, time, traceback
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.measure import find_contours
from . import judge as judges
from . import FORMAT, HERE, OBJECTS, SHARED, Problem, kinds, readers, say_utf8

try:
    from .judgement import MODES, check  # installed: hatch_build.py put a copy in the package
except ImportError:
    sys.path.append(str(SHARED / "interface"))
    from judgement import MODES, check  # in the repository: the one home of the judge's format

FLAT, DEEP, SLICES, ROW = 768, 256, 64, 8  # longest side of a flat picture, of a slice, slices shown, slices in a row
SUSPECT = 0.5                              # a pixel of the judge's map counts as likely wrong from here up
LEAST, LEAST_DEEP, LEAST_ALONE = 200, 60, 4 # smallest place in display pixels: in a flat image, in a volume, and with one mask.
WINDOW = 96                                # of a place in a volume, at most this many display pixels of a slice are asked about, so that a person sees what it is about
ASKED = 6                                  # how many places the page asks about at first: ROUND in app.js
TANGLED = 30                               # a question about a volume whose two pictures have more separate pieces than this is asked last, as nobody can see what it is about. On 10 volumes the first one had up to 14, or 66 and 68
MOST = 24                                  # how many places to keep. 63 fit in the file. The page asks about a few of them
DISK = np.hypot(*np.mgrid[-3:4, -3:4]) < 3.5  # a bridge thinner than this, in display pixels, does not join two places
SURE = 0.75                                # a place is sure when more than this share of the other masks disagree there, on average, and there are two or more.


# The only place that knows how a judge names its reasons. Everything after it, on screen and in the files, shows a list: any
# number, any names. If the judge's format changes, change this. A name that is not here is shown as it is.
LABELS = {"image_fit": "Fits the image", "physics": "Right shape", "disagreement": "Matches others"}


def reasons(mask):
    return [{"key": k, "name": LABELS.get(k, k.replace("_", " ").capitalize()), "score": number(p["score"]), "reason": p["reason"]} for k, p in mask["pillars"].items() if p]


def number(x):
    return None if x is None else round(float(x), 4)


def load_judge(spec):
    """"path/to/file.py:function", the name of a judge that comes with the tool, "built-in" or "sample" -> (function, what a results folder says about it)."""
    if name := judges.shipped(spec):
        judge, files = judges.load(name), judges.files(name)
    else:
        path, _, name = spec.rpartition(":")
        path = pathlib.Path(path).expanduser().resolve()
        if not name or path.suffix != ".py" or not path.is_file():
            raise Problem(f"There is no judge at {spec}. Write it as path/to/file.py:function, or choose one that comes with the tool: {', '.join(judges.names())}.")
        sys.path.insert(0, str(path.parent))  # so it can import what lies beside it
        try:
            module = importlib.util.module_from_spec(where := importlib.util.spec_from_file_location("plugged_in_judge", path))
            sys.modules["plugged_in_judge"] = module
            where.loader.exec_module(module)
            judge = getattr(module, name, None)
        except ModuleNotFoundError as e:
            raise Problem(f"The judge in {path.name} needs the package {e.name}, which is not installed beside this tool. How to add it: Docs, Writing a judge, Bigger judges.")
        except (Exception, SystemExit) as e:
            raise Problem(f"The judge in {path.name} could not be loaded. {type(e).__name__}: {e}")
        if not callable(judge):
            raise Problem(f"There is no function called {name} in {path.name}.")
        files = sorted(f for f in path.parent.iterdir() if f.suffix in (".py", ".json"))  # a change in a helper or a settings file beside it is a change of judge too
    seen = hashlib.sha1(f"{FORMAT}:{name}".encode())
    for f in files:
        seen.update(f.read_bytes())
    cuts = getattr(judge, "cuts", None)
    if cuts is not None and not callable(cuts):
        try:
            cuts = {m: [float(x) for x in cuts[m]] for m in MODES}
            assert all(len(v) == 2 and 0 <= v[1] <= v[0] <= 1 for v in cuts.values())
        except Exception:
            raise Problem(f"{name}.cuts must give two numbers for each of {', '.join(MODES)}: accept from, send back below. Both from 0 to 1.")
        if sorted((cuts[m][0] for m in MODES), reverse=True) != [cuts[m][0] for m in MODES] or sorted(cuts[m][1] for m in MODES) != [cuts[m][1] for m in MODES]:
            raise Problem(f"{name}.cuts are in the wrong order. A more cautious mode must accept later and send back later: {' first, then '.join(MODES)}.")
    # Limits that are not always the same come as a function of the object and the number of masks. It gives None where there are none to show
    at = cuts if callable(cuts) else lambda object, masks: cuts
    # A judge is a stand-in until its own file says `judge.placeholder = False`, so nobody shows made-up scores as real by accident.
    return judge, {"name": name, "version": seen.hexdigest()[:12], "placeholder": bool(getattr(judge, "placeholder", True)), "cuts": at}


_judges = {}


def start_worker():
    """Stop together with the app, also when it is killed, so nothing keeps writing behind its back."""
    import multiprocessing as mp, signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is for the app, which then stops us
    say_utf8()
    sys.stdout.reconfigure(line_buffering=True)   # we are killed at the end, and what a judge printed would be lost
    parent = mp.parent_process()
    threading.Thread(target=lambda: (parent.join(), os._exit(1)), daemon=True).start()


def shrink(v, fz, f, how):
    """(Z, Y, X) to one value for each block of fz x f x f. A few slices at a time, so memory stays small."""
    if fz == f == 1 and how != "mean":
        return np.asarray(v)
    Z, Y, X = v.shape
    h, w = -(-Y // f), -(-X // f)
    rows = []
    for z in range(0, Z, fz):
        s = np.pad(v[z:z + fz], ((0, 0), (0, h * f - Y), (0, w * f - X)), "edge")
        blocks = lambda a: a.reshape(len(a), h, f, w, f)
        if how == "mean":
            if Z > 1:  # volumes are noisy
                s = ndi.gaussian_filter(s.astype(np.float32), (0, 1, 1))
            rows.append(blocks(s).mean((0, 2, 4), dtype=np.float32))
        elif how == "any":
            rows.append(blocks(s).max((0, 2, 4)))
        else:  # the class most of the block has. A tie goes to the higher class, so nothing marked vanishes at 50%
            s = s.astype(np.uint8)
            kinds = np.flatnonzero(np.bincount(s.ravel()))
            rows.append(kinds[::-1][np.argmax([blocks(s == k).sum((0, 2, 4), dtype=np.int32) for k in kinds[::-1]], 0)].astype(np.uint8))
    return np.stack(rows)


def fewer_points(line, far):
    """The same outline with fewer points, never more than `far` from the original (Douglas and Peucker). Like approximate_polygon in
    scikit-image, which loads so much of SciPy that the first start after an install took ten seconds longer."""
    keep, todo = {0, len(line) - 1}, [(0, len(line) - 1)]
    while todo:
        a, b = todo.pop()
        p, along = line[a + 1:b], line[b] - line[a]
        if not len(p):
            continue
        t = np.clip((p - line[a]) @ along / max(along @ along, 1e-12), 0, 1)  # the nearest point of the straight piece from a to b
        off = np.hypot(*(p - line[a] - t[:, None] * along).T)
        if off.max() > far:
            k = a + 1 + int(off.argmax())
            keep.add(k)
            todo += [(a, k), (k, b)]
    return line[sorted(keep)]


def heat(v, fz, f):
    """How strongly the judge marks each block of a map: the mean of its marked pixels."""
    Z, Y, X = v.shape
    h, w = -(-Y // f), -(-X // f)
    total, count = [], []
    for z in range(0, Z, fz):
        s = np.pad(np.asarray(v[z:z + fz], np.float32), ((0, 0), (0, h * f - Y), (0, w * f - X)))
        blocks, on = s.reshape(len(s), h, f, w, f), (s >= SUSPECT).reshape(len(s), h, f, w, f)
        total.append((blocks * on).sum((0, 2, 4)))
        count.append(on.sum((0, 2, 4)))
    return np.stack(total) / np.maximum(np.stack(count), 1)


def apart(bad, masks, i, least):
    """The marked pixels of mask i cut into parts that each have one answer: in one part this mask says one thing, and so does each other
    mask. Returns (the number of the part in each pixel, how many parts)."""
    # With two classes the others can only say the opposite, so what this mask says is enough.
    # ponytail: many masks of many classes would cut a place into crumbs, so from five masks on only this mask's class counts
    key = masks[i].astype(np.int64) if masks.max() < 2 or len(masks) > 4 else sum(m.astype(np.int64) << 4 * k for k, m in enumerate(masks))
    lab, n = np.zeros(bad.shape, np.int32), 0
    for k in np.unique(key[bad]):
        here = bad & (key == k)
        box = ndi.find_objects(here.astype(np.uint8))[0]  # only where it is: there can be a hundred of these in an image
        here = here[box]
        if len(bad) > 1:
            part, m = ndi.label(here, np.ones((3, 3, 3)))
        else:  # a flat image: cut where two parts hang together by a thread. A long thin part is one of its own
            core = ndi.binary_opening(here[0], DISK)
            thin, t = ndi.label(here[0] & ~core, np.ones((3, 3)))
            long = np.bincount(thin.ravel(), minlength=t + 1) >= least
            long[0] = False
            part, m = ndi.label(core)
            more, t = ndi.label(long[thin], np.ones((3, 3)))
            part[more > 0] = more[more > 0] + m
            m += t
            if m:  # the crumbs along an edge go with the part they touch
                near = ndi.distance_transform_edt(part == 0, return_distances=False, return_indices=True)
                whole, _ = ndi.label(here[0], np.ones((3, 3)))
                owner = part[tuple(near)]
                crumb = here[0] & (part == 0) & (whole == whole[tuple(near)])
                part[crumb] = owner[crumb]
            part = part[None]
        lab[box][part > 0] = part[part > 0] + n
        n += m
    return lab, n


def smooth(region, own, taken, big, least):
    """A flat place without its small holes and gaps, and with the scraps around it that it cuts off from the rest of its material (own).
    Else the place, filled with another answer, shows islands and slivers that no mask has. taken: pixels of places that were found
    before, big: of others that will be."""
    out = region | ndi.binary_closing(np.pad(region, 4), DISK)[4:-4, 4:-4] & own & ~taken & ~big
    thin = lambda x: x & ~ndi.binary_opening(np.pad(x, 2, "edge"), np.ones((3, 3)))[2:-2, 2:-2]
    out |= thin(own & ~out) & ~thin(own) & ndi.binary_dilation(out, iterations=3) & ~taken  # a thread that only the filling makes
    scraps, n = ndi.label(own & ~out)
    small = np.bincount(scraps.ravel(), minlength=n + 1) < least
    small &= np.isin(np.arange(n + 1), scraps[ndi.binary_dilation(out, np.ones((3, 3)))])  # only what touches it
    small[np.concatenate([[0], scraps[0], scraps[-1], scraps[:, 0], scraps[:, -1]])] = False  # it goes on outside this window
    return out | small[scraps] & ~taken


def densest(region):
    """What to show of a place in a volume: (the slice, its pixels there). In space a place is one thing, but in a placenta it can run through all slices and all over each of them.
    A question about all of it points at nothing. So it is about the window that holds the most of it, on one of the five fullest slices."""
    best = -1, 0, None
    for z in np.argsort(-region.sum((1, 2)), kind="stable")[:5]:
        near = ndi.uniform_filter(region[z].astype(np.float32), WINDOW, mode="constant")
        y, x = np.unravel_index(near.argmax(), near.shape)
        if near[y, x] > best[0] + 1e-6:
            best = near[y, x], int(z), (y, x)
    _, z, (y, x) = best
    piece, half = np.zeros(region.shape[1:], bool), WINDOW // 2
    here = slice(max(0, y - half), y + half), slice(max(0, x - half), x + half)
    piece[here] = region[z][here]
    return z, piece


def tangled(mine, theirs):
    """Are there so many separate pieces between the corners, in A and B together, that a person sees only lines?"""
    return sum(ndi.label(m == k)[1] for m in (mine, theirs) for k in np.unique(m)) > TANGLED


def places(bad, masks, i, least, doubt):
    """The error map of mask i as a short list of places: the sure ones first, the biggest first in each group, and in a volume one that nobody can read later. Each says what every
    mask has there. Also a picture with the number of the place in each of its pixels. doubt: how strong the
    doubt is in each pixel, from 0 to 1. With two other masks or more it is the share of them that disagree."""
    lab, n = apart(bad, masks, i, least)
    number = np.zeros(bad.shape, np.uint8)
    if not n:
        return [], number
    sizes, boxes, found = np.bincount(lab.ravel())[1:], ndi.find_objects(lab), []
    H, W = bad.shape[1:]
    strong = np.bincount(lab.ravel(), doubt.ravel(), n + 1)[1:] / np.maximum(sizes, 1)
    sure = (strong > SURE) & (len(masks) > 2)
    for k in [k for k in np.lexsort((-sizes, ~sure)) if sizes[k] >= least][:MOST]:
        box = boxes[k] if len(bad) > 1 else (boxes[k][0], *(slice(max(0, b.start - 4), b.stop + 4) for b in boxes[k][1:]))
        region = (lab[box] == k + 1) & (number[box] == 0)
        if region.sum() < least:  # the one beside it took the rest
            continue
        z, piece = densest(region) if len(bad) > 1 else (0, region[0])
        ys, xs = np.nonzero(piece)
        y0, x0 = box[1].start, box[2].start
        by = [int(np.bincount(m[box][region]).argmax()) for m in masks]
        if len(bad) == 1:
            big = (lab[box] > 0) & (np.concatenate([[0], sizes])[lab[box]] >= least) & ~region
            region[0] = smooth(region[0], masks[i][box][0] == by[i], number[box][0] > 0, big[0], least)
            piece = region[0]
            ys, xs = np.nonzero(piece)
        number[box][region] = len(found) + 1
        others = by[:i] + by[i + 1:]
        most = max(others, key=others.count) if others else None
        fat = np.pad(ndi.binary_dilation(np.pad(piece, 4), iterations=3), 1)
        line = fewer_points(max(find_contours(fat.astype(float), 0.5), key=len) - 5, 0.8)
        found.append({"z": box[0].start + z, "box": [int(x0 + xs.min()), int(y0 + ys.min()), int(x0 + xs.max()) + 1, int(y0 + ys.max()) + 1], "size": int(region.sum()), "sure": bool(sure[k]), "strength": round(float(strong[k]), 2),
                      "path": "M" + "L".join(f"{min(W, max(0, x + x0)):.0f} {min(H, max(0, y + y0)):.0f}" for y, x in line) + "Z",
                      "says": by[i], "others": most if others and most != by[i] and others.count(most) * 2 > len(others) else None, "by": by})
        if len(bad) > 1:
            here = z, slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
            mine = masks[i][box][here]
            if tangled(mine, np.where(region[here], 255 if found[-1]["others"] is None else found[-1]["others"], mine)):
                found[-1]["tangled"] = True
    # Of those that are asked about, the tangled ones come last. Here, so that the list, the numbers on the image and the questions agree by themselves
    asked = min(ASKED, sum(f["sure"] for f in found) or len(found))
    order = sorted(range(asked), key=lambda n: found[n].get("tangled", False))
    if order != list(range(asked)):
        table = np.arange(MOST + 1, dtype=np.uint8)
        table[np.array(order) + 1] = np.arange(1, asked + 1)
        found[:asked], number = [found[n] for n in order], table[number]
    return found, number


def rank(c, i):
    """1 is the best mask of this image. Equal ones share it: copies, and all where the judge gives no order."""
    return 1 + sum(m["rank_score"] > c["masks"][i]["rank_score"] for m in c["masks"])


def as_word(name):
    """A class in the middle of a sentence. A name with capitals inside, like DNA, stays as it is."""
    return name if name[1:] != name[1:].lower() else name.lower()


def question(flags, names, one):
    """The case in one line for the list. It asks, and does not say which mask claims what, so the person looks first."""
    if one:
        return flags and "Some parts look wrong."
    if flags and len(flags[0]["by"]) > 2 and not flags[0]["sure"]:
        return f"No clear mistake. Check {len(flags)} place{'s' * (len(flags) > 1)}."
    for f in flags:
        if len(said := sorted(set(f["by"]), key=lambda k: (k == 0, k))) > 1:
            *most, last = (as_word(names[k]) for k in said)
            return (f"Is it {', '.join(most)} or {last}?" if len(names) > 2 else f"{names[1]} or not?")
    return flags and "Some parts look wrong."  # two masks that draw a place differently, and neither says what else is there


def insist(act, *what):
    """On Windows a file that another program has open cannot be moved or deleted. Often that lasts a moment."""
    for wait in (.05, .2, 1):
        try:
            return act(*what)
        except PermissionError:
            time.sleep(wait)
    return act(*what)


def swap_in(path, data, beside=None):
    """Write beside, then rename: a reader sees the old file or the new one, never half of one."""
    tmp = (beside or path.parent) / f"{path.name}.{os.getpid()}.tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        insist(os.replace, tmp, path)
    except OSError:  # a full disk: half a file would only take up more of it
        tmp.unlink(missing_ok=True)
        raise


def file_name(id):
    """A safe name for a case's files. It never has a dot, so no case can land on another one's thumbnail. Capitals count as unsafe:
    on a Mac or Windows, A and a are the same file."""
    safe = "".join(c if c.isascii() and (c.isalnum() or c in "-_") else "_" for c in id)[:80]
    return safe if safe == id == id.lower() else f"{safe}-{hashlib.sha1(id.encode()).hexdigest()[:8]}"


def webp(a, quality):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "webp", quality=quality)
    return buf.getvalue()


def work(case, kind, spec, out):
    """Judge one case and write it. kind: what is in the image, from kinds.py. Returns the entry that run.json lists."""
    began, out = time.monotonic(), pathlib.Path(out)
    if spec not in _judges:
        _judges[spec] = load_judge(spec)
    judge, about = _judges[spec]
    entry = {"id": case["id"], "file": file_name(case["id"]), "status": "done", "object": kind["object"], "files": case["files"], "judge": about["version"],
             "placeholder_scores": about["placeholder"], "classes": kind["classes"], "masks": [], "order": [], "verdict": dict.fromkeys(MODES, "review")}
    insist((out / f"{entry['file']}.json").unlink, True)  # from here until the last line this case counts as not judged
    try:
        pictures = judge_files(case, kind, judge, about["cuts"], entry)
    except Problem as e:
        why, *more = e.args
        entry.update(status="failed", why=why, error=more[0] if more else "", fix=more[1] if len(more) > 1 else "Fix the file and run the tool again.")
        pictures = {}
    except Exception as e:  # a file or a judge did something nobody thought of. It may cost this case, never the run
        traceback.print_exc()
        entry.update(status="failed", why="This image could not be judged.", error=f"{type(e).__name__}: {e}"[:400], fix="Check its files and run the tool again.",
                     masks=[], order=[], verdict=dict.fromkeys(MODES, "review"))
        pictures = {}
    entry.update(seconds=round(time.monotonic() - began, 2), at=round(time.time(), 1))  # at: since when it waits for a person
    for ending, data in pictures.items():
        swap_in(out / f"{entry['file']}.{ending}", data)
    swap_in(out / f"{entry['file']}.json", json.dumps(entry, separators=(",", ":")).encode())
    return entry


def judge_files(case, kind, judge, cuts, entry):
    seen = {}
    try:
        return judge_arrays(case, kind, judge, cuts, entry, seen)
    finally:  # what was really read, not what was there when the case was found. The run compares the two
        entry["files"] = readers.fingerprint(case, kind["tag"], seen)


def judge_arrays(case, kind, judge, cuts, entry, seen):
    object, names, meaning = kind["object"], kind["classes"], kinds.ours(kind)
    count, width = readers.voxels(case["image"])
    need, have = count * (width + 3 * len(case["masks"]) + 4), readers.memory()
    if have and need > .8 * have:
        raise Problem("This volume is too big for this computer.", f"It needs about {need / 1e9:.0f} GB of memory and there are {have / 1e9:.0f} GB.", "Run the tool on a bigger computer, or cut the volume into parts.")
    image, spacing = readers.image(case["image"], seen)
    if kind.get("deep") is not None and (image.ndim == 3) != kind["deep"]:  # the judge would crash, or accept by limits that were never measured on such images
        raise Problem(kinds.misfit(kind["name"], kind["deep"]), "", "Open the folder again and choose another object, or use --object.")
    if not case["masks"]:
        raise Problem("There is no mask for this image.", "No folder in masks has a file with the same name.")
    masks, sources, trouble, todo = [], [], [], []
    for source, path in case["masks"]:
        try:
            masks.append(readers.mask(path, source, image.shape, names, seen, meaning))
            sources.append(source)
        except Problem as e:
            trouble.append(str(e)); todo += e.args[2:]
    if not masks:
        raise Problem(trouble[0], " ".join(trouble[1:]), *todo[:1])

    # Small copies for the page, made before the judge runs, so nothing it does to the arrays can change what a person sees.
    deep = image.ndim == 3
    cube = lambda a: a if deep else a[None]
    Z, Y, X = cube(image).shape
    fz, f = -(-Z // SLICES), max(1, -(-max(Y, X) // (DEEP if deep else FLAT)))
    how = "any" if kind["thin"] else "most"
    small = np.stack([shrink(cube(m), fz, f, how) for m in masks])
    grey = shrink(cube(image), fz, f, "mean")
    lo, hi = np.percentile(grey, (.5, 99.5))
    grey = (np.clip((grey - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)

    crash = "The image is fine, the judge is not. Fix the judge and run the tool again."
    try:
        said = judge(image, list(masks), object, spacing)
    except (Exception, SystemExit) as e:
        raise Problem("The judge failed on this image.", f"{type(e).__name__}: {e}"[:400], crash)
    try:
        check(said, masks)
    except Exception as e:
        raise Problem("The judge gave an answer the tool cannot use.", str(e)[:400], crash)
    if OBJECTS[object].get("free") and set(said["verdict"].values()) != {"review"}:  # whatever a judge says: nobody has set limits for this object
        said.update(verdict=dict.fromkeys(MODES, "review"), why=said["why"] + " But nobody has set limits for this object, so a person decides.")
    marks, warm, nothing = [], [], [m["map"] is None for m in said["masks"]]
    for m in said["masks"]:
        map = m.pop("map")  # pop: ten maps of a big volume fill a laptop
        map = np.zeros(image.shape, np.float16) if map is None else np.asarray(map)
        marks.append(map >= SUSPECT)
        if kind.get("deep") is False and len(masks) > 2:  # v7 also doubts some pixels on which all masks agree. The page says that red is where others disagree, so there it must be true
            marks[-1] &= np.any([m_ != masks[len(marks) - 1] for m_ in masks], 0)
        # With three or more masks the judge's map says where the places are. How sure each place is comes from counting the other masks, also
        # for a judge from outside: "sure" then means what the page says (most of them disagree), and the order of the places was measured
        # with this count, not with a judge's own values
        warm.append(heat(cube(map), fz, f) if len(masks) < 3 else np.mean([small[len(warm)] != m for k, m in enumerate(small) if k != len(warm)], 0, dtype=np.float32))
        del map
    bad = np.stack([shrink(cube(m), fz, f, how).astype(bool) for m in marks])
    # With one or two masks our judge's map is not worth showing. Two masks have none. For one mask of a lamella, most of what it marks is too thin to be seen, and the biggest red
    # place can be right (looked at ten images, 17 Dec). It is better to say that nobody knows than to send a person to wrong places, or to let them think that all is well.
    # A judge from outside is shown as it is.
    blind = [kind.get("deep") is not None and (len(masks) < 3 or none) for none in nothing]
    for i in np.flatnonzero(blind):
        bad[i], marks[i][...] = False, False

    one = len(masks) == 1
    found, numbers = zip(*(places(bad[i], small, i, LEAST_ALONE if one else LEAST_DEEP if deep else LEAST, warm[i]) for i in range(len(masks))))
    level = np.where(bad, np.clip(np.round([126 * (w - SUSPECT) for w in warm]), 1, 63), 0).astype(np.uint16)  # 1 to 63: a doubt from 0.5 to 1
    for i, (m, source) in enumerate(zip(said["masks"], sources)):
        entry["masks"].append({"source": source, "rank_score": number(m["rank_score"]), "quality": number(m["quality"]),
                               "reasons": reasons(m), "flags": found[i], **({"blind": True} if blind[i] else {}), **({"profile": bad[i].sum((1, 2)).tolist()} if deep else {})})
    order = sorted(range(len(masks)), key=lambda i: -said["masks"][i]["rank_score"])
    best = entry["masks"][order[0]]
    D, H, W = grey.shape
    z = best["flags"][0]["z"] if best["flags"] else int((small[order[0]] > 0).sum((1, 2)).argmax())  # without places, the slice that shows most of the mask
    w, h = min(W, H * 1.5), min(H, W / 1.5)  # the middle of the picture, 3 wide to 2 high
    thumb = [int((W - w) / 2), int((H - h) / 2), max(1, int(w)), max(1, int(h))]
    entry.update(size=[W, H], slices=D, raw=[X, Y, Z], step=[f, fz], thumb=thumb, order=order, verdict=dict(said["verdict"]), why=said["why"], start=z, cuts=best["quality"] is not None and cuts(object, len(masks)) or None)
    if blind[order[0]] and "review" in said["verdict"].values():
        n, all_ = sum(not any(np.array_equal(m, masks[j]) for j in range(i)) for i, m in enumerate(masks)), len(masks)  # copies are no help
        if n > 2:
            why = said["why"]
        elif all_ > 2 and n == 2:
            why = f"Only 2 of the {all_} masks are different. With three or more different ones the tool can compare."
        elif all_ > 2:
            why = f"All {all_} masks are the same. With three or more different ones the tool can compare."
        else:
            why = f"With {'one mask' if one else 'two masks'}, the tool cannot say where {'it is' if one else 'they are'} wrong. With three or more it can compare."
        entry["why"] = entry["limit"] = f"{why} Look for yourself."
    elif "review" in said["verdict"].values():
        entry["why"], entry["limit"] = question(best["flags"], names, one) or said["why"], said["why"]  # what to look at, and why it asks at all
    elif "reject" not in said["verdict"].values():
        entry["why"] = "The tool found no reason to ask you."
    if trouble:  # it could still judge the rest, but it must not settle a case that has a broken part
        entry.update(verdict=dict.fromkeys(MODES, "review"), why=trouble[0], problem=" ".join(trouble), limit=" ".join(trouble) + " So the tool asks you.")

    sheet = np.zeros((-(-D // ROW) * H, ROW * W), np.uint8) if deep else grey[0]
    for k in range(D if deep else 0):
        sheet[k // ROW * H:k // ROW * H + H, k % ROW * W:k % ROW * W + W] = grey[k]
    x, y, w, h = thumb
    little = np.asarray(Image.fromarray(grey[z, y:y + h, x:x + w]).resize((192, 128), Image.LANCZOS))
    return {"webp": webp(sheet, 60), "thumb.webp": webp(little, 75), 
            # Two bytes for each pixel of the page, the low one first: the class in the low 4 bits, the number of the place in the next 6,
            # and in the top 6 how strongly the judge doubts it (0: not marked)
            "masks.gz": gzip.compress((small.astype("<u2") | (np.stack(numbers).astype("<u2") << 4) | (level << 10)).astype("<u2").tobytes(), 6, mtime=0),
            # The same marks at full size, to correct a mask as finely as it was drawn. Flat images only
            **({} if deep else {"marks.gz": gzip.compress(np.packbits(np.stack(marks)).tobytes(), 6, mtime=0)})}
