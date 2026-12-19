"""From a folder to cases, and from TIFF, MRC and PNG files to arrays. The true masks of the organisers' volumes are never opened, and which lamella mask a person corrected is not read.

A case is {"id", "image": path, "masks": [(source, path), ...]}. The source is the folder name the mask came from. It is shown
to the person and never reaches the judge.
"""
import csv, difflib, functools, hashlib, json, logging, os, pathlib, re, threading, zlib
from concurrent.futures import ThreadPoolExecutor
import mrcfile
import numpy as np
import tifffile
from PIL import Image
from . import SHARED, Problem

TIFF, MRC, PNG = (".tif", ".tiff"), (".mrc", ".rec", ".map"), (".png",)
ALIKE, TYPES = (TIFF, MRC, PNG), TIFF + MRC + PNG
Image.MAX_IMAGE_PIXELS = None  # its limit is below the size of some microscope images. The tool looks at the size itself before it reads


def scan(folder, empty=False):
    """What is in this folder: {"cases", "sources", "guess": the likely kind of object or None, "notes": [sentences], "ours": true for the sets our judge was tested on}.
    empty: a folder without images is fine, as they are still to come."""
    folder = pathlib.Path(folder).expanduser()
    if not folder.is_dir():
        raise Problem(missing(folder.absolute()))
    if not is_text(str(folder)):
        raise Problem("The path of this folder has letters in it that are not UTF-8 text. Rename it.")
    try:
        here = [folder] if match(folder) else [d for d in folder.iterdir() if d.is_dir() and match(d)]  # a download often adds one folder around the data
        if len(here) > 1:
            raise Problem(f"There are several sets of images in this folder. Open one of them: {', '.join(sorted(d.name for d in here)[:4])}.")
        if here:
            found = match(here[0])(here[0])
            if not found["cases"] and not empty:
                raise Problem(" ".join([f"There are no images to check in {here[0]}.", *found["notes"]]))
            found["sources"] = sorted({s for c in found["cases"] for s, _ in c["masks"]}, key=natural)
            return found
    except OSError as e:
        raise Problem(f"The folder {folder} could not be read: {e.strerror or e}.")
    around = next((d for d in folder.resolve().parents[:2] if match(d)), None)  # they chose images, masks, one model or the results
    if around:
        raise Problem(f"This is only a part of a set of images. Open the folder around it: {around}.")
    raise Problem(f"{lacks(folder)} It needs two folders inside it: images, and masks with one folder for each model.")


def match(d):
    """How to read this folder, or None if it is not a set of images."""
    kinds = ((("images", "masks"), plain), (("image", "segmentations"), volume_set))
    return next((read for names, read in kinds if all((d / n).exists() for n in names)), None) or (lamella_set if table(d) else None)


def lacks(folder):
    """What somebody finds who looks into a folder that is no set of images."""
    there = [f.name for f in folder.iterdir() if not f.name.startswith(".")]
    half = next((n for n in ("images", "masks") if (folder / n).is_dir()), None)
    return ("This folder is empty." if not there else f"This folder has {half}, and no folder {'masks' if half == 'images' else 'images'}." if half
            else "The images are in this folder itself." if pictures(folder) else "This folder has neither images nor masks.")


def root(folder):
    """The folder that holds the images, if somebody chose the one around it. So the results are in one place, whichever of the two was opened."""
    folder = pathlib.Path(folder).expanduser().resolve()
    try:
        if match(folder) or (folder / "results/run.json").is_file():
            return folder
        here = [d for d in folder.iterdir() if d.is_dir() and match(d)]
        return here[0].resolve() if len(here) == 1 else folder
    except OSError:
        return folder  # scan() says what is wrong with it


def missing(folder):
    """Which part of a path is wrong, so that nobody has to compare it letter by letter."""
    there = next((d for d in folder.parents if d.exists()), None)
    if folder.exists() or not there or not there.is_dir():
        return f"{folder if folder.exists() else there} is a file. Open the folder it is in."
    name = folder.parts[len(there.parts)]
    try:
        near = difflib.get_close_matches(name, [d.name for d in there.iterdir() if is_text(d.name) and d.is_dir()], 1, .7)
    except OSError:
        near = []
    return f"There is no folder called {name} in {there}.{f' Did you mean {near[0]}?' if near else ''}"


def natural(name):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]


def is_text(name):
    """Linux takes any bytes as a name, for example from a disk that an old Windows wrote. Those cannot be saved in a result."""
    try:
        return bool(name.encode())
    except UnicodeEncodeError:
        return False


def pictures(folder):
    return sorted((f for f in folder.iterdir() if is_text(f.name) and f.suffix.lower() in TYPES and not f.name.startswith(".") and f.is_file()), key=lambda f: natural(f.name))


def stem(f):
    """The name that an image and its masks share: grid1 for grid1.tif, grid1.mrc and grid1.ome.tif."""
    return re.sub(r"\.ome$", "", f.stem, flags=re.I) if f.suffix.lower() in TIFF else f.stem


def type_of(head):
    """The ending for a file that came without a name, from its first bytes. None if it is not one we read."""
    return ".tif" if head[:4] in (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+") else ".png" if head[:8] == b"\x89PNG\r\n\x1a\n" else ".mrc" if head[208:211] == b"MAP" else None


def plain(folder):
    images = pictures(folder / "images")
    stems = [stem(f) for f in images]
    sources = {d.name: {f.name: f for f in pictures(d)} for d in sorted((folder / "masks").iterdir(), key=lambda d: natural(d.name)) if d.is_dir() and not d.name.startswith(".") and is_text(d.name)}
    notes, used = [], set()
    if not sources and images:
        notes.append("Put each model's masks in a folder of its own, inside masks." if pictures(folder / "masks") else "The masks folder is empty.")
    cases = []
    for at, f in enumerate(images):
        alone, masks = stems.index(stem(f)) == at, []  # with a.tif and a.png the first one keeps the name, so the case does not change when the second comes
        for source, files in sources.items():
            hit = files.get(f.name) or (next((m for m in files.values() if stem(m) == stem(f)), None) if alone else None)  # a.tif and a.png
            if hit:
                masks.append((source, hit)); used.add(hit)
        cases.append({"id": stem(f) if alone else f.name, "image": f, "masks": masks})
    lost = [f"{s}/{f.name}" for s, files in sources.items() for f in files.values() if f not in used]
    if lost:
        notes.append(f"Left out, as they have no image: {', '.join(lost[:3])}{f' and {len(lost) - 3} more' if len(lost) > 3 else ''}.{'' if used else ' A mask needs the name of its image.'}")
    places = folder / "images", *(folder / "masks" / s for s in sources)
    unnamed = [f"{d.name}/{f.name.encode(errors='replace').decode()}" for d in (*places, folder / "masks") for f in d.iterdir() if not is_text(f.name)]
    if unnamed:
        notes.append(f"Left out, as their names are not UTF-8 text: {', '.join(sorted(unnamed)[:3])}{f' and {len(unnamed) - 3} more' if len(unnamed) > 3 else ''}. Rename them.")
    other = [f"{d.name}/{f.name}" for d in places for f in d.iterdir()
             if is_text(f.name) and not f.name.startswith(".") and not (f.is_file() and f.suffix.lower() in TYPES)]
    if other:
        notes.append(f"Left out, as not TIFF, MRC or PNG: {', '.join(sorted(other)[:3])}{f' and {len(other) - 3} more' if len(other) > 3 else ''}.")
    if mixed(cases):
        notes.append("Some images are MRC files and their masks are not, or the other way round. Check on the first image that the mask is the right way up.")
    return {"cases": cases, "guess": None, "notes": notes}


def mixed(cases):
    """MRC counts its rows from the bottom and most other types from the top. A file does not say if the program that made it thought of that."""
    is_ = lambda f: f.suffix.lower() in MRC
    return any(is_(c["image"]) != is_(m) for c in cases for _, m in c["masks"])


def table(folder):
    """The rows of data.csv, if it is one of the organisers' lamella set: image_id, image, and a column label_A for each mask. Else nothing: any folder can hold a data.csv."""
    try:
        with open(folder / "data.csv", newline="", encoding="utf-8-sig") as f:
            rows = csv.DictReader(f)
            return list(rows) if {"image_id", "image"} <= set(rows.fieldnames or ()) and any(k.startswith("label_") for k in rows.fieldnames if k) else []
    except (OSError, ValueError, csv.Error):
        return []


def lamella_set(folder):
    """The organisers' lamella set: every image, and every mask of it, as data.csv names them. key.csv says which mask a person corrected. It is not opened, and the masks are only called
    pred_A, pred_B and so on, after their column. Only our own tests read it, with GROUNDED_DEV=1 inside our repository: they leave that mask out, and the images we kept for the final check."""
    rows, split, notes = table(folder), SHARED / "splits/lamella_split.json", []

    def parts(name):  # of a path in the table. None if it is empty or leads out of the folder
        p = pathlib.PurePosixPath((name or "").strip().replace("\\", "/"))
        return None if not p.parts or p.is_absolute() or ".." in p.parts else p.parts

    # Where a zip was unpacked decides how much of these paths is there: all, less the first folders, or with one more around it
    some, bases = [x for r in rows if (x := parts(r["image"]))][:20], (folder, *sorted(d for d in folder.iterdir() if d.is_dir()))
    base, skip = next(((b, k) for x in some for b in bases for k in range(len(x)) if b.joinpath(*x[k:]).is_file()), (None, 0))
    if some and not base:
        raise Problem(f"data.csv names images that are not here, such as {'/'.join(some[0])}. Unpack them beside data.csv.")
    cases, left, used = [], [], set()
    for n, r in enumerate(rows, 2):  # a row that is no good costs one image, and not the run
        id, files = r["image_id"] or f"row {n}", {f"pred_{k[6:]}": v for k, v in r.items() if k and k.startswith("label_") and v and v.strip()}
        id = f"{id}, row {n}" if id in used else id; used.add(id)  # two rows with one name
        if parts(r["image"]) and all(map(parts, files.values())):
            cases.append({"id": id, "image": base.joinpath(*parts(r["image"])[skip:]), "masks": [(k, base.joinpath(*parts(v)[skip:])) for k, v in files.items()], "written": files})
        else:
            left.append(id)
    if left:
        notes.append(f"Left out, as data.csv names no image for them, or a file outside this folder: {', '.join(left)}.")
    if os.environ.get("GROUNDED_DEV") and split.exists():
        dev = set(json.loads(split.read_text(encoding="utf-8"))["dev"])
        with open(folder / "key.csv", newline="", encoding="utf-8-sig") as f:
            who = {r["image_id"]: {f"pred_{k}": v for k, v in r.items()} for r in csv.DictReader(f)}
        notes.append("Our own view (GROUNDED_DEV): only the dev images, without the corrected mask.")
        cases = [{"id": c["id"], "image": c["image"], "masks": [(who[c["id"]][s], m) for s, m in c["masks"] if who[c["id"]][s] != "proofread"]} for c in cases if c["id"] in dev]
    return {"cases": cases, "guess": "lamella", "ours": bool(cases) and all(re.fullmatch(r"img_\d{4}", c["id"]) for c in cases), "notes": notes}


def volume_set(folder):
    """The organisers' vesicle and placenta sets: image/<id>.tif and segmentations/<id>_pred_<number>.tif."""
    masks = {}
    for f in pictures(folder / "segmentations"):
        m = re.fullmatch(r"(.+)_pred_(\w+)", f.stem)
        if m:
            masks.setdefault(m[1], []).append((f"pred_{m[2]}", f))
    cases = [{"id": f.stem, "image": f, "masks": masks.get(f.stem, [])} for f in pictures(folder / "image")]
    first = cases[0]["id"] if cases else ""
    ours = bool(cases) and all(re.fullmatch(r"CryoET\d{3}|WL\d{3}", c["id"]) for c in cases)  # a lab may use the same folders
    return {"cases": cases, "ours": ours, "guess": "vesicle" if first.startswith("CryoET") else "placenta" if first.startswith("WL") else None, "notes": []}


_stamps, _reading = {}, threading.Lock()  # tifffile reports damage to a log that all threads share, so one at a time


def identity(f):
    """Changes when a file is replaced or written to, even if it holds the same again."""
    try:
        s = os.stat(f)
        return short(str(f), 16), s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, *([changed(f)] if os.name == "nt" else [])
    except OSError:
        return None


def changed(f):
    """What st_ctime is elsewhere. On Windows that is only when the file was made, and a copy that keeps its own date can land on an old
    file of the same size. Asks about the file without opening it, so it is in nobody's way."""
    import ctypes
    windows, info = ctypes.WinDLL("kernel32"), (ctypes.c_longlong * 5)()
    windows.CreateFileW.restype = ctypes.c_void_p
    file = ctypes.c_void_p(windows.CreateFileW(str(f), 0x80, 7, None, 3, 0x02000000, None))
    if file.value == ctypes.c_void_p(-1).value:
        raise FileNotFoundError(f)
    windows.GetFileInformationByHandleEx(file, 0, info, 40)  # when it was made, read, written and changed, in 100 ns since 1601
    windows.CloseHandle(file)
    return info[3] * 100 - 11_644_473_600 * 10 ** 9


def digest(a):
    """What is in a picture, as a short word. The same pixels give the same word, also in another file, with other compression, or as
    another type of number."""
    out = hashlib.sha1(repr([n for n in a.shape if n > 1]).encode())
    for p in [a] if a.ndim < 3 else a:
        if p.dtype != np.uint8:
            with np.errstate(invalid="ignore"):
                small = p.astype(np.uint8) if p.dtype.kind in "uifb" else None
            p = small if small is not None and (small == p).all() else p
        out.update(np.ascontiguousarray(p))
    return out.hexdigest()[:12]


def as_file(path, bytes):
    """Is this too much to unpack only to know what it is? Then the file itself is compared, not its pixels. A small file can claim an enormous size."""
    return bytes > 4e9 or bytes > 256e6 and bytes > 1000 * os.path.getsize(path)


def stamp(f):
    """The digest of a file, worked out once. For a file that is not read, or cannot be, it starts with "big" or "bad"."""
    key = identity(f)
    if key in _stamps:
        return _stamps[key]
    with _reading:
        try:
            how = "big" if as_file(f, np.prod(voxels(f), dtype=float)) else "bad"
            if how == "bad":
                try:
                    _stamps[key] = digest(_read(f, "It")[0])
                    return _stamps[key]
                except Problem:
                    pass
            with open(f, "rb") as h:
                _stamps[key] = how + hashlib.file_digest(h, "sha1").hexdigest()[:9]
        except OSError:
            return "badbadbadbad"
    return _stamps[key]


def load_stamps(f):
    """What was worked out when this folder was open before, so that it opens at once."""
    try:
        _stamps.update((tuple(k), v) for k, v in json.loads(f.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        pass


def save_stamps(files):
    return json.dumps([(k, _stamps[k]) for f in files if (k := identity(f)) in _stamps]).encode()


def known(f):
    return identity(f) in _stamps


def warm(files):
    """Work out many at once, as reading takes most of the time. Not the big ones, for the memory, and not those with a problem: here
    it is not clear which of them has it. stamp() does these later."""
    def one(f):
        key = identity(f)
        try:
            if key and key not in _stamps and key[2] < 64e6 and not as_file(f, np.prod(voxels(f), dtype=float)):
                _stamps[key] = digest(_read(f, "It")[0])
        except (Problem, OSError):
            pass
    with _reading, ThreadPoolExecutor(4) as pool:
        list(pool.map(one, files))


def files_of(case):
    return [case["image"], *(f for _, f in case["masks"])]


def short(x, n):
    return hashlib.sha1(json.dumps(x).encode()).hexdigest()[:n]


def fingerprint(case, tag, seen=None):
    """What a result or a decision is about: "p", image, masks, and the tag from kinds.py: the object, and what its numbers mean. Each mask has a part of its own, the content and then the source,
    so it can be told later whether a mask is one that a person has already turned down. seen: the digests of what was really read."""
    word = lambda f: (seen or {}).get(str(f)) or stamp(f)
    return f"p{word(case['image'])}-{'.'.join(word(f) + short(source, 6) for source, f in case['masks'])}-{short(tag, 4)}"


@functools.lru_cache(100_000)
def parts(files):
    """A fingerprint taken apart: (image, {source: content}). (None, {}) for one that an older version of this tool made."""
    if not re.fullmatch(r"p[0-9a-z]{12}-([0-9a-z]{18}(\.|(?=-)))*-[0-9a-f]{4}", files or ""):
        return None, {}
    image, masks, _ = files[1:].split("-")
    return image, {m[12:]: m[:12] for m in masks.split(".") if m}


def content(files, source):
    return parts(files)[1].get(short(source, 6))


_tiff = logging.getLogger("tifffile")  # it talks to us, not to the person's terminal
_tiff.propagate = False
_tiff.addHandler(logging.NullHandler())


class _Log(logging.Handler):
    """tifffile fills a damaged part with zeros and only logs it. For us a damaged file must never look like a good one."""
    def __init__(self):
        super().__init__(logging.ERROR)
        self.said = []

    def emit(self, record):
        self.said.append(record.getMessage())


def _fits(what, shape, like):
    if like and [n for n in shape if n > 1] != [n for n in like if n > 1]:
        raise Problem(f"{what} is {size(shape)} and the image is {size(like)}.")


def _tif(path, what, like):
    log = _Log()
    _tiff.addHandler(log)
    try:
        with tifffile.TiffFile(path) as t:
            s = t.series[0]
            if _tiff_colour(s):
                raise Problem(f"{what} is in colour or has several channels. The tool needs one grey image.")
            if s.is_multifile:  # a change in one of the others would not be noticed
                raise Problem(f"{what} is spread over several files. Save it as one.")
            if t.is_ome and s.dataoffset is None and any(p is None for p in s.pages):  # older versions of tifffile fill it with zeros and only warn
                raise ValueError("a part of it is in a file that is not here")
            shape, about = [n for n, a in zip(s.shape, s.axes) if a not in "SC"], t.pages[0].description
            _fits(what, shape, like)
            # A big volume is mapped, not loaded, so the system can drop what is not in use. "c" protects the file itself.
            a = tifffile.memmap(path, mode="c") if s.dataoffset and s.nbytes > 64e6 else s.asarray()
        if log.said:
            raise ValueError(log.said[0])
        return np.asarray(a).reshape(shape), about
    finally:
        _tiff.removeHandler(log)


def _mrc_header(path):
    """(type of number, shape, where the numbers start, size of a voxel in metres or None, order of the axes) of an MRC file."""
    with mrcfile.open(path, header_only=True) as f:
        h, n = f.header, f.voxel_size
        kind, shape, start = mrcfile.utils.data_dtype_from_header(h), tuple(map(int, mrcfile.utils.data_shape_from_header(h))), 1024 + int(h.nsymbt)
        axes, px = [int(h.maps), int(h.mapr), int(h.mapc)], [float(n.z), float(n.y), float(n.x)]
        # Older files of the program IMOD hold bytes without a sign, and say so in a place of their own. mrcfile does not look there
        stamp, flags = np.frombuffer(h.tobytes()[152:160], h.mode.dtype)
        if kind == np.int8 and stamp == 1146047817 and not flags & 1:
            kind = np.dtype(np.uint8)
    return kind, shape, start, dict(zip("zyx", (v * 1e-10 for v in px))) if min(px) > 0 and max(px) < 10 * min(px) else None, axes


def _mrc(path, what, like):
    """An MRC file, row by row as it is stored. Nothing is turned upside down: programs written in Python do not do that either."""
    kind, shape, start, px, axes = _mrc_header(path)
    if 0 in shape or path.stat().st_size != start + kind.itemsize * int(np.prod(shape, dtype=object)):  # shorter or longer than it says
        raise ValueError("its size does not fit its header")
    if kind.kind == "c":
        raise Problem(f"{what} holds complex numbers. The tool needs plain ones.")
    if sorted(axes) != [1, 2, 3] and any(axes):  # all 0 is what programs write that do not fill it in
        raise Problem(f"{what} has its axes in an order the tool does not know.")
    a = np.memmap(path, kind, "c", start, shape) if int(np.prod(shape, dtype=object)) * kind.itemsize > 64e6 else np.fromfile(path, kind, offset=start).reshape(shape)
    if any(axes) and axes != [3, 2, 1]:  # sections, rows and columns are not z, y and x
        if len(shape) > 3:
            raise Problem(f"{what} has its axes in an order the tool does not know.")
        a = a.reshape((1,) * (3 - len(shape)) + shape).transpose([axes.index(n) for n in (3, 2, 1)])
    _fits(what, a.shape, like)
    return a.astype(kind.newbyteorder("="), copy=False), json.dumps({"pixel_size": px}) if px else ""


def _tiff_colour(series):
    """In colour, or with several channels. Three colours are not three slices."""
    return any(n > 1 for a, n in zip(series.axes, series.shape) if a in "SC")


def _png_colour(mode, frames):
    return frames > 1 or mode not in ("1", "L", "I", "I;16", "I;16B")


def _png_header(path):
    with Image.open(path, formats=["PNG"]) as f:
        return f.size[::-1], f.mode, getattr(f, "n_frames", 1)


def _png(path, what, like):
    """A flat image or mask. A mask that stores colours in a list holds the numbers of that list, which are its classes."""
    shape, mode, frames = _png_header(path)
    if _png_colour(mode, frames) and not (frames == 1 and mode == "P" and what != "The image"):
        raise Problem(f"{what} is in colour or has several channels. The tool needs one grey image.")
    _fits(what, shape, like)
    data, at = path.read_bytes(), 8
    while at < len(data):  # each part of a PNG ends with a checksum. Pillow lets some damage pass without a word
        n = int.from_bytes(data[at:at + 4], "big")
        if zlib.crc32(data[at + 4:at + 8 + n]) != int.from_bytes(data[at + 8 + n:at + 12 + n], "big") or at + 12 + n > len(data):
            raise ValueError("a checksum is wrong")
        at += 12 + n
        if data[at - 8 - n:at - 4 - n] == b"IEND":
            break
    else:
        raise ValueError("its end is missing")
    with Image.open(path, formats=["PNG"]) as f:
        return np.array(f), ""


def _read(path, what, like=None, seen=None):
    """seen: a place to note what was read. like: the shape it must have. Checked first, as a small file can claim an enormous size."""
    try:
        a, about = (_mrc if path.suffix.lower() in MRC else _png if path.suffix.lower() in PNG else _tif)(path, what, like)
    except Problem:
        raise
    except MemoryError:
        raise Problem(f"{what} is too big for the memory of this computer.")
    except FileNotFoundError:
        raise Problem(f"{what} is missing.")
    except Exception as e:
        raise Problem(f"{what} could not be read. It may be damaged, or not a TIFF, MRC or PNG file.") from e
    a = np.asarray(a)  # a mapped file knows its own name, and the judge must not
    if a.ndim > 3 or a.ndim == 3 and a.shape[0] == 1:
        a = a.reshape([n for n in a.shape if n > 1])
    if a.ndim not in (2, 3) or 0 in a.shape:
        raise Problem(f"{what} has the shape {size(a.shape)}. The tool needs a flat image or one volume.")
    if seen is not None:
        seen[str(path)] = stamp(path) if as_file(path, a.nbytes) else digest(a)
    return a, about


def size(shape):
    return " x ".join(map(str, reversed(shape)))  # width first, as people say it


def voxels(path):
    """Number of pixels and bytes for each, without reading them. (0, 0) if the file cannot be opened: reading it says why."""
    shape, width = form(path)
    return int(np.prod(shape)) if shape else 0, width


def depth(path):
    """2 for a flat grey image and 3 for a volume, from the header alone. None for a picture in colour, or a file that cannot be opened: reading it says why."""
    try:
        path = pathlib.Path(path)
        if path.suffix.lower() in PNG:
            return None if _png_colour(*_png_header(path)[1:]) else 2
        if path.suffix.lower() not in MRC:
            with tifffile.TiffFile(path) as t:
                if _tiff_colour(t.series[0]):
                    return None
        return {2: 2, 3: 3}.get(sum(n > 1 for n in form(path)[0]))
    except Exception:
        return None


def form(path):
    """(shape, bytes for each pixel) as the file says it. ((), 0) if it cannot be opened."""
    try:
        path = pathlib.Path(path)
        if path.suffix.lower() in MRC:
            kind, shape, *_ = _mrc_header(path)
            return tuple(shape), kind.itemsize
        if path.suffix.lower() in PNG:
            shape, mode, _ = _png_header(path)
            return tuple(shape), 4 if mode == "I" else 2 if mode.startswith("I;") else 1
        with tifffile.TiffFile(path) as t:
            return tuple(t.series[0].shape), t.series[0].dtype.itemsize
    except Exception:
        return (), 0


def memory():
    try:
        if os.name == "nt":
            import ctypes
            about = (ctypes.c_ulonglong * 8)(64)  # its own size first, then all the memory there is
            return about[1] if ctypes.windll.kernel32.GlobalMemoryStatusEx(about) else None
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None


def image(path, seen=None):
    """(array, pixel size in nm for each axis or None)."""
    a, about = _read(path, "The image", None, seen)
    if a.dtype.kind not in "uif":
        raise Problem(f"The image holds {a.dtype} values. The tool needs plain numbers.")
    parts = [a] if a.ndim == 2 else a
    if a.dtype.kind == "f" and not all(np.isfinite(p).all() for p in parts):
        raise Problem("The image has missing values in it.")
    lo, hi = min(p.min() for p in parts), max(p.max() for p in parts)
    if lo == hi:
        raise Problem("The image is blank. Every pixel has the same value.")
    try:  # in metres. MRC files have it, and the lamella set writes it in the description
        px = json.loads(about)["pixel_size"]
        return a, tuple(px[k] * 1e9 for k in "zyx"[-a.ndim:])
    except Exception:
        return a, None


def translate(a, meaning, what):
    """A mask with the numbers of the lab, in ours. A number that nobody explained is refused, as it could be anything."""
    table, new = np.full(max(meaning) + 2, 255, np.uint8), np.empty(a.shape, np.uint8)
    table[list(meaning)] = list(meaning.values())
    for p, out in [(a, new)] if a.ndim == 2 else zip(a, new):
        np.take(table, np.minimum(p, len(table) - 1).astype(np.intp), out=out)
        if (odd := out == 255).any():
            raise Problem(f"{what} uses class number {int(p[odd][0])}, and nobody has said what that means.", "", "Open the folder again and say what each number means.")
    return new


def mask(path, source, shape, classes, seen=None, meaning=None):
    """Class numbers as uint8. With one class, any number above 0 means that class: many tools write 255, or number the objects.
    meaning: {number in the file: our class number}, if they are not ours (kinds.py)."""
    what = f"The mask from {source}"
    a, _ = _read(path, what, shape, seen)
    if a.shape != shape:
        raise Problem(f"{what} is {size(a.shape)} and the image is {size(shape)}.")
    if a.dtype.kind not in "uib" and not (a.dtype.kind == "f" and all(np.isfinite(p).all() and (p == np.floor(p)).all() for p in ([a] if a.ndim == 2 else a))):
        raise Problem(f"{what} does not hold whole class numbers. If it holds probabilities, turn them into classes first.")
    if a.min() < 0 or not meaning and len(classes) > 2 and a.max() >= len(classes):
        raise Problem(f"{what} uses class number {int(a.min() if a.min() < 0 else a.max())}. This kind of object has classes 0 to {len(classes) - 1}, unless you say what your numbers mean.")
    if meaning:
        a = translate(a, meaning, what)
    elif len(classes) == 2:
        a = (a > 0).astype(np.uint8)
    else:
        a = a.astype(np.uint8)
    if not a.any():
        raise Problem(f"{what} is empty. Nothing is marked in it.")
    return a
