"""What the page draws on an image, as files. Two folders, each made when somebody asks for it and not kept up to date:

    results/error-maps/             for software
        a.tif                       the error map in the size of the image. 0: no doubt. 130 to 255: doubt, and 255 is the worst
        a.csv.gz                    the same as a list: one line for each pixel in doubt, with its value from 0.5 to 1. For a volume one for each block
        places.csv                  one line for each place that the page shows
        error-maps.csv              which file is about which image and mask
    results/pictures/               to look at
        a.png                       the image with the mask in colour, and with the error map (pictures.py)
        pictures.csv

Each is about the accepted mask, or the one ranked first if none is accepted. With "all", each mask has its own in a folder for its model.
All of it is made from cases/*.masks.gz, so it is the same as on the page: the blocks of the page's small copy can be seen in it.
Of a mask whose map says nothing (blind, see judging.py) there is no error map: a file full of zeros would say that all is well."""
import csv, gzip, io, unicodedata
import numpy as np
import tifffile
from . import Problem, correct, readers
from .judging import insist, rank, swap_in

PLACES = "places.csv"


def packed(store, c):
    """(masks, slices, height, width), as the page has them. What is in the bits: judge_arrays() in judging.py."""
    W, H = c["size"]
    try:
        return np.frombuffer(gzip.decompress((store.path / "cases" / f"{c['file']}.masks.gz").read_bytes()), "<u2").reshape(len(c["masks"]), c["slices"], H, W)
    except (OSError, ValueError, EOFError):
        raise Problem(f"The results of {c['id']} cannot be read any more. Run the tool again on this folder.")


def drawn(all_, c, said, j):
    """Mask j as the page draws it: (its classes, with what the person corrected; how strongly it is doubted: 0, or 1 to 63). A place where the person
    has looked is not in doubt any more, and neither is what their answers corrected. The same as draw() and corrected() in app.js."""
    says, out = all_[j] & 15, all_[j] >> 10
    for key in said.get("flags", {}):
        m, i = map(int, key.split(":"))
        if m == j:
            out[(all_[j] >> 4 & 63) == i + 1] = 0
    for key, place, k in correct.fixes(c, said, j)[0]:
        m, i = key.split(":")
        if m == "s":
            W, H = c["size"]
            region = correct.inside([tuple(map(float, p.split())) for p in place["path"][1:-1].split("L")], W, H)[None]
        else:
            region = (all_[int(m)] >> 4 & 63) == int(i) + 1
        out[region], says[region] = 0, k
    return says, out


def value(level):
    """The doubt as a number: 0, or from 0.5 to 1."""
    return np.where(level, .5 + level / 126, 0)


def full(a, c):
    """At the size of the image."""
    (X, Y, Z), (f, fz) = c["raw"], c["step"]
    out = a.repeat(fz, 0)[:Z].repeat(f, 1)[:, :Y].repeat(f, 2)[:, :, :X]
    return out if Z > 1 else out[0]


def lines(level, c, source):
    """One line for each pixel in doubt. For a volume one for each block of the map, as it holds nothing finer, with its first pixel."""
    flat = c["slices"] == 1
    a, (f, fz) = full(level, c)[None] if flat else level, (1, 1) if flat else c["step"]
    z, y, x = np.nonzero(a)
    words = [f"{v:.2f}" for v in value(np.arange(64))]
    head = [c["id"], source, ""]
    buf = io.StringIO(); csv.writer(buf, lineterminator="").writerow([f"'{v}" if v[:1] in ("=", "+", "-", "@") else v for v in head]); start = buf.getvalue()
    rows = "".join(f"{start}{s},{p},{q},{words[v]}\n" for s, p, q, v in zip((z * fz + 1).tolist(), (y * f).tolist(), (x * f).tolist(), a[z, y, x].tolist()))
    return gzip.compress(f"case,source,slice,y,x,value\n{rows}".encode(), 5, mtime=0), len(z)


def places(store, c, said, j, level):
    """One row for each place of this mask where the person has not looked yet."""
    out, number = [], packed(store, c)[j] >> 4 & 63
    for p, f in enumerate(c["masks"][j]["flags"]):
        if f"{j}:{p}" in said.get("flags", {}):
            continue
        here, w = level[(number == p + 1) & (level > 0)], store.in_words(c, j, p, None)
        out.append([c["id"], j + 1, c["masks"][j]["source"], p + 1, w["slice"], *w["box"], f["size"] * c["step"][0] ** 2 * c["step"][1], round(float(value(here).mean()), 2) if here.size else "", w["mask_says"], w["others_say"]])
    return out


def listed(folder, table):
    """The rows of the table, without the ' that keeps a spreadsheet from running a name as a formula."""
    try:
        with open(folder / table, newline="", encoding="utf-8") as f:
            return [[v[1:] if v[:2] in ("'=", "'+", "'-", "'@") else v for v in r] for r in csv.reader(f)][1:]
    except OSError:
        return []


def write(store, which="best", what="error-maps", folder=None, cases=None):
    """Make them anew. Returns the folder and for how many masks there is something. Files that an earlier call made and that are not asked for now go away.
    folder, cases: for an export (exports.py), which has a folder of its own, and knows already what was decided about each case."""
    from . import pictures
    if cases is None:
        with store.lock:
            store.refresh()
            said, mode = store.said(), store.mode()
            cases = [(c, said.get(c["id"], {}), store.decision(c, said.get(c["id"], {}), mode)) for c in store.judged()]
    cases = [x for x in cases if x[0].get("masks") and x[0]["order"]]
    maps, folder, table = what == "error-maps", folder or store.path / what, f"{what}.csv"
    ends = (".tif", ".csv.gz") if maps else (".png",)
    head, rows, todo, taken = ["file", *(["pixels"] if maps else []), "case", "mask", "source", "rank"], [], [], set()
    for c, mine, (outcome, _, mask, *_) in cases:
        name = c["id"]
        if (flat := unicodedata.normalize("NFC", name).casefold()) in taken:  # on most disks A and a are one file
            name = f"{c['id']}-{readers.short(c['id'], 8)}"
        taken.add(flat)
        best = mask - 1 if outcome == "accept" and mask else c["order"][0]
        for file, j in [(name, best)] + ([(f"{m['source']}/{name}", j) for j, m in enumerate(c["masks"])] if which == "all" else []):
            if not (maps and c["masks"][j].get("blind")):
                rows.append([*(file + end for end in ends), c["id"], j + 1, c["masks"][j]["source"], rank(c, j)])
                todo.append((c, mine, j))
    files = lambda r: r[:len(ends)]
    with store.approved.hold(f".{what}.lock", 600):
        before = listed(folder, table)
        ours, wanted = {f for r in before for f in files(r)}, {f for r in rows for f in files(r)}
        strange = [f for r in rows for f in files(r) if f not in ours and (folder / f).exists()]
        if strange:
            raise Problem(f"{folder} holds {strange[0]}, which did not come from this tool. Move it away, and try again.")
        folder.mkdir(exist_ok=True)
        swap_in(folder / table, store.csv([head, *rows, *(r for r in before if r[0] not in wanted)]).encode())  # first, so that a file of ours is always known as ours
        for name in ours - wanted:
            insist((folder / name).unlink, True)
        last, all_, done, spots, listed_ = None, None, [], [], set()
        for row, (c, mine, j) in zip(rows, todo):
            if last != c["id"]:
                last, all_ = c["id"], packed(store, c)
            says, level = drawn(all_, c, mine, j)
            if maps:
                tiff = io.BytesIO()
                tifffile.imwrite(tiff, full(np.round(255 * value(level)).astype(np.uint8), c), compression="zlib", metadata=None)
                list_, n = lines(level, c, c["masks"][j]["source"])
                made, more = (tiff.getvalue(), list_), [n]
            else:
                made, more = (pictures.picture(store, c, j, says, level),), []
            now = store.cases.get(c["id"], {})
            if (now.get("files"), now.get("judge"), now.get("status")) != (c["files"], c["judge"], c["status"]):  # judged again meanwhile, so this may be about other files
                for f in files(row):
                    insist((folder / f).unlink, True)
                continue
            for f, data in zip(files(row), made):
                (folder / f).parent.mkdir(exist_ok=True)
                swap_in(folder / f, data)
            done.append(row + more)
            if maps and (c["id"], j) not in listed_:  # with "all" the best one is there twice as a file
                listed_.add((c["id"], j))
                spots += places(store, c, mine, j, level)
        if maps:
            swap_in(folder / PLACES, store.csv([["case", "mask", "source", "place", "slice", "x0", "y0", "x1", "y1", "size", "value", "mask_says", "others_say"], *spots]).encode())
        swap_in(folder / table, store.csv([head + (["lines"] if maps else []), *done]).encode())
    if not done and cases:
        raise Problem("There is no error map to save. With one or two masks for each image, the tool cannot say where they are wrong." if maps else "There is nothing to draw yet.")
    return folder, len(done)
