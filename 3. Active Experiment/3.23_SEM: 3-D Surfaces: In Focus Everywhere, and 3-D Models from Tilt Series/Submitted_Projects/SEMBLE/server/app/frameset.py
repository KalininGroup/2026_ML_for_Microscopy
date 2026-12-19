"""Find and read the metadata of a frame set, whatever its file is called.

The metadata file is recognised by what it holds, not by its name or place in the zip. Three layouts are known:

  frame list   one JSON with "frames": [...]. The format of INTERFACES.md (meta.json) and the challenge export
               (info.json: no kind, no frames[].file, image_px, images named "<index>_...png").
  capture      one JSON with "views": [{"dir", "tilt_deg", "rot_deg", "wd_mm": [...]}, ...] and the images in
               views/<dir>/frames/ (or frames_A/, frames_B/, ... for a segmented detector). Petar's S3 packages
               (capture.json).
  views only   no such file, but one JSON per view folder with "wd_mm": [...]. A capture without its capture.json.

resolve() returns one dict in the INTERFACES.md format, whatever came in: "kind", "frames" (each with "file",
"wd_mm", "tilt_deg", "rot_deg"), "image_size", "pixel_nm", "pixel_um". File names are relative to the root of the
zip. Two extra keys: "meta_file" (the file that was used) and, for segmented detectors, frames[]["files"] (one
image per segment; the loader averages them).

Every FrameSetError message is written for the person who uploaded the zip: what is wrong, where, and what to do.
"""
from __future__ import annotations

import json
import math
import re

KINDS = {"s2": "focus_stack", "s3": "tilt_series"}
TABS = {v: k.upper() for k, v in KINDS.items()}
WORDS = {"focus_stack": "focus stack", "tilt_series": "tilt series"}
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp")
MAX_JSON_BYTES = 5 * 1024 * 1024
MAX_JSON_FILES = 400
FILE_KEYS = ("file", "filename", "path", "image", "png", "name")
EXAMPLE = '{"frames": [{"file": "frames/000.png", "wd_mm": 5.0}, ...]}'


class FrameSetError(ValueError):
    """A problem with the uploaded frame set. The message is shown to the user as it is."""


# ---------------------------------------------------------------- small helpers

def _junk(name: str) -> bool:
    parts = name.split("/")
    return name.endswith("/") or parts[0] == "__MACOSX" or any(p.startswith(".") for p in parts if p not in (".", ".."))


def _dir(name: str) -> str:
    """Folder of a file, with the trailing slash ("" at the root)."""
    return name[:name.rfind("/") + 1]


def _base(name: str) -> str:
    return name[name.rfind("/") + 1:]


def _natural(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _is_image(name: str) -> bool:
    return name.lower().endswith(IMAGE_EXT)


def _num(v):
    """A finite number, also from a string like "5.82". None if it is not one."""
    if isinstance(v, bool):
        return None
    if isinstance(v, str):
        try:
            v = float(v.strip())
        except ValueError:
            return None
    if isinstance(v, (int, float)) and math.isfinite(v):
        return v
    return None


def _some(names, n=4) -> str:
    names = list(names)
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")


def _kind_of(doc: dict) -> str | None:
    """The kind a metadata file states, from "kind" or the task name ("S2-a", "S3-d"). None if it says neither."""
    kind = str(doc.get("kind") or "").strip().lower().replace(" ", "_").replace("-", "_")
    if kind in WORDS:
        return kind
    if kind in KINDS:
        return KINDS[kind]
    return KINDS.get(str(doc.get("task") or "").strip().lower()[:2])


def _top_fields(doc: dict, m: dict) -> None:
    """Fill in the INTERFACES.md names from the other spellings in use."""
    if "image_size" not in m:
        size = doc.get("image_px")
        if isinstance(doc.get("store"), str):   # SmartSEM store resolution, "1024 * 768"
            found = re.findall(r"\d+", doc["store"])
            size = size or ([int(found[0]), int(found[1])] if len(found) == 2 else None)
        if isinstance(size, list) and len(size) == 2 and all(isinstance(v, int) and v > 0 for v in size):
            m["image_size"] = size
    nm, um = _num(doc.get("pixel_nm")), _num(doc.get("pixel_um"))
    if nm is None and um is not None:
        m["pixel_nm"] = um * 1000.0
    if um is None and nm is not None:
        m["pixel_um"] = nm / 1000.0


# ---------------------------------------------------------------- frame list (meta.json, info.json)

def _find_file(value: str, base: str, files: set, lower: dict) -> str:
    """The zip entry a frame's file name points to. Accepts Windows separators, a leading ./ and a name relative to
    the metadata file or to the root of the zip. Returns the name as written when nothing matches."""
    v = value.strip().replace("\\", "/")
    while v.startswith("./"):
        v = v[2:]
    for cand in (base + v, v):
        if cand in files:
            return cand
    for cand in (base + v, v):
        if cand.lower() in lower:
            return lower[cand.lower()]
    tail = [f for f in files if f.startswith(base) and f.endswith("/" + _base(v))]
    return tail[0] if len(tail) == 1 else base + v


def _wd_mm(frame: dict, file: str | None):
    """Working distance of a frame in mm: from its entry (wd_mm, or wd_um, wd_m), else from a file name like
    "03_wd5.8229mm_h+9.01um.png". None if neither gives one."""
    for key, scale in (("wd_mm", 1.0), ("working_distance_mm", 1.0), ("wd", 1.0), ("wd_um", 1e-3), ("wd_m", 1e3)):
        if key in frame:
            v = _num(frame[key])
            return frame[key] if v is None else v * scale if scale != 1.0 else v
    if file:
        hit = re.search(r"wd[_-]?(\d+(?:\.\d+)?)\s*mm", _base(file), re.I)
        if hit:
            return float(hit.group(1))
    return None


def _pool(base: str, images: list, n: int) -> tuple[str, list]:
    """The folder that holds the frames when the metadata does not name them: frames/ next to the metadata file if
    it has images, else the folder (the metadata's own or one below) whose image count fits best."""
    pools = {}
    for f in images:
        if f.startswith(base):
            rel = f[len(base):]
            if rel.count("/") <= 1:
                pools.setdefault(_dir(rel), []).append(f)
    if not pools:
        return "", []
    for folder in pools:
        if folder.lower() == "frames/":
            return folder, pools[folder]
    folder = min(pools, key=lambda d: (len(pools[d]) < n, abs(len(pools[d]) - n), d))
    return folder, pools[folder]


def _match_unnamed(frames: list, base: str, images: list, src: str) -> dict:
    """Frames without a file name: match each to an image by its index ("03_....png", "003.png"), else by order when
    the folder holds exactly one image per frame. Returns {position in frames: file}."""
    todo = [i for i, f in enumerate(frames) if not f.get("file")]
    if not todo:
        return {}
    folder, pool = _pool(base, images, len(frames))
    where = f"'{base + folder}'" if base + folder else "the top folder of the zip"
    if not pool:
        raise FrameSetError(f"{src} lists {len(frames)} frames but the zip holds no images next to it. "
                            f"Put the frame images (PNG or JPEG) in a 'frames' folder beside {_base(src)}.")
    by_index, twice = {}, set()
    for f in pool:
        head = re.match(r"(\d+)(?!\d)", _base(f))
        if head:
            k = int(head.group(1))
            if k in by_index:
                twice.add(k)
            by_index[k] = f
    wanted = {}
    for i in todo:
        idx = frames[i].get("frame", frames[i].get("index", i))
        wanted[i] = idx if isinstance(idx, int) and not isinstance(idx, bool) else i
    if all(k in by_index and k not in twice for k in wanted.values()):
        return {i: by_index[k] for i, k in wanted.items()}
    if len(pool) == len(frames):
        ordered = sorted(pool, key=_natural)
        return {i: ordered[i] for i in todo}
    clash = f" Two images start with the number {min(twice)}." if twice & set(wanted.values()) else ""
    raise FrameSetError(
        f"{src} lists {len(frames)} frames without file names, and they cannot be matched to the {len(pool)} "
        f"image(s) in {where}.{clash} Give every frame a \"file\" entry, or name the images by frame number "
        f"(00_..., 01_..., one per frame).")


def _from_frames(doc: dict, src: str, files: set, lower: dict, images: list, want: str | None) -> dict:
    base = _dir(src)
    raw = doc["frames"]
    top_wd = doc.get("wd_mm") if isinstance(doc.get("wd_mm"), list) and len(doc["wd_mm"]) == len(raw) else None
    frames = []
    for i, f in enumerate(raw):
        if isinstance(f, str):
            f = {"file": f}
        if not isinstance(f, dict):
            raise FrameSetError(f"{src}: entry {i + 1} of \"frames\" is not an object. Each frame looks like "
                                f"{{\"file\": \"frames/000.png\", \"wd_mm\": 5.0}}.")
        f = dict(f)
        named = next((f[k] for k in FILE_KEYS if isinstance(f.get(k), str) and f[k].strip()), None)
        if named is not None:
            f["file"] = _find_file(named, base, files, lower)
        else:
            f.pop("file", None)
        frames.append(f)
    for i, file in _match_unnamed(frames, base, images, src).items():
        frames[i]["file"] = file
    for i, f in enumerate(frames):
        wd = _wd_mm(f, f.get("file"))
        if wd is None and top_wd:
            wd = _num(top_wd[i])
        if wd is not None:
            f["wd_mm"] = wd
        for long, short in (("tilt_deg", "tilt"), ("rot_deg", "rot")):
            if long not in f and _num(f.get(short)) is not None:
                f[long] = _num(f[short])
    m = {**doc, "frames": frames}
    kind = _kind_of(doc)
    if kind is None:   # the file does not say: several views mean a tilt series, else what the user chose
        views = {(_num(f.get("tilt_deg")) or 0.0, _num(f.get("rot_deg")) or 0.0) for f in frames}
        kind = "tilt_series" if len(views) > 1 else KINDS.get(want or "", "focus_stack")
    m["kind"] = kind
    _top_fields(doc, m)
    return m


# ---------------------------------------------------------------- capture (capture.json, or one JSON per view)

def _from_views(doc: dict, src: str, files: set, images: list, label: str) -> dict:
    base = _dir(src)
    frames = []
    for vi, v in enumerate(doc["views"]):
        if not isinstance(v, dict):
            raise FrameSetError(f"{label}: entry {vi + 1} of \"views\" is not an object.")
        name = next((v[k] for k in ("dir", "folder", "name") if isinstance(v.get(k), str) and v[k].strip()), None)
        if name is None:
            raise FrameSetError(f"{label}: view {vi + 1} has no \"dir\" (the name of its folder), so its images "
                                f"cannot be found.")
        name = name.strip().replace("\\", "/").strip("/")
        roots = [base] if name == "." else [base + "views/" + name + "/", base + name + "/"]
        root = next((r for r in roots if any(f.startswith(r) for f in images)), None)
        if root is None:
            raise FrameSetError(f"View '{name}' is listed in {label}, but the zip has no images in "
                                f"'{roots[0]}'. Zip the whole capture folder, with its views.")
        pools = {}
        for f in images:
            if f.startswith(root) and f[len(root):].count("/") <= 1:
                pools.setdefault(_dir(f[len(root):]), []).append(f)
        for p in pools.values():
            p.sort(key=_natural)
        segments = sorted(d for d in pools if re.fullmatch(r"frames[_-]\w+/", d, re.I))
        if "frames/" in pools:
            stacks, seg_names = [pools["frames/"]], None
        elif segments:
            stacks, seg_names = [pools[d] for d in segments], [d[7:-1] for d in segments]
        else:
            stacks, seg_names = [pools[min(pools)]], None
        wds = v.get("wd_mm", v.get("wd"))
        wds = wds if isinstance(wds, list) else [wds]
        counts = {len(s) for s in stacks}
        if counts != {len(wds)}:
            where = "each of " + ", ".join(segments) if seg_names else "its frames folder"
            raise FrameSetError(
                f"View '{name}': {label} gives {len(wds)} working distance(s), but {where} holds "
                f"{'/'.join(str(c) for c in sorted(counts))} image(s). One image per working distance is needed.")
        for j, wd in enumerate(wds):
            fr = {"file": stacks[0][j], "wd_mm": _num(wd) if _num(wd) is not None else wd,
                  "tilt_deg": _num(v.get("tilt_deg", v.get("tilt"))) or 0.0,
                  "rot_deg": _num(v.get("rot_deg", v.get("rot"))) or 0.0, "view": name}
            if seg_names:
                fr["files"], fr["segments"] = [s[j] for s in stacks], seg_names
            if isinstance(v.get("stage_mm"), list):
                fr["stage_mm"] = v["stage_mm"]
            frames.append(fr)
    m = {k: v for k, v in doc.items() if k != "views"}
    m["frames"] = frames
    m["n_views"] = len(doc["views"])
    m["kind"] = _kind_of(doc) or "tilt_series"
    _top_fields(doc, m)
    return m


# ---------------------------------------------------------------- finding the metadata

def resolve(names, read, want: str | None = None) -> dict:
    """The metadata of a frame set, in the INTERFACES.md format (see the module text).

    names: the files of the set, "/" separated, relative to its root; a dict gives their sizes in bytes.
    read:  read(name) -> bytes or str, the content of a JSON file.
    want:  "s2" or "s3", what the user chose. A set that holds several metadata files prefers the one of that kind,
           and a file that does not state its kind is read as that kind."""
    sizes = names if isinstance(names, dict) else {}
    listed = [n.replace("\\", "/") for n in names]
    files = {n for n in listed if not _junk(n)}
    lower = {n.lower(): n for n in files}
    images = sorted((n for n in files if _is_image(n)), key=_natural)
    jsons = sorted((n for n in files if n.lower().endswith(".json") and sizes.get(n, 0) <= MAX_JSON_BYTES),
                   key=lambda n: (n.count("/"), _base(n).lower() != "meta.json", _natural(n)))[:MAX_JSON_FILES]
    if not files:
        raise FrameSetError("The zip is empty.")

    docs, broken = {}, {}
    for n in jsons:
        try:
            text = read(n)
            docs[n] = json.loads(text.decode("utf-8-sig") if isinstance(text, bytes) else text)
        except json.JSONDecodeError as e:
            broken[n] = f"not valid JSON (line {e.lineno}, column {e.colno}: {e.msg})"
        except UnicodeDecodeError:
            broken[n] = "not a text file"
        except (KeyError, OSError):
            continue
    for n, d in list(docs.items()):
        if isinstance(d, list) and d and all(isinstance(x, dict) for x in d):
            docs[n] = {"frames": d}   # a bare list of frames

    def role(d):
        if not isinstance(d, dict):
            return None
        if isinstance(d.get("frames"), list) and d["frames"]:
            return "frames"
        if isinstance(d.get("views"), list) and d["views"]:
            return "views"
        if isinstance(d.get("wd_mm"), list) and d["wd_mm"] and all(_num(x) is not None for x in d["wd_mm"]):
            return "view"
        return None

    roles = {n: role(d) for n, d in docs.items()}
    cands = [n for n in jsons if roles.get(n) in ("frames", "views")]
    wanted = KINDS.get(want or "")
    cands.sort(key=lambda n: _kind_of(docs[n]) not in (None, wanted) if wanted else False)   # stable: order kept

    first_error = None
    for n in cands:
        try:
            if roles[n] == "frames":
                m = _from_frames(docs[n], n, files, lower, images, want)
            else:
                m = _from_views(docs[n], n, files, images, n)
        except FrameSetError as e:
            first_error = first_error or e
            continue
        m["meta_file"] = n
        return m
    if first_error:
        raise first_error

    views = [n for n in jsons if roles.get(n) == "view"]
    if views:   # a capture folder without its capture.json: one metadata file per view
        common = _dir(views[0])
        while not all(v.startswith(common) for v in views):
            common = _dir(common[:-1])
        doc = {"views": [{**docs[n], "dir": _dir(n)[len(common):].rstrip("/") or "."} for n in views]}
        label = views[0] if len(views) == 1 else f"the {len(views)} per-view files (such as {views[0]})"
        m = _from_views(doc, common + "x.json", files, images, label)
        m["meta_file"] = views[0] if len(views) == 1 else f"{common}*/{_base(views[0])} ({len(views)} files)"
        return m

    # Nothing usable: say what was found.
    if broken and not any(roles.values()):
        n, why = next(iter(broken.items()))
        raise FrameSetError(f"{n} is {why}. Fix the file and zip the set again.")
    looked = [n for n in jsons if n in docs]
    if looked:
        empty = next((n for n in looked if isinstance(docs[n], dict) and docs[n].get("frames") == []), None)
        if empty:
            raise FrameSetError(f"{empty} has an empty \"frames\" list. It must list every frame with its working "
                                f"distance, like {EXAMPLE}.")
        raise FrameSetError(
            f"No metadata file found. The zip has {len(looked)} JSON file(s) ({_some(looked)}), but none of them "
            f"lists the frames. The file can have any name; it needs a \"frames\" list like {EXAMPLE}.")
    if images:
        raise FrameSetError(
            f"The zip holds {len(images)} image(s) but no metadata file. Add one JSON file (any name, for example "
            f"meta.json) that lists the frames and their working distances, like {EXAMPLE}.")
    raise FrameSetError(
        f"This zip is not a frame set: it has no images and no metadata file (found {_some(sorted(files))}). "
        f"Zip the folder that holds the frames and their JSON file.")


def from_zip(zf, want: str | None = None) -> dict:
    return resolve({i.filename: i.file_size for i in zf.infolist() if not i.is_dir()}, zf.read, want)


def from_dir(root, want: str | None = None) -> dict:
    names = {p.relative_to(root).as_posix(): p.stat().st_size for p in root.rglob("*") if p.is_file()}
    return resolve(names, lambda n: (root / n).read_bytes(), want)


# ---------------------------------------------------------------- checking it against what a task needs

def top_view(frames: list) -> list:
    """The frames of the view nearest to zero tilt (ties: rotation 0 first). Same rule as reconstruction.s3."""
    views = {}
    for f in frames:
        key = (round(float(_num(f.get("tilt_deg")) or 0.0), 3), round(float(_num(f.get("rot_deg")) or 0.0), 3) % 360)
        views.setdefault(key, []).append(f)
    best = min(views, key=lambda k: (abs(k[0]), k[1]))
    return views[best]


def check(meta: dict, kind: str, names) -> None:
    """Raise FrameSetError if the set cannot be reconstructed as kind ("s2" or "s3"). names: the files present."""
    src = meta.get("meta_file", "the metadata file")
    files = {n.replace("\\", "/") for n in names}
    have, need = meta.get("kind"), KINDS[kind]
    if have != need:
        raise FrameSetError(
            f"{src} describes a {WORDS.get(have, have)} (task {meta.get('task') or TABS.get(have, '?')}), but the "
            f"{kind.upper()} tab needs a {WORDS[need]}. Choose the {TABS.get(have, 'other')} tab and upload it again.")
    frames = meta.get("frames")
    if not isinstance(frames, list) or not frames:
        raise FrameSetError(f"{src} lists no frames.")
    wds = []
    for i, f in enumerate(frames):
        for name in f.get("files") or [f.get("file")]:
            if not isinstance(name, str) or not name:
                raise FrameSetError(f"{src}: frame {i + 1} has no image file. Give it a \"file\" entry.")
            if ":" in name or name.startswith("/") or ".." in name.split("/"):
                raise FrameSetError(f"{src}: frame {i + 1} points outside the zip ('{name}'). Use a path relative "
                                    f"to the metadata file, such as frames/{i:03d}.png.")
            if name not in files:
                near = sorted(n for n in files if _is_image(n))
                hint = f" The zip holds: {_some(near)}." if near else " The zip holds no images at all."
                raise FrameSetError(f"{src}: frame {i + 1} points to '{name}', which is not in the zip.{hint}")
            if not _is_image(name):
                raise FrameSetError(f"{src}: frame {i + 1} is '{name}'. Frames must be PNG or JPEG images.")
        wd = f.get("wd_mm")
        if type(wd) not in (int, float) or not math.isfinite(wd) or wd <= 0:
            what = "has no working distance" if wd is None else f"has the working distance {wd!r}"
            raise FrameSetError(f"{src}: frame {i + 1} ({_base(f['file'])}) {what}. Every frame needs a positive "
                                f"\"wd_mm\" in millimetres.")
        wds.append(wd)
    if kind == "s2":
        if len(frames) > 1 and len(set(wds)) < 2:
            raise FrameSetError(f"All {len(frames)} frames have the same working distance ({wds[0]} mm). A focus "
                                f"stack needs frames recorded at different working distances.")
    else:
        if _num(meta.get("pixel_um")) is None or _num(meta["pixel_um"]) <= 0:
            raise FrameSetError(f"{src} has no pixel size. The 3D model is scaled with it: add \"pixel_um\" (or "
                                f"\"pixel_nm\") to the file.")
        top = top_view(frames)
        t = f"tilt {top[0].get('tilt_deg', 0)} deg, rotation {top[0].get('rot_deg', 0)} deg"
        if len(top) < 3 or len({f["wd_mm"] for f in top}) < 3:
            raise FrameSetError(
                f"The view nearest to zero tilt ({t}) has {len({f['wd_mm'] for f in top})} focus position(s). The "
                f"3D method measures height from focus in that view and needs at least 3 frames at different "
                f"working distances. Record the top view with a focus stack (for example --n-focus 5).")


def public(meta: dict) -> dict:
    """What the client needs to show the set before the upload: everything but bulky extras."""
    return {k: v for k, v in meta.items() if k != "views"}
