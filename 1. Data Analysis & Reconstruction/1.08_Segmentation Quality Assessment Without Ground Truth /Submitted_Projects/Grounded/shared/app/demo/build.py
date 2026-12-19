# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["numpy", "tifffile", "imagecodecs", "mrcfile>=1.5", "pillow", "scipy", "scikit-image"]
# ///
"""Makes the public demo, a folder of plain files that any web host can serve: uv run shared/app/demo/build.py

It judges the images below with the real app and the real judge, then puts the app's page, its docs and the results together. demo.js
stands in for the tool. At the end it checks that nothing private is in there. Nothing is published. See README.md beside this file."""
import argparse, ast, csv, getpass, gzip, hashlib, io, json, os, pathlib, re, shutil, sys, urllib.request, zipfile
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
os.environ["GROUNDED_DEV"] = "1"  # the organisers' lamella folder as our tests see it: the three models, and only dev images
sys.path.insert(0, str(HERE.parent))
from mask_inbox import REPOSITORY, SHARED, judging, models, readers  # noqa: E402
from mask_inbox import judge as judges  # noqa: E402
from mask_inbox.results import Runner, Store  # noqa: E402
from mask_inbox.server import App  # noqa: E402

REPO = SHARED.parent
PUBLIC = True  # True as soon as strangers can open our repository. Then the first page and the docs say again how to install the tool
ADDRESS = "https://try-grounded.vercel.app"  # a link preview needs the whole address of its picture
NOT_PUBLIC = "The code will be public with our submission"  # until then
FIRST, UNCLEAR = ("img_0004", "img_0147"), "img_0022"  # these arrive first: one that is accepted, then a clear question. And one left out, as it would open the list with a question that a newcomer cannot see
SCENE = ("img_0013", "img_0057", "img_0074", "img_0078")  # one scene, as in the app's sample: with the mask of one model the tool always asks, and after an Accept the others come in one overview. The last step but one of the tour
# What is in the demo. The lamella images are those of the app's own sample page but one, here at full size. For each image: which masks came in (None:
# all of them). CryoET011 is one of the 6 of the 47 vesicle volumes that the judge does not accept, and the one whose first question is the clearest. Nothing the judge said was changed.
PICKS = {
    "lamella": {**{id: None for id in sorted((f.stem for f in (HERE.parent / "mask_inbox/sample/images").glob("*.tif") if f.stem != UNCLEAR), key=lambda id: (id not in FIRST, id))}, **{id: ["model_1"] for id in SCENE}},
    "vesicle": {"CryoET010": None, "CryoET011": None, "CryoET045": None},
    "placenta": {"WL001": None, "WL009": None},
}
DATA = {"lamella": "fibsem", "vesicle": "cryoet/CryoET_Synaptic_Vesicle", "placenta": "placenta/Hackathon"}
# As registered with the three records (api.datacite.org, read 16 Dec 2026)
CREDITS = {
    "lamella": {"text": "Images and masks by Casper Berger and Michele Darrow,", "where": "Zenodo 24786597", "url": "https://doi.org/10.5281/zenodo.24786597", "licence": "CC BY 4.0", "terms": "https://creativecommons.org/licenses/by/4.0/"},
    "vesicle": {"text": "Images and masks by Calina Glynn, Rebecca Csondor, Jake Smith, Avery Pennington, Michael Grange, Matthew Case, Ana Katsini and Dolapo Adebo,", "where": "Zenodo 24830753", "url": "https://doi.org/10.5281/zenodo.24830753", "licence": "CC0 1.0", "terms": "https://creativecommons.org/publicdomain/zero/1.0/"},
    "placenta": {"text": "Images and masks by Dolapo Adebo, Sam Kersley, Avery Pennington and Michele Darrow,", "where": "Zenodo 24831145", "url": "https://doi.org/10.5281/zenodo.24831145", "licence": "CC0 1.0", "terms": "https://creativecommons.org/publicdomain/zero/1.0/"},
}


MASKS = 20e6  # bytes. Masks of one kind that are larger together stay out of the demo. A free web host takes 100 MB for all of it

# Python for the browser: https://pyodide.org (MPL 2.0), and the two packages it does not have, from PyPI (both BSD). The digests of the rest are in its own list
PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/"
RUNTIME = {"pyodide.mjs": "1bb8cc14f9405aaa7cd4e00c12edd0a8539de9cc026618d6ee5a9663f367dc70", "pyodide.asm.mjs": "22514b8be6980e28a02c8b1d6387ce8dfe666fc4edf8d547cff5dce29ff4d972", "pyodide.asm.wasm": "e14d49ceca9b4a0e274ea918f3a898de2d3880b6e5573a6cfe1a2267ecc70329", "python_stdlib.zip": "2bd3394a145bfbbe5bbc9d9d6ab9136abbb986c6fef6c142b3a2962227aa5c28", "pyodide-lock.json": "5dc2fc119108bc148c7457dc86e7675b5c87e1cafd420b9c34c1eaef7b36c010"}
PURE = {"https://files.pythonhosted.org/packages/38/c5/fbf5566b31a24cda6c28bf8c9f6daf27f55db9d3b8dfb1877ad06df58861/tifffile-2026.12.12-py3-none-any.whl": "3330e1fcafb4ac7f00f0519195fde10943bd2f35615b6ef3985a79e6ddbb5fb2", "https://files.pythonhosted.org/packages/6f/cb/3f4ee8233f30c7926f1ed4885ff32b79ec7ce3210370f43e1cb2b385bed6/mrcfile-1.5.4-py2.py3-none-any.whl": "195370a13db5ce19600499f9bdf90fd9888979bf39de19a17c19024436c6f4c2"}
# What the tool uses of the large packages, whole parts of them and not single files, so that a change in the judge does not break it soon. The rest is 14 MB
PARTS = {"numpy": None, "pillow": None, "lazy-loader": None, "packaging": None, "scipy": ("_lib", "_external", "linalg", "ndimage", "sparse", "spatial", "special"), "scikit-image": ("_shared", "measure", "morphology", "util", "_vendored")}


def folder(kind, work):
    """A folder that holds only our picks, as links. For the lamellae the app's reader of the organisers' folder chooses: dev images only, and never the mask a person corrected."""
    data, to, picks = REPO / "data" / DATA[kind], work / kind / "input", PICKS[kind]
    shutil.rmtree(to, ignore_errors=True)
    to.mkdir(parents=True)
    if kind == "lamella":
        for c in readers.scan(data)["cases"]:
            if c["id"] in picks:
                for part, f in (("images", c["image"]), *((f"masks/{s}", f) for s, f in c["masks"] if s in (picks[c["id"]] or ("model_1", "model_2", "model_3")))):
                    (to / part).mkdir(parents=True, exist_ok=True)
                    (to / part / f"{c['id']}.tif").symlink_to(f.resolve())
        for id, sources in picks.items():  # else the reader gave other images or other names than those of the models, and nothing here may go on
            got = sorted(f.parent.name for f in to.glob(f"masks/*/{id}.tif"))
            assert got == (sources or ["model_1", "model_2", "model_3"]), f"{id} came with the masks {got}"
    else:
        for part in ("image", "segmentations"):
            (to / part).mkdir()
            for f in sorted((data / part).iterdir()):
                id, _, number = f.stem.partition("_pred_")
                if id in picks and (not number or picks[id] is None or int(number) in picks[id]):
                    (to / part / f.name).symlink_to(f.resolve())
    return to


def judged(kind, work, judge):
    to = work / kind / "results"
    # A run keeps what the same judge has judged. Here that is not enough: the sentences and the places come from judging.py
    made, now = work / kind / "made-with", hashlib.sha1(pathlib.Path(judging.__file__).read_bytes() + json.dumps(PICKS[kind]).encode()).hexdigest()
    if not made.exists() or made.read_text() != now:
        shutil.rmtree(to, ignore_errors=True)
    store = Store(to, create=True)
    runner = Runner(store, folder(kind, work), kind, judge, on_case=lambda c: print(f"  {c['id']}: {c['verdict']['balanced']}, {c['seconds']} s. {c['why']}", flush=True))
    runner.start().thread.join()
    ids = set(PICKS[kind])
    bad = [c["id"] for c in store.cases.values() if c["id"] in ids and c["status"] != "done"]
    assert store.run["status"] == "finished" and not bad and ids <= set(store.cases), f"{kind} was not judged: {store.run.get('error') or bad or ids - set(store.cases)}"
    made.write_text(now)
    return store.path


def closed(text):
    """A page of the docs while nobody can open our repository: no link or command that leads there."""
    ours = re.escape(REPOSITORY)
    def block(m):
        lines = m[2].splitlines(keepends=True)
        if m[1] == "prompt":  # a long text. Only the command in it changes
            return m[1].join(("```", "\n")) + "".join(f"  ({NOT_PUBLIC}.)\n" if REPOSITORY in x else x for x in lines) + "```"
        return f"**{NOT_PUBLIC}.**" if REPOSITORY in m[2] else m[0]
    text = re.sub(r"^```([^\n]*)\n(.*?)^```", block, text, flags=re.M | re.S)
    text = re.sub(rf"\[([^\]]+)\]\({ours}[^)]*\)", r"\1", text)
    return re.sub(rf"`[^`\n]*{ours}[^`\n]*`", lambda m: "`" + re.sub(rf'"?(?:git\+)?{ours}[^\s"`]*"?', "THE-TOOL", m[0][1:-1]) + "`", text)


def kept(c):
    """The files of one image in the results, and their names in the demo: some web hosts unpack a file that ends in .gz on the way. An answer about a volume does not correct it, so it has no marks."""
    return [("webp", "webp"), ("thumb.webp", "thumb.webp"), ("masks.gz", "masks.bin"), *([("marks.gz", "marks.bin")] if c["slices"] == 1 else [])]


def originals(out, kind, store, cases):
    """What the page Export needs beside the page's own files: the images and masks as they came, if they are small enough, and what the tool wrote about them."""
    found, deep = {c["id"]: c for c in readers.scan(store.run["folder"])["cases"]}, cases[0]["slices"] > 1
    heavy = sum(f.stat().st_size for c in cases for _, f in found[c["id"]]["masks"]) > MASKS
    files = []
    def add(path, f, left_out=False):
        url = None if left_out else f"demo/files/{kind}/{path}"
        if url:
            (out / url).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, out / url)
        files.append([path, url, 0 if left_out else f.stat().st_size])
    for c in cases:
        case = found[c["id"]]
        name = lambda f: f.name if deep else f"{c['id']}{f.suffix}"
        add(f"{'image' if deep else 'images'}/{name(case['image'])}", case["image"], deep)
        for source, f in case["masks"]:
            add(f"segmentations/{f.name}" if deep else f"masks/{source}/{name(f)}", f, heavy)
        for there, here in kept(c):
            if here == "thumb.webp":
                continue
            url = f"results/cases/{c['file']}.{here}"
            files.append([f"cases/{c['file']}.{there}", url, (out / url).stat().st_size])
    run = {k: v for k, v in store.run.items() if k != "folder"} | {"other_models": False}
    ids = {c["id"] for c in cases}
    (out / "demo/export").mkdir(exist_ok=True)
    (out / f"demo/export/{kind}.json").write_text(json.dumps({"run": run, "cases": [c for c in store.cases.values() if c["id"] in ids], "files": files}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return ["masks"] * heavy + ["images"] * deep


def site(out, results, picks=PICKS):
    """Put the demo together. results: {kind: results folder}. picks: which of their images, or None for all of them."""
    web = HERE.parent / "mask_inbox"
    for old in out.iterdir() if out.exists() else ():
        if old.name != ".vercel":  # the link to a project on the host stays
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    shutil.copytree(web / "web", out, dirs_exist_ok=True)
    shutil.copytree(web / "docs", out / "docs")
    for f in (out / "docs").glob("*.md"):
        text = judges.page(f.read_text(encoding="utf-8"))
        f.write_text(text if PUBLIC else closed(text), encoding="utf-8")
    (out / "demo").mkdir()
    (out / "results/cases").mkdir(parents=True)
    page = (out / "index.html").read_text(encoding="utf-8")
    for there, with_ in (('<link rel="stylesheet" href="style.css">', '<link rel="stylesheet" href="style.css">\n<link rel="stylesheet" href="demo/demo.css">\n<meta name="description" content="Find the bad masks without the right answer. Try the tool on real microscope images, in the browser.">\n<meta property="og:title" content="Grounded">\n<meta property="og:description" content="Find the bad masks without the right answer. Try it in the browser.">\n<meta property="og:image" content="' + ADDRESS + '/demo/preview.png">\n<meta name="twitter:card" content="summary_large_image">'),
                         ('<script src="app.js">', ("" if PUBLIC else f"<script>window.NOT_PUBLIC = '{NOT_PUBLIC}'</script>\n") + '<script src="demo/own.js"></script>\n<script src="demo/demo.js"></script>\n<script src="app.js">')):
        assert page.count(there) == 1, f"index.html changed: {there} is not in it once"
        page = page.replace(there, with_)
    (out / "index.html").write_text(page, encoding="utf-8")
    for f in ("demo.js", "demo.css", "own.js", "inside.mjs", "preview.png"):
        shutil.copy(HERE / f, out / "demo" / f)
    if not PUBLIC:
        for f in [*out.glob("*.js"), *out.glob("*.css"), *(out / "docs").glob("*.js")]:  # in comments only
            f.write_text(re.sub(r"workspaces/[\w./-]*\w", "our notes", f.read_text(encoding="utf-8")), encoding="utf-8")
    counts, seen = {}, set()
    for kind, store in results.items():
        app = App(sample=False)
        app.show(store)
        state = app.state(0, "")
        cases = {c["id"]: c for c in state.pop("cases")}
        cases = [cases[id] for id in (picks[kind] if picks else cases)]  # they arrive in this order
        for c in cases:
            c.pop("said", None)
        state["run"].update(folder="", results="", notes=[], warning=None, error=None, serves=False, lab=None, approved=None, queue=None, why="", series=None, drop=None, other_models=False)  # the last: these are the organisers' masks, on which the judge was measured. The approved masks are big files, and not in the demo
        counts[kind] = len(cases)
        for c in cases:
            assert c["file"] not in seen, f"two kinds have an image called {c['file']}"
            seen.add(c["file"])
            for ending, to in kept(c):
                shutil.copy(store / f"cases/{c['file']}.{ending}", out / f"results/cases/{c['file']}.{to}")
        shutil.copy(store / f"cases/{cases[0]['file']}.thumb.webp", out / f"demo/{kind}.webp")
        lines = app.store.table("scores").splitlines(keepends=True)  # one line for each mask. No image here has a name with a line break in it
        ids = {c["id"] for c in cases}
        scored = "".join([lines[0], *(r for r in lines[1:] if next(csv.reader([r]))[0] in ids)])
        app.store.scenes.look(cases, 60)
        like = {c["id"]: some for c in cases if (some := app.store.scenes.like(c, cases))}
        about = models.report(app.store)  # "Where your models go wrong", and its list
        if about.get("models"):
            (out / "results/correct-first.csv").write_text(app.store.csv(models.table(app.store)), encoding="utf-8-sig", newline="")
        (out / f"demo/{kind}.json").write_text(json.dumps({"state": state, "cases": cases, "scores": scored, "models": about, "like": like, "without": originals(out, kind, app.store, cases), "credits": CREDITS}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for kind in results:
        f = out / f"demo/{kind}.json"
        data = {"counts": counts, **json.loads(f.read_text(encoding="utf-8"))}
        f.write_text(json.dumps({"build": hashlib.sha1(json.dumps(data["cases"]).encode()).hexdigest()[:12], **data}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def fetch(url, digest, to):
    f = to / url.rpartition("/")[2]
    if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
        to.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"{url} is not the file we expect.")
        f.write_bytes(data)
    return f


def bare(code):
    """Python without its comments, which name us and folders of our repository. What it does stays the same."""
    tree = ast.parse(code)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(n, clean=False) is not None:
            n.body = n.body[1:] or [ast.Pass()]
    code = ast.unparse(tree) + "\n"
    return code if PUBLIC else code.replace(REPOSITORY, "")


def tool(to):
    app = HERE.parent / "mask_inbox"
    with zipfile.ZipFile(to, "w", zipfile.ZIP_DEFLATED) as z:
        for f in [*app.glob("*.py"), *(f for f in (app / "judge").rglob("*") if f.suffix in (".py", ".json")), app / "web/colours.js", app.parent / "pyproject.toml"]:  # the last one says which version it is
            text = f.read_text(encoding="utf-8")
            if f.name == "card.json":
                text = json.dumps({k: v for k, v in json.loads(text).items() if k not in ("from", "commit")})
            z.writestr(f.relative_to(app.parent).as_posix(), bare(text) if f.suffix == ".py" else text)
        z.writestr("mask_inbox/judgement.py", bare((SHARED / "interface/judgement.py").read_text(encoding="utf-8")))
        z.writestr("inside.py", bare((HERE / "inside.py").read_text(encoding="utf-8")))
        z.writestr("versions.json", json.dumps({name: judging.load_judge(name)[1]["version"] for name in judges.names()}))


def inside(out, work):
    """The tool for the browser: Python, the packages without what we do not use, and our own code."""
    to = out / "demo/inside"
    to.mkdir()
    for name, digest in RUNTIME.items():
        shutil.copy(fetch(PYODIDE + name, digest, work), to / name)
    known = json.loads((to / "pyodide-lock.json").read_text())["packages"]
    wheels = [(fetch(PYODIDE + known[n]["file_name"], known[n]["sha256"], work), parts) for n, parts in PARTS.items()] + [(fetch(u, d, work), None) for u, d in PURE.items()]
    with zipfile.ZipFile(to / "packages.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for wheel, parts in wheels:
            with zipfile.ZipFile(wheel) as w:
                for name in w.namelist():
                    first, _, rest = name.partition("/")
                    if parts and "/" in rest and "." not in first and rest.partition("/")[0] not in parts or "/tests/" in name or name.endswith((".pxd", ".pyx", ".h", "/")) or name.endswith(".pyi") and first != "skimage":
                        continue
                    z.writestr(zipfile.ZipInfo(name), w.read(name), zipfile.ZIP_DEFLATED)
    tool(to / "tool.zip")
    (to / "sizes.json").write_text(json.dumps({f.name: f.stat().st_size for f in sorted(to.iterdir())}))


def check(out, dev=frozenset(json.loads((SHARED / "splits/lamella_split.json").read_text())["dev"])):
    """Nothing private, none of the images kept for the final check, and no mask that a person corrected. Raises if there is."""
    every = [f for f in out.rglob("*") if ".vercel" not in f.relative_to(out).parts]
    texts = {f: f.read_text(encoding="utf-8") for f in every if f.name not in RUNTIME and f.suffix in (".html", ".js", ".mjs", ".css", ".json", ".md", ".txt", ".csv", ".svg")}  # those of Pyodide are known by their digest
    if (zipped := out / "demo/inside/tool.zip").exists():
        with zipfile.ZipFile(zipped) as z:
            texts |= {f"tool.zip, {n}": z.read(n).decode() for n in z.namelist()}
    if not PUBLIC:
        for f, text in texts.items():
            if m := re.search(rf"(?i){re.escape(REPOSITORY.partition('//')[2].rpartition('/')[0])}|workspaces/|\b(?:yoel|fred|giorgia)\b|\bwill's\b", text):
                raise SystemExit(f"NOT READY: {m[0]!r} is in {f}, and our repository is not public yet.")
    import tifffile
    for f in every:
        if f.suffix in readers.TIFF:
            with tifffile.TiffFile(f) as t:
                texts[f] = "\n".join(str(tag.value) for tag in t.pages[0].tags if isinstance(tag.value, (str, bytes)))
    private = {"a path of this computer": re.escape(str(pathlib.Path.home())) + r"|/(?:Users|home|private/tmp|var/folders)/\w|[A-Z]:\\\\?Users\\\\?\w", "the name of this account": rf"(?i)\b{re.escape(getpass.getuser())}\b", "an email address": r"(?!git@github\.com)\b[\w.+-]+@[\w-]+\.(?!example\b)[a-z]{2,}",
               "a secret": r"\b(?:sk-|ghp_|github_pat_|xox[bap]-|AKIA)[\w-]{10,}", "the record we may not use": "21804785"}
    names = "\n".join(str(f.relative_to(out)) for f in every)
    for f, text in [*texts.items(), ("a file name", names)]:
        for what, pattern in private.items():
            if m := re.search(pattern, text):
                raise SystemExit(f"NOT READY: {what} is in {f}: {text[max(0, m.start() - 40):m.end() + 40]!r}")
        if dev is not None and (bad := set(re.findall(r"img_\d{4}", text)) - dev):
            raise SystemExit(f"NOT READY: {', '.join(sorted(bad))} in {f} {'is' if len(bad) == 1 else 'are'} not among the dev images.")
    known = {".mjs", ".wasm", ".zip", ".csv", ".html", ".js", ".css", ".json", ".md", ".webp", ".svg", ".png", ".bin", ".woff2", ".txt", ".tif", ".tiff"}
    if odd := [str(f.relative_to(out)) for f in every if f.is_file() and f.suffix not in known or f.is_symlink()]:
        raise SystemExit(f"NOT READY: files that nobody expected: {odd}")
    data = {k: json.loads((out / f"demo/{k}.json").read_text(encoding="utf-8")) for k in PICKS if (out / f"demo/{k}.json").exists()}
    files = {f"{c['file']}.{e}" for d in data.values() for c in d["cases"] for _, e in kept(c)}
    if files != {f.name for f in (out / "results/cases").iterdir()}:
        raise SystemExit("NOT READY: results/cases holds other files than the images of the demo.")
    for kind, d in data.items():
        for c in d["cases"]:
            for m in c["masks"]:
                if not re.fullmatch(r"model_[123]" if kind == "lamella" else r"pred_\w+", m["source"] or ""):
                    raise SystemExit(f"NOT READY: {c['id']} has a mask from {m['source']!r}, which is not one of the models.")
    listed = {url for k in data for _, url, _ in json.loads((out / f"demo/export/{k}.json").read_text(encoding="utf-8"))["files"] if url}
    came = {f.relative_to(out).as_posix() for f in every if f.is_file() and "demo/files/" in f.as_posix()}
    if strange := sorted(came ^ {url for url in listed if url.startswith("demo/files/")}) or [f for f in came if not re.fullmatch(r"demo/files/\w+/(images/[\w-]+|masks/model_\d/[\w-]+|segmentations/\w+_pred_\w+)\.tiff?", f)]:
        raise SystemExit(f"NOT READY: demo/files holds {strange[0]}, or should.")
    return data


def check_corrected(data, out):
    """The same from the pixels: no mask in the demo is the one a person corrected. Only this check opens those, and it keeps nothing of them."""
    import tifffile
    at = REPO / "data/fibsem"
    who = {r["image_id"]: r for r in csv.DictReader(open(at / "key.csv", newline=""))}
    where = {r["image_id"]: r for r in csv.DictReader(open(at / "data.csv", newline=""))}
    for c in [c for k in ("lamella",) if k in data for c in data[k]["cases"]]:
        slot = next(s for s in "ABCD" if who[c["id"]][s] == "proofread")
        W, H = c["size"]
        theirs = judging.shrink(np.atleast_3d(tifffile.imread(at / where[c["id"]][f"label_{slot}"])).transpose(2, 0, 1), 1, c["step"][0], "most")[0]
        ours = np.frombuffer(gzip.decompress((out / f"results/cases/{c['file']}.masks.bin").read_bytes()), "<u2").reshape(-1, H, W) & 15
        whole = readers.stamp(at / where[c["id"]][f"label_{slot}"])
        if any((m == theirs).all() for m in ours) or any(readers.stamp(f) == whole for f in (out / "demo/files").glob(f"*/masks/*/{c['id']}.*")):
            raise SystemExit(f"NOT READY: a mask of {c['id']} is the same as the one a person corrected. Choose another image.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=pathlib.Path, default=REPO / "data/_work/demo-site", help="the folder to make. What is in it is replaced")
    ap.add_argument("--judge", default="built-in", metavar="FILE.py:FUNCTION", help="another judge than the one that comes with the tool")
    ap.add_argument("--work", type=pathlib.Path, default=REPO / "data/_work/demo", help="where the results are kept, so a second build only judges what changed")
    args = ap.parse_args()
    if args.out.exists() and not (args.out / "demo/demo.js").exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} holds something else. Choose another folder with --out.")
    results = {}
    for kind in [k for k in PICKS if PICKS[k]]:
        print(f"Judging {kind}", flush=True)
        results[kind] = judged(kind, args.work, args.judge)
    site(args.out, results)
    inside(args.out, args.work / "pyodide")
    data = check(args.out)
    check_corrected(data, args.out)
    size = lambda fs: sum(f.stat().st_size for f in fs) / 1e6
    every = [f for f in args.out.rglob("*") if f.is_file()]
    for kind, d in data.items():
        first = [f for f in args.out.iterdir() if f.is_file() and f.suffix != ".txt"] + [args.out / f"demo/{x}" for x in ("demo.js", "demo.css", f"{kind}.json", *(f"{k}.webp" for k in data))] + [args.out / f"results/cases/{c['file']}.thumb.webp" for c in d["cases"]]
        print(f"{kind}: {len(d['cases'])} images, " + ", ".join(f"{sum(c['verdict']['balanced'] == v for c in d['cases'])} {v}" for v in ("accept", "review", "reject")) + f". First load {size(first):.1f} MB")
    print(f"All checks passed. {len(every)} files, {size(every):.0f} MB, of which {size(f for f in every if 'inside' in f.parts):.0f} for an own folder and {size(f for f in every if 'files' in f.parts):.0f} for exports. In {args.out}\nLook at it: python3 -m http.server -d {args.out} 8344")


if __name__ == "__main__":
    main()
