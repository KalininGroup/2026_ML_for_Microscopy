# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["numpy", "tifffile", "imagecodecs", "mrcfile>=1.5", "pillow", "scipy", "scikit-image"]
# ///
"""Checks the parts that can break: uv run shared/app/test_app.py   (about a minute, makes its own small images, needs no dataset. The last check needs uv, and a network the first time)"""
import collections, concurrent.futures, contextlib, csv, gzip, http.client, http.server, io, json, multiprocessing, os, pathlib, re, shutil, signal, socket, struct, subprocess, sys, tempfile, threading, time, tomllib, traceback, types, urllib.error, urllib.request, zipfile
import numpy as np
import tifffile
from PIL import Image
from mask_inbox import NAME, SHOWN, OBJECTS, PASSWORD, REPOSITORY, Problem, correct, judge as judges, judging, kinds, lab, readers, results
from mask_inbox.results import Runner, Store, add_lines, read_lines
from mask_inbox.server import App, listen, serve

HERE = pathlib.Path(__file__).resolve().parent
TMP = pathlib.Path(tempfile.mkdtemp(prefix="app-test-")) if __name__ == "__main__" else None  # not once more in every process of the judge
if TMP:
    os.environ["APPDATA" if os.name == "nt" else "XDG_CONFIG_HOME"] = str(TMP / "config")  # where the lab's address is kept. Not yours


def begin(args, **more):
    """Start the tool so that ctrl_c can reach it. On Windows that takes a terminal window of its own."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)  # a process can be born deaf to Ctrl-C, if the one that started it was
        more["creationflags"] = subprocess.CREATE_NEW_CONSOLE
    return subprocess.Popen(list(map(str, args)), stdout=subprocess.PIPE, text=True, **more)


def ctrl_c(p):
    """What a person does to stop it, for the judge's processes too. Returns what the tool still said."""
    if os.name != "nt":
        p.send_signal(signal.SIGINT)
    else:
        subprocess.run([sys.executable, "-c", f"import ctypes; k = ctypes.windll.kernel32; k.FreeConsole(); assert k.AttachConsole({p.pid}); k.SetConsoleCtrlHandler(None, True); assert k.GenerateConsoleCtrlEvent(0, 0)"], check=True)
    return p.communicate(timeout=30)[0]


def fails(act, *words):
    try:
        act()
    except Problem as e:
        assert all(w in str(e) for w in words), str(e)
        return str(e)
    raise AssertionError("this should not have worked")


def save(path, a):
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, a, compression="zlib")


def picture(seed=0, shape=(120, 160)):
    """A grey image with a slab in it, and its mask."""
    rng = np.random.default_rng(seed)
    m = np.zeros(shape, np.uint8)
    m[30:90, 40:120] = 2
    m[30:38, 40:120] = 1
    return (rng.normal(90, 8, shape) + m * 40).clip(0, 255).astype(np.uint8), m


def folder(name, n=3, sources=("model_1", "model_2", "model_3")):
    f = TMP / name
    for i in range(n):
        im, m = picture(i)
        save(f / f"images/c{i}.tif", im)
        for k, s in enumerate(sources):
            mine = m.copy()
            mine[40:60, 40 + 2 * k:40 + 14 * k] = 0
            save(f / f"masks/{s}/c{i}.tif", mine)
    return f


def go(f, results=None, object="lamella", **more):
    store = Store(results or f / "results", create=True)
    Runner(store, f, object, **more).start().thread.join()
    return store


def judge_file(name, body):
    p = TMP / "judges" / name / "j.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("import os, sys, numpy as np\ndef good(image, masks, object, spacing=None, q=.99, v='accept'):\n"
                 "    return {'masks': [{'rank_score': q, 'quality': q, 'map': None, 'pillars': {'image_fit': {'score': q, 'reason': 'x'}, 'physics': None, 'disagreement': None}} for m in masks],\n"
                 "            'verdict': dict.fromkeys(('cautious', 'balanced', 'lenient'), v), 'why': 'ok'}\n" + body)
    return f"{p}:judge"


def same(a, b):
    """Two results folders hold the same, apart from how long things took."""
    strip = lambda s: {i: {k: v for k, v in c.items() if k not in ("seconds", "at")} for i, c in Store(s).cases.items()}
    assert strip(a) == strip(b)
    for f in sorted((a / "cases").iterdir()):
        if f.suffix != ".json":
            assert f.read_bytes() == (b / "cases" / f.name).read_bytes(), f.name
    for t in ("scores.csv", "decisions.csv"):
        assert sorted((a / t).read_text().splitlines()) == sorted((b / t).read_text().splitlines())


def test_readers_and_failures():
    f = folder("awkward", 1)
    im, m = picture()
    save(f / "images/one & only (2).tif", im); save(f / "masks/model_1/one & only (2).tif", m)      # one mask, awkward name
    save(f / "images/no mask.tif", im)
    save(f / "images/shape.tif", im); save(f / "masks/model_1/shape.tif", m[:-1])
    save(f / "images/empty.tif", im); save(f / "masks/model_1/empty.tif", m * 0)
    save(f / "images/mixed.tif", im); save(f / "masks/model_1/mixed.tif", m); save(f / "masks/model_2/mixed.tif", m); (f / "masks/model_3/mixed.tif").write_bytes(b"not a tiff")
    save(f / "images/class.tif", im); save(f / "masks/model_1/class.tif", m * 9)
    save(f / "images/blank.tif", im * 0 + 7); save(f / "masks/model_1/blank.tif", m)
    save(f / "images/colour.tif", np.stack([im] * 3, -1)); save(f / "masks/model_1/colour.tif", m)
    (f / "images/corrupt.tif").write_bytes(b"II*\0garbage"); save(f / "masks/model_1/corrupt.tif", m)
    tifffile.imwrite(f / "images/cut.tif", im); cut = (f / "images/cut.tif").read_bytes(); (f / "images/cut.tif").write_bytes(cut[:len(cut) // 2]); save(f / "masks/model_1/cut.tif", m)
    (f / "images/._c0.tif").write_bytes(b"a file macOS leaves behind")
    save(f / "images/other.tiff", im); save(f / "masks/model_1/other.tif", m)                         # .tiff and .tif
    save(f / "masks/model_1/nobody.tif", m)
    save(f / "images/inf.tif", im); save(f / "masks/model_1/inf.tif", np.where(m, np.inf, 0).astype(np.float32))
    save(f / "images/complex.tif", im); tifffile.imwrite(f / "masks/model_1/complex.tif", m.astype(np.complex64))
    save(f / "images/minus.tif", im); save(f / "masks/model_1/minus.tif", m.astype(np.int8) - 1)
    save(f / "images/twin.tif", im); save(f / "images/TWIN2.tif", im); (f / "images/photo.jpg").write_bytes(b"x")
    save(f / "images/float.tif", im); save(f / "masks/model_1/float.tif", m.astype(np.float32))        # whole numbers written as 1.0 are fine
    s = go(f)
    c = s.cases
    assert "photo.jpg" in s.run["notes"][1], s.run["notes"]
    assert judging.file_name("CELL").lower() != judging.file_name("cell"), "two images would share a picture on a Mac"
    assert s.run["status"] == "finished" and len(c) == 18, (s.run, list(c))
    assert "nobody" in s.run["notes"][0]
    words = {"no mask": "no mask", "shape": "160 x 119", "empty": "empty", "class": "class number 18", "blank": "blank", "colour": "colour", "corrupt": "could not be read", "cut": "could not be read", "inf": "whole class", "complex": "whole class", "minus": "class number -1"}
    for id, word in words.items():
        assert c[id]["status"] == "failed" and word in c[id]["why"], (id, c[id]["why"])
    assert c["c0"]["status"] == c["other"]["status"] == "done" and len(c["c0"]["masks"]) == 3
    assert c["mixed"]["status"] == "done" and len(c["mixed"]["masks"]) == 2 and "model_3" in c["mixed"]["why"]
    for id in [*words, "mixed", "one & only (2)", "other", "float"]:  # a failure, a broken part or a single mask is never settled by the tool
        assert set(c[id]["verdict"].values()) == {"review"}, id
    table = {r["case"]: r for r in csv.DictReader(open(f / "results/decisions.csv"))}
    assert len(table) == 18 and all(table[id]["outcome"] == "review" and table[id]["placeholder_scores"] == "False" for id in words)
    assert not any(x["placeholder_scores"] for x in c.values())
    # a mask file is read back as it was drawn (size 160 x 120 is shown at full size)
    e = c["c0"]
    shown = np.frombuffer(gzip.decompress((f / f"results/cases/{e['file']}.masks.gz").read_bytes()), "<u2").reshape(3, 120, 160) & 15
    assert (shown[0] == tifffile.imread(f / "masks/model_1/c0.tif")).all()
    (TMP / "nothing").mkdir(); fails(lambda: readers.scan(TMP / "nothing"), "images, and masks")
    (TMP / "outer").mkdir(); shutil.move(folder("inner", 1), TMP / "outer/inner"); go(TMP / "outer"); assert len(readers.scan(TMP / "outer")["cases"]) == 1, "its own results folder got in the way"
    fails(lambda: readers.scan(TMP / "nowhere"), "no folder")


def test_binary_masks_and_volumes():
    f = TMP / "volume"
    rng = np.random.default_rng(0)
    zz, yy, xx = np.mgrid[:70, :300, :260]
    ball = ((zz - 35) ** 2 + (yy - 150) ** 2 + (xx - 100) ** 2 < 400)
    save(f / "images/v.tif", (rng.normal(0, 1, ball.shape) - ball).astype(np.float32))
    for k in range(3):
        save(f / f"masks/m{k}/v.tif", ((ball & (xx < 100) if not k else ball & (xx > 80 + k)) * 255).astype(np.uint8))  # 255, as many tools write it
    c = go(f, object="vesicle").cases["v"]
    assert c["status"] == "done" and c["slices"] == 35 and c["raw"] == [260, 300, 70] and c["step"] == [2, 2] and c["size"] == [130, 150], c
    p = c["masks"][0]["flags"][0]
    assert p["says"] == 0 and p["others"] == 1 and p["by"] == [0, 1, 1] and 14 <= p["z"] <= 21, p
    assert c["order"][0] != 0 and set(c["verdict"].values()) == {"accept"} and c["cuts"] is None, c["why"]
    assert len(json.dumps(c)) < 60_000
    # one mistake that runs through the whole volume, as in a placenta: the question is about the part where it is densest, or it points at nothing. The place is still all of it
    m = np.zeros((3, 20, 256, 256), np.uint8); m[0, :, ::16] = m[0, :, :, 8] = 1; m[0, 7, 150:190, 60:100] = 1; m[0, 3, 4:9, 200:215] = 1; whole, number = judging.places(m[0] > 0, m, 0, 60, (m[0] > 0).astype(float)); p = whole[0]
    assert p["size"] == (number == 1).sum() > .95 * m[0].sum() and p["z"] == 7 and max(p["box"][2] - p["box"][0], p["box"][3] - p["box"][1]) <= judging.WINDOW and p["box"][0] < 62 and p["box"][1] < 152 and p["box"][2] > 98 and p["box"][3] > 188, p
    assert "tangled" not in p  # lines, but few pieces. With fifty crumbs around it, it is called tangled
    m[0, 7, 100:148:4, 62:98:4] = 1; m[0, 6, 100:148:4, 62:98:4] = 1; m[0, 5:8, 100:148, 62] = 1; m[0, 5, 100:148:4, 62:98] = 1; p = judging.places(m[0] > 0, m, 0, 60, (m[0] > 0).astype(float))[0][-1]; assert p.get("tangled") is True and p["size"] > 80_000, p
    # three masks of a volume that overlap too little: the page finds the limit in the judge's sentence, and shows that and no score
    from mask_inbox.judge import v7 as j
    x = j.judge(np.zeros((20, 40, 40), np.float32), [np.roll(np.pad(np.ones((8, 16, 16), np.uint8), ((6, 6), (12, 12), (12, 12))), 6 * k, 2) for k in range(3)], "vesicle"); assert x["verdict"]["balanced"] == "review" and re.search(r"Below .* the tool asks you", x["why"]) and not j.cuts("vesicle", 3), x["why"]
    assert "/Below .* the tool asks you/" in (HERE / "mask_inbox/web/app.js").read_text(encoding="utf-8")
    # beside a place that one can read, the tangled one gets the last number, in the list and in the picture. How many are asked about is the same number on the page
    m[0, 12:17, 34:46, 226:232] = 1; found, number = judging.places(m[0] > 0, m, 0, 60, (m[0] > 0).astype(float)); assert len(found) > 1 and [bool(x.get("tangled")) for x in found] == [False] * (len(found) - 1) + [True] and all((number == n + 1).sum() == x["size"] for n, x in enumerate(found)), found
    assert number[14, 40, 229] == 1 and int(re.search(r"const ROUND = (\d+)", (HERE / "mask_inbox/web/app.js").read_text(encoding="utf-8"))[1]) == judging.ASKED
    save(f / "masks/m0/v.tif", np.where(ball, .97, .02).astype(np.float32))  # probabilities are not a mask: above 0 is nearly everywhere
    c = go(f, object="vesicle").cases["v"]; assert "probabilities" in c["why"] and len(c["masks"]) == 2 and set(c["verdict"].values()) == {"review"}, c["why"]


def test_our_view_of_the_lamella_set():
    """With GROUNDED_DEV, for our own tests: never an image that we kept for the final check, and never the mask that a person corrected."""
    f, split = TMP / "fibsem", json.loads((HERE.parent / "splits/lamella_split.json").read_text())
    ids, (im, m) = [split["dev"][0], split["holdout"][0], split["dev"][1]], picture()
    f.mkdir()
    with open(f / "data.csv", "w") as d, open(f / "key.csv", "w") as k:
        d.write("image_id,image,label_A,label_B,label_C,label_D\n"); k.write("image_id,A,B,C,D\n")
        for i, who in zip(ids, ("model_2,proofread,model_3,model_1", "proofread,model_1,model_2,model_3", "model_1,model_2,model_3,proofread")):
            d.write(f"{i},i/{i}.tif," + ",".join(f"{s}/{i}.tif" for s in "ABCD") + "\n"); k.write(f"{i},{who}\n")
            save(f / f"i/{i}.tif", im)
            for s in "ABCD":
                save(f / f"{s}/{i}.tif", m)
    (f / f"A/{ids[0]}.tif").write_bytes(b"broken")
    os.environ["GROUNDED_DEV"] = "1"
    try: s = go(f)
    finally: del os.environ["GROUNDED_DEV"]
    assert set(s.cases) == {ids[0], ids[2]}, "a holdout image was opened"
    assert [x["source"] for x in s.cases[ids[2]]["masks"]] == ["model_1", "model_2", "model_3"]
    for file in (f / "results").rglob("*.*"):
        if file.suffix in (".json", ".csv"):
            text = file.read_text()
            assert "proofread" not in text and ids[1] not in text and not any(f"{x}/{i}" in text for x in "ABCD" for i in ids), file


def organisers(f, n=5, skip=0, around=""):
    """A lamella set as the organisers give it, without key.csv: data.csv, and in it the paths of an image and of four masks. skip: how many folders of these paths are not there."""
    f.mkdir(parents=True); rows = ["image_id,image,label_A,label_B,label_C,label_D"]
    for k in range(n):
        im, m = picture(k); id, at = f"img_{2000 + k}", "data/hackathon/batch_01/polish"; names = [f"{at}/sem-A/{id}.tif", *(f"{at}/sem-{x}_labels/{id}.tif" for x in "ABCD")]
        there = lambda name: f / around / pathlib.PurePosixPath(*pathlib.PurePosixPath(name).parts[skip:]); save(there(names[0]), im.astype(np.uint16) * 200 if k == 1 else im)
        for j, name in enumerate(names[1:]):
            worse = np.roll(m, 2 * j, 1); worse[30:30 + 4 * j, 60:80] = 0; save(there(name), worse)
        rows.append(",".join([id, *names[:-1], "" if k == 2 else names[-1]]))  # one cell is empty
    (f / "data.csv").write_bytes(("\ufeff" + "\r\n".join(rows) + "\r\n").encode()); return f  # as bytes: Windows would end each line twice


def test_lamella_set():
    """The organisers' lamella set opens with data.csv alone, anywhere, with every image and all its masks. The ranking names the files as data.csv does. key.csv is not read."""
    for name, more in (("as it is", {}), ("one folder less", {"skip": 1}), ("one folder around", {"around": "images"})):
        f = organisers(TMP / "organisers" / name, **more); found = readers.scan(f); assert found["guess"] == "lamella" and found["sources"] == ["pred_A", "pred_B", "pred_C", "pred_D"] and [len(c["masks"]) for c in found["cases"]] == [4, 4, 3, 4, 4] and not found["notes"], found
    (f / "key.csv").mkdir()  # nobody can read this, so nobody does
    out = subprocess.run([sys.executable, HERE / "run.py", "run", f, "--ranking"], capture_output=True, text=True, encoding="utf-8"); assert out.returncode == 0 and "judged as lamella" in out.stderr and "ranking.csv" in out.stdout, out
    s = Store(f / "results"); assert len(s.cases) == 5 and all(c["status"] == "done" for c in s.cases.values())
    with open(f / "data.csv", encoding="utf-8-sig", newline="") as t: rows = {r["image_id"]: r for r in csv.DictReader(t)}
    with open(s.path / "ranking.csv", encoding="utf-8", newline="") as t: rank = list(csv.DictReader(t))
    with open(s.path / "scores.csv", encoding="utf-8", newline="") as t: first = {r["case"]: r["source"] for r in csv.DictReader(t) if r["rank"] == "1"}
    assert list(rank[0]) == ["file"] and [r["file"] for r in rank] == [rows[c["id"]][f"label_{c['masks'][j]['source'][5:]}"] for c in s.judged() for j in c["order"]] and len({r["file"] for r in rank}) == len(rank) == 19, rank
    assert {id: rows[id][f"label_{slot[5:]}"] for id, slot in first.items()} == {r["file"].split("/")[-1][:-4]: r["file"] for r in reversed(rank)}, "the first of each image is the one that scores.csv calls the best"
    from mask_inbox import exports; x = exports.make(s, ["ranking"], "all"); assert pathlib.Path(x["path"], "ranking.csv").read_bytes() == (s.path / "ranking.csv").read_bytes()
    with open(s.path / "picks.csv", encoding="utf-8", newline="") as t: picks = list(csv.DictReader(t)); assert {p["image"]: p["pick"] for p in picks} == first and all(p["order"].split(" > ")[0] == p["pick"] and not p["problem"] for p in picks)
    # files that are damaged or away, and rows that are no good: the rest is ranked, and each one is named
    g = organisers(TMP / "organisers/broken", 7); at = lambda k, what: next((g / "data").rglob(f"{what}/img_{2000 + k}.tif")); at(0, "sem-A").unlink(); at(1, "sem-A").write_bytes(b"no"); at(3, "sem-B_labels").write_bytes(b"no"); at(4, "sem-D_labels").unlink()
    L = (g / "data.csv").read_text(encoding="utf-8-sig").splitlines(); L += [L[6], "img_3001,,a,b,c,d", "img_3002,../x.tif,a,b,c,d"]; (g / "data.csv").write_text("\n".join(L), encoding="utf-8")
    out = subprocess.run([sys.executable, HERE / "run.py", "run", g, "--ranking"], capture_output=True, text=True, encoding="utf-8"); assert out.returncode == 3 and "4 of 8 images without a problem" in out.stdout and "img_3001, img_3002" in out.stdout and all(f"Problem with img_200{k}" in out.stdout for k in (0, 1, 3, 4)), out
    with open(g / "results/picks.csv", encoding="utf-8", newline="") as t: picks = {p["image"]: p for p in csv.DictReader(t)}
    assert len(picks) == 8 and [len(picks[f"img_200{k}"]["order"].split(" > ")) if picks[f"img_200{k}"]["pick"] else 0 for k in range(7)] == [0, 0, 3, 3, 3, 4, 4] and picks["img_2005, row 9"]["order"] == picks["img_2005"]["order"] and "missing" in picks["img_2000"]["problem"], picks
    assert len((g / "results/ranking.csv").read_text().splitlines()) == 1 + 3 + 3 + 3 + 4 + 4 + 4
    # what cannot be opened, and what is another kind of folder
    g = organisers(TMP / "organisers/no images", 1); shutil.rmtree(g / "data"); fails(lambda: readers.scan(g), "names images that are not here"); (g / "data.csv").write_text("time,value\n1,2\n"); fails(lambda: readers.scan(g), "needs two folders inside it")
    h = folder("with a table", 1); (h / "data.csv").write_text("image_id,image,label_A\nx,x.tif,a.tif\n"); assert [c["id"] for c in readers.scan(h)["cases"]] == ["c0"], "images and masks come first"


def test_judges():
    f = folder("judges", 2)
    ok = go(f, TMP / "r-ok", spec=judge_file("ok", "def judge(*a): return good(*a)\njudge.placeholder = False\n"))
    assert all(c["verdict"]["balanced"] == "accept" and not c["placeholder_scores"] for c in ok.cases.values()), "a good judge must be heard"
    assert [r["name"] for r in ok.cases["c0"]["masks"][0]["reasons"]] == ["Fits the image"]
    assert go(f, TMP / "r-mark", spec=judge_file("mark", "def judge(*a): return good(*a)\n")).cases["c0"]["placeholder_scores"], "not marked as real, so a placeholder"
    for name, body, word in (("raises", "def judge(*a): raise ValueError('no <b>luck</b>')\n", "failed"), ("exits", "def judge(*a): sys.exit(3)\n", "failed"),
                             ("wrong", "def judge(*a): r = good(*a); r['masks'][0]['rank_score'] = 7; return r\n", "cannot use"), ("none", "def judge(*a): return None\n", "cannot use"),
                             ("eats", "def judge(image, masks, *a): r = good(image, masks, *a); masks.pop(); return r\n", "")):
        if name == "eats":  # the judge got its own list, so nothing is lost
            assert all(c["status"] == "done" and len(c["masks"]) == 3 for c in go(f, TMP / "r-eats", spec=judge_file(name, body)).cases.values()); continue
        s = go(f, TMP / f"r-{name}", spec=judge_file(name, body))
        assert s.run["status"] == "finished"
        for c in s.cases.values():
            assert c["status"] == "failed" and word in c["why"] and set(c["verdict"].values()) == {"review"}, (name, c)
    spec = judge_file("settings", "def judge(*a): return good(*a)\n"); was = judging.load_judge(spec)[1]["version"]
    (TMP / "judges/settings/params.json").write_text("{}"); assert judging.load_judge(spec)[1]["version"] != was, "new settings, old results"
    # a judge that takes its process down: only the case that did it fails
    body = "def judge(image, masks, object, spacing=None):\n    if image[0, 0] == 0: os._exit(9)\n    return good(image, masks, object)\n"
    g = folder("dies", 5)
    im = tifffile.imread(g / "images/c2.tif"); im[0, 0] = 0; save(g / "images/c2.tif", im)
    s = go(g, spec=judge_file("dies", body), workers=3)
    assert {i: c["status"] for i, c in s.cases.items()} == {"c0": "done", "c1": "done", "c2": "failed", "c3": "done", "c4": "done"}, {i: c["why"] for i, c in s.cases.items()}
    fails(lambda: judging.load_judge(judge_file("syntax", "def judge(:\n")), "could not be loaded"); fails(lambda: judging.load_judge("nothing.py:judge"), "no judge")
    # check-judge says what is wrong, shows a crash in full, and what a judge prints in a run is seen
    ours = lambda *a: subprocess.run([sys.executable, HERE / "run.py", *map(str, a)], capture_output=True, text=True)
    for name, code, words in (("ok", 0, ("With 3 masks: ok", "With 1 mask: ok", "count as real")), ("mark", 0, ("judge.placeholder = False",)), ("wrong", 1, ("With 3 masks: mask 0 rank_score",)), ("none", 1, ("returned nothing",)), ("raises", 1, ("line 5, in judge",))):
        out = ours("check-judge", f"{TMP / 'judges' / name / 'j.py'}:judge", "--object", "placenta" if name == "ok" else "lamella")
        assert out.returncode == code and all(w in out.stdout + out.stderr for w in words), out
    out = ours("run", f, "--object", "lamella", "--results", TMP / "r-talks", "--judge", judge_file("talks", "def judge(*a): print('hello from the judge'); return good(*a)\n")); assert "hello from the judge" in out.stdout, out
    out = ours("run", f, "--object", "lamella", "--results", TMP / "r-says", "--judge", f"{TMP / 'judges/raises/j.py'}:judge"); assert "ValueError: no <b>luck</b>" in out.stdout, out
    # the whole product runs on the interface's own smallest judge
    s = go(f, TMP / "r-stand", spec=f"{HERE.parent / 'interface/judgement.py'}:stand_in")
    assert all(c["status"] == "done" and set(c["verdict"].values()) == {"review"} for c in s.cases.values())


def test_any_reasons():
    """The page and the files take reasons of any number and name, so the judge's groups can change."""
    f, keep = folder("reasons", 1), judging.reasons
    s = go(f)
    for names in ([], ["too_thin"], ["a", "b", "c", "d", "e"]):
        s.cases["c0"]["masks"][0]["reasons"] = [{"key": k, "name": k, "score": .5, "reason": "x"} for k in names]
        s.cases["c0"]["masks"] = s.cases["c0"]["masks"][:1]; s.cases["c0"]["order"] = [0]
        rows = list(csv.DictReader(s.table("scores").splitlines()))
        assert list(rows[0])[8:] == names and all(rows[0][k] == "50.0" for k in names)
    assert judging.reasons is keep


def test_options():
    """An option counts before the command and after it."""
    f, run = folder("options", 1), lambda *a: subprocess.run([sys.executable, str(HERE / "run.py"), *a], capture_output=True, text=True, timeout=60)
    for args in (("--judge", "no.py:x", "run", str(f), "--object", "lamella"), ("run", str(f), "--object", "lamella", "--judge", "no.py:x")):
        out = run(*args); assert out.returncode == 1 and "no judge at no.py:x" in out.stderr, (args, out)


def test_resume():
    f = folder("resume", 14)
    whole = go(f, TMP / "whole")
    args = [sys.executable, str(HERE / "run.py"), "run", str(f), "--object", "lamella", "--results", str(TMP / "killed"), "--workers", "2"]
    slow = judge_file("slow", "import time\n")  # only to be sure that another judge means another version
    assert judging.load_judge("built-in")[1]["version"] != judging.load_judge(slow.replace(":judge", ":good"))[1]["version"]
    p = begin(args)
    for line in p.stdout:
        if line.startswith("[4/"):
            p.kill()
            break
    p.wait(); time.sleep(.5)
    n = len(list((TMP / "killed/cases").glob("*.json")))
    assert 4 <= n < 14, n
    with open(TMP / "killed/cases/c9.json.1.tmp", "w") as t:
        t.write("{half")
    out = subprocess.run(args, capture_output=True, text=True)
    assert out.returncode == 0 and f"{n} of 14 images were judged before" in out.stdout, out.stdout + out.stderr
    assert out.stdout.count("\n[") == 14 - n, "it judged a finished case again"
    same(TMP / "whole", TMP / "killed"); assert not list((TMP / "killed").rglob("*.tmp"))
    # nothing changed: nothing is judged. One mask changed: one case is judged. Another judge: all of them
    seen = []
    go(f, TMP / "whole", on_case=lambda c: seen.append(c["id"])); assert seen == []
    save(f / "masks/model_2/c3.tif", picture(3)[1]); go(f, TMP / "whole", on_case=lambda c: seen.append(c["id"])); assert seen == ["c3"]
    go(f, TMP / "whole", on_case=lambda c: seen.append(c["id"]), spec=judge_file("new", "def judge(*a): return good(*a)\n")); assert len(seen) == 15
    # results of the judge before are not shown as results of this one
    s = Store(TMP / "killed"); s.run["judge"] = {"name": "new", "version": "new"}; s.run["placeholder_scores"] = False
    for c in list(s.cases.values())[1:]:
        s.put({"id": c["id"], "status": "waiting", "object": "lamella", "files": c["files"]})
    s.write(); assert len(Store(TMP / "killed").judged()) == 1
    (TMP / "mine").mkdir(); (TMP / "mine/scores.csv").write_text("my own"); (TMP / "mine/thesis.tmp").write_text("my own")
    fails(lambda: Store(TMP / "mine", create=True), "did not make"); assert len(list((TMP / "mine").iterdir())) == 2
    (TMP / "killed/run.json").write_text('{"cases": [')  # a damaged list is made again from the cases
    assert len(Store(TMP / "killed").judged()) == 14
    fails(lambda: Runner(Store(TMP / "whole", create=True), folder("another", 1), "lamella"), "another folder")


def test_person_wins():
    f = folder("person", 4)
    s = go(f)
    c = s.cases["c0"]
    base = {"case": "c0", "files": c["files"], "judge": c["judge"]}
    row = lambda: next(r for r in csv.DictReader(open(f / "results/decisions.csv")) if r["case"] == "c0")
    s.say([{"kind": "decision", **base, "outcome": "reject", "next_step": "image again"}])
    assert (row()["outcome"], row()["decided_by"], row()["next_step"]) == ("reject", "person", "image again")
    s.say([{"kind": "decision", **base, "outcome": "accept", "mask": 2, "next_step": ""}])
    for mode in ("cautious", "lenient", "balanced"):
        s.say([{"kind": "mode", "mode": mode}]); assert (row()["outcome"], row()["decided_by"], row()["mask"], row()["mode"]) == ("accept", "person", "2", mode)
    before = (f / "results/answers.jsonl").read_bytes()
    with open(f / "results/answers.jsonl", "ab") as a:
        a.write(b'{"kind": "decision", "case": "c0", "outc')  # the power went while a line was written
    s = Store(f / "results")
    assert s.said()["c0"]["outcome"] == "accept" and s.said()["c0"]["mask"] == 1, "a decision was lost in a restart"
    s.say([{"kind": "decision", **base, "outcome": None}]); assert "outcome" not in Store(f / "results").said()["c0"], "undo was not written"
    assert (f / "results/answers.jsonl").read_bytes().startswith(before), "old lines were changed"
    # an answer against the mask that the tool accepted brings the case back
    c = s.cases["c0"]; c["verdict"] = dict.fromkeys(judging.MODES, "accept"); m = c["order"][0]
    c["masks"][m]["flags"] = c["masks"][m]["flags"] or [{"z": 0, "box": [1, 2, 3, 4], "path": "M0 0Z", "size": 9, "says": 2, "others": 1, "by": [2, 1, 1]}]
    s.say([{"kind": "answer", **base, "mask": m + 1, "place": 1, "says": "others"}]); assert (row()["outcome"], row()["tool_said"]) == ("review", "accept")
    s.say([{"kind": "answer", **base, "mask": m + 1, "place": 1, "says": None}]); assert row()["outcome"] == "accept"
    # what does not fit is refused, and nothing is written
    size = (f / "results/answers.jsonl").stat().st_size
    for bad in ({**base, "kind": "decision", "outcome": "accept"}, {**base, "kind": "decision", "outcome": "accept", "mask": 9}, {**base, "kind": "decision", "outcome": "reject", "next_step": "sell it"},
                {**base, "kind": "answer", "mask": 1, "place": 99, "says": "mask"}, {**base, "kind": "answer", "mask": True, "place": 1, "says": "mask"}, {"kind": "mode", "mode": "brave"}, {"kind": "x"},
                {**base, "kind": "decision", "files": "old", "outcome": "reject", "next_step": "image again"}):
        fails(lambda: s.say([bad]))
    assert (f / "results/answers.jsonl").stat().st_size == size
    fails(lambda: s.say([{**base, "kind": "decision", "outcome": "accept", "mask": 1, "saw": "reject"}]), "another window")
    # another judge, or the same files with another date: the decision stays, also in the table while the case waits to be judged again
    later = judge_file("later", "def judge(*a): return good(*a)\n")
    decide = lambda **d: s.say([{"kind": "decision", "case": "c0", "files": s.cases["c0"]["files"], "judge": s.cases["c0"]["judge"], **d}])
    s = Store(f / "results"); decide(outcome="reject", next_step="segment again")
    (f / "images/c0.tif").touch(); s = go(f, spec=later); assert s.said()["c0"]["outcome"] == "reject"
    s.put({"id": "c0", "status": "waiting", "object": "lamella", "files": s.cases["c0"]["files"]}); s.tables(); assert row()["outcome"] == "reject", "a decision left the table during a run"
    # what they asked for is here: the tool judges it as a new case
    s = go(f, spec=later); save(f / "masks/model_1/c0.tif", np.roll(picture()[1], 5, 1)); s = go(f, spec=later)
    assert s.said()["c0"] == {"flags": {}} and row()["outcome"] == s.cases["c0"]["verdict"]["balanced"] == "accept"
    # something else changed after they decided: it goes back to them, and never to an Accept by the tool
    decide(outcome="reject", next_step="segment again"); save(f / "images/c0.tif", picture(8)[0]); s = go(f, spec=later)
    assert s.said()["c0"]["held"] == "changed" and (row()["outcome"], row()["tool_said"], row()["decided_by"]) == ("review", "accept", "")
    decide(outcome="accept", mask=2); assert row()["outcome"] == "accept" and "held" not in s.said()["c0"]
    # the numbers of the masks shift when one cannot be read. The decision is about a mask, not a number
    c = s.cases["c0"]; c["masks"], c["order"] = c["masks"][1:], [0, 1]; s.tables(); assert row()["mask"] == "1"
    fails(lambda: Runner(Store(f / "results"), f, "vesicle"), "your decisions")
    (f / "images/c3.tif").unlink(); assert "no longer" in go(f, spec=later).run["notes"][-1]


def test_corrected():
    """A mask is corrected exactly where the person said so, at full size, in a copy. Never for other answers than the ones on screen."""
    f, im = TMP / "correct", picture(shape=(1000, 1600)); pic, good = im
    good[300:700, 400:1100] = 2; good[300:340, 400:1100] = 1; bad = good.copy(); bad[501:560, 601:701] = 0  # odd edges, so a correction of the half-size copy would show
    save(f / "images/a.tif", pic); save(f / "masks/m1/a.tif", bad); save(f / "masks/m2/a.tif", good); save(f / "masks/m3/a.tif", good)
    marks = judge_file("marks", "def judge(image, masks, *a):\n    r = good(image, masks, None, v='review')\n    for x, m in zip(r['masks'], masks): x['map'] = (m != masks[-1]).astype(float)\n    return r\n")
    s = go(f, spec=marks); out = f / "results/corrected/m1/a.tif"; c = lambda: s.cases["a"]; base = lambda: {"case": "a", "files": c()["files"], "judge": c()["judge"]}; row = lambda: next(csv.DictReader(open(f / "results/decisions.csv")))
    accept = lambda key, m=1: s.say([{**base(), "kind": "decision", "outcome": "accept", "mask": m, "corrected": key}]); said = lambda: s.said("a").get("a", {})
    assert c()["step"][0] == 3 and [len(m["flags"]) for m in c()["masks"]] == [1, 0, 0]; before = (f / "masks/m1/a.tif").read_bytes()
    fails(lambda: accept("0:0=2"), "answers changed")                                  # nothing was said yet
    s.say([{**base(), "kind": "answer", "mask": 1, "place": 1, "says": 0}]); assert said()["flags"] == {"0:0": 0}  # Background is class 0, and an answer like any other
    s.say([{**base(), "kind": "answer", "mask": 1, "place": 1, "says": "others"}]); accept("0:0=2")
    assert (tifffile.imread(out) == good).all() and (f / "masks/m1/a.tif").read_bytes() == before and row()["corrected"] == "corrected/m1/a.tif" and row()["outcome"] == "accept" and said()["corrected"]["pixels"] == 5900
    # what was accepted is what is on the screen: answers are locked until the decision is undone
    size = (f / "results/answers.jsonl").stat().st_size; undo = {**base(), "kind": "decision", "outcome": None}; new = {**base(), "kind": "answer", "mask": 1, "place": 1, "says": 4}
    fails(lambda: s.say([new]), "Undo that first"); fails(lambda: s.say([{**base(), "kind": "spot", "spot": None, "path": [[700, 400], [760, 400], [760, 450]], "says": 3}]), "Undo that first")
    assert (f / "results/answers.jsonl").stat().st_size == size and said()["corrected"]["key"] == "0:0=2" and out.exists()
    old = (f / "results/answers.jsonl").read_bytes(); line = next(x for x in read_lines(f / "results/answers.jsonl") if x["kind"] == "answer")  # a file from before that rule: back to the person, never accepted in silence
    with open(f / "results/answers.jsonl", "a") as a: a.write(json.dumps({**line, "says": 4, "person_says": "Vacuum"}) + "\n")
    t = Store(f / "results"); assert t.said("a")["a"]["held"] == "answers" and "corrected" not in t.said("a")["a"] and next(csv.DictReader(t.table("decisions").splitlines()))["outcome"] == "review"
    t.say([undo]); assert not out.exists(), "a corrected mask that nobody accepts any more was left there"
    (f / "results/answers.jsonl").write_bytes(old); s = Store(f / "results")
    s.say([undo, new]); assert not out.exists() and "outcome" not in said()
    fails(lambda: accept("0:0=2"), "answers changed"); accept("0:0=4"); assert (tifffile.imread(out)[501:560, 601:701] == 4).all(); s.say([undo])
    for says, n in (("unsure", 0), ("mask", 0), ("others", 1)):
        s.say([{**base(), "kind": "answer", "mask": 1, "place": 1, "says": says}]); assert len(correct.fixes(c(), said(), 0)[0]) == n, says
    s.say([{**base(), "kind": "decision", "outcome": None}]); assert not out.exists() and row()["corrected"] == ""      # undone: it does not lie there as if it were accepted
    # a mistake they drew around themselves counts for every mask
    spot = lambda path, says=3, n=None: s.say([{**base(), "kind": "spot", "spot": n, "path": path, "says": says}]); box = [[700, 400], [760, 400], [760, 450], [700, 450]]
    spot(box); key = correct.fixes(c(), said(), 1)[1]; assert key == "0:0=2;s:1=3" or key == "s:1=3", key
    accept(key, 2); new = tifffile.imread(f / "results/corrected/m2/a.tif"); changed = new != good
    assert (new[405:445, 705:755] == 3).all() and changed[398:453, 698:763].sum() == changed.sum() and 2900 < changed.sum() < 3200
    s.say([{**base(), "kind": "decision", "outcome": None}]); spot(None, None, 1); assert not said().get("spots"); spot(box, 1); assert list(said()["spots"]) == [2]
    # two drawings, and the first one changed after the second: the page has them by their number, so the tool must too, or it refuses the corrected mask
    far = [[900, 500], [960, 500], [960, 550], [900, 550]]; spot(far); spot(box, 4, 2); assert list(said()["spots"]) == [2, 3] and correct.fixes(c(), said(), 1)[1].endswith("s:2=4;s:3=3"); spot(None, None, 3); spot(box, 3, 2)
    # a loose drawing around a mistake where >50% is already the named class still counts as wrong and corrects it
    loose = [[500, 100], [600, 100], [600, 360], [500, 360]]; spot(loose, 0); assert "s:4=0" in correct.fixes(c(), said(), 1)[1], said()["spots"]; spot(None, None, 4)
    for path in ([[0, 0]], [[0, 0], [5, 5], [9999, 1]], "x", [[1, 1], [2, "a"], [3, 3]], [[1, 1], [1.2, 1], [1, 1.2]]): fails(lambda: spot(path))
    fails(lambda: spot(box, 5)); fails(lambda: s.say([{**base(), "kind": "answer", "mask": 1, "place": 1, "says": 9}]))
    # the tool never accepts a mask in which they found a mistake, and the file they saw is the one that gets corrected
    yes = go(f, TMP / "correct-yes", spec=judge_file("yes2", "def judge(*a): return good(*a)\n")); c2 = yes.cases["a"]
    assert yes.decision(c2, {}, "balanced")[0] == "accept"; yes.say([{"kind": "spot", "case": "a", "files": c2["files"], "judge": c2["judge"], "spot": None, "path": box, "says": 3}]); assert yes.said()["a"]["held"] == "mistake"
    save(f / "masks/m1/a.tif", good); s.say([{**base(), "kind": "answer", "mask": 1, "place": 1, "says": "others"}]); key = correct.fixes(c(), said(), 0)[1]; fails(lambda: accept(key), "changed or is gone")
    # a mask of one thing, written with 255
    g = TMP / "correct-one"; one = (good == 2).astype(np.uint8) * 255; hole = one.copy(); hole[501:560, 601:701] = 0
    save(g / "images/a.tif", pic); [save(g / f"masks/m{k}/a.tif", m) for k, m in ((1, hole), (2, one), (3, one))]; s2 = go(g, spec=marks, object="vesicle"); c3 = s2.cases["a"]; b3 = {"case": "a", "files": c3["files"], "judge": c3["judge"]}
    s2.say([{**b3, "kind": "answer", "mask": 1, "place": 1, "says": "others"}]); s2.say([{**b3, "kind": "decision", "outcome": "accept", "mask": 1, "corrected": "0:0=1"}]); assert (tifffile.imread(g / "results/corrected/m1/a.tif") == one).all()


def test_watch():
    f = folder("watch", 1)
    s = Store(f / "results", create=True)
    r = Runner(s, f, "lamella", watch=True).start()
    until = lambda ok, secs=25: next((True for _ in range(secs * 10) if ok() or time.sleep(.1)), False)
    assert until(lambda: s.run["status"] == "watching")
    fails(lambda: Runner(Store(f / "results"), f, "lamella"), "Another run")
    im, m = picture(5)
    for k in (1, 2, 3):
        save(f / f"masks/model_{k}/late.tif", m)
    save(f / "images/late.tif", im)
    assert until(lambda: s.cases.get("late", {}).get("status") == "done"), s.cases.keys()
    # the person decides on the page, in another process, while this one goes on
    row = lambda id: next((x for x in csv.DictReader(open(f / "results/decisions.csv")) if x["case"] == id), None)
    (f / "images/c0.tif").write_bytes((f / "images/c0.tif").read_bytes()); until(lambda: row("c0") is None); assert until(lambda: row("c0")), "saved again with the same content, and gone from the table"
    page = Store(f / "results"); c = page.cases["c0"]
    page.say([{"kind": "decision", "case": "c0", "files": c["files"], "judge": c["judge"], "outcome": "reject", "next_step": "image again"}, {"kind": "mode", "mode": "lenient"}])
    s.write(); r0 = next(r for r in csv.DictReader(open(f / "results/decisions.csv")) if r["case"] == "c0")
    assert (r0["outcome"], r0["decided_by"], r0["mode"]) == ("reject", "person", "lenient"), "the run wiped out a decision"
    r.stop(); assert s.run["status"] == "paused"
    (TMP / "hot/images").mkdir(parents=True); (TMP / "hot/masks").mkdir()  # a lab starts the tool before its first image
    p = begin([sys.executable, HERE / "run.py", "run", TMP / "hot", "--object", "lamella", "--watch"])
    assert until(lambda: (TMP / "hot/results/run.json").exists() and json.loads((TMP / "hot/results/run.json").read_text())["status"] == "watching")
    out = ctrl_c(p); assert p.returncode == 130 and "Stopped." in out, (p.returncode, out)


class Receiver:
    """A lab's own address. It can be down, slow or broken, and do something at the moment a message lands."""
    def __init__(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]
        self.got, self.raw, self.more, self.code, self.slow, self.then, self.url = [], [], {}, 200, 0, None, f"http://127.0.0.1:{self.port}/decisions?key=HIDDEN"

    def up(self):
        me = self

        class Answer(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_POST(self):
                assert self.path == "/decisions?key=HIDDEN"
                body = self.rfile.read(int(self.headers["Content-Length"])); me.raw.append(({k.lower(): v for k, v in self.headers.items()}, body.decode())); me.got.append(json.loads(body))
                code = me.code.get(me.got[-1]["case"], 200) if isinstance(me.code, dict) else me.code  # one number for all, or one for a case
                if me.then: me.then()
                time.sleep(me.slow)
                try: self.send_response(code); [self.send_header(*h) for h in {"Content-Length": "0", **me.more}.items()]; self.end_headers()
                except OSError: pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", self.port), Answer); self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self


def until(ok, secs=180):  # a busy laptop is slow
    end = time.time() + secs
    while not ok():
        assert time.time() < end, "waited too long"
        time.sleep(.05)


def save_bytes(a):
    b = io.BytesIO(); tifffile.imwrite(b, a)
    return b.getvalue()


def upload(seed=0, masks=3, image=True):
    """The fields of one upload: (name, file name, content)."""
    im, m = picture(seed)
    return [("image", f"c{seed}.tif", save_bytes(im))] * image + [(f"model_{k + 1}", "m.tif", save_bytes(np.roll(np.roll(m, k, 1), 2 * seed, 0))) for k in range(masks)]


def post(port, fields, case=None, path="/cases", **headers):
    body = b"" if case is None else b'--edge\r\nContent-Disposition: form-data; name="case"\r\n\r\n' + case.encode() + b"\r\n"
    for name, file, data in fields:
        body += f'--edge\r\nContent-Disposition: form-data; name="{name}"; filename="{file}"\r\n\r\n'.encode() + data + b"\r\n"
    h = http.client.HTTPConnection("127.0.0.1", port, timeout=40)
    h.request("POST", path, body + b"--edge--\r\n", {"Content-Type": "multipart/form-data; boundary=edge", **headers})
    r = h.getresponse()
    return r.status, json.loads(r.read())


def agree(store, got=None):
    """The last message about each case says the same as decisions.csv."""
    made = [x["message"] for x in read_lines(store / "messages.jsonl") if x["kind"] == "message"]
    last = {m["case"]: m for m in sorted(made if got is None else got, key=lambda m: m["version"])}
    rows = {r["case"]: r for r in csv.DictReader(open(store / "decisions.csv"))}
    sources = {c["id"]: [m["source"] for m in c["masks"]] for c in Store(store).judged()}
    assert set(rows) == set(last), (set(rows), set(last))
    for id, r in rows.items():
        m = last[id]
        assert (r["outcome"], r["decided_by"] or None, r["next_step"] or None, sources[id][int(r["mask"]) - 1] if r["mask"] else None) == (m["outcome"], m["decided_by"], m["next_step"], m["mask"]), (r, m)
        assert r["source"] == (m["mask"] or "")
        assert (m["event"] == "needs_person") == (m["outcome"] == "review") and m["placeholder_scores"] is (r["placeholder_scores"] == "True")


def lab_app(name, notify=None, spec="built-in"):
    app = App(spec); app.serve(TMP / name, "lamella", notify=notify); server = serve(app, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return app, server.server_address[1], TMP / name


def test_cases_come_in():
    app, port, f = lab_app("post")
    fields = upload()
    (code, first), (_, second) = post(port, fields), post(port, fields, "Cell 1"); assert code == 202 and first["case"] == "c0" and second["case"] == "Cell 1" and first["files"] == second["files"] and first["judging"]
    unnamed = [("image", "image", fields[0][2]), *fields[1:]]; code, said = post(port, unnamed); assert code == 400 and "name" in said["error"] and post(port, unnamed, "c0")[1]["files"] == first["files"]
    for case in ("../x", "a/b", "a\\b", ".a", "a\nb", "", "x" * 101, "a.tif", "con", "a.", "a:b", "CELL 1", "a\u202eb"):
        assert post(port, fields, case)[0] == 400, case
    for bad, case in ((fields[:1], "new"), (fields[1:], "new"), (fields[1:], None), ([("image", "a.tif", b"not a tiff"), *fields[1:]], None), ([*fields, fields[1]], "new"), ([fields[0], ("MODEL_1", "", fields[1][2])], "new"), ([fields[0], ("../m", "", fields[1][2])], "new")):
        code, said = post(port, bad, case); assert code == 400 and said["error"].endswith("."), (case, said)
    for h in ({"Origin": "http://evil.example"}, {"Origin": "null"}, {"Host": "evil.example"}):
        assert post(port, fields, "evil", **h)[0] == 403
    assert post(port, [], None, **{"Content-Length": str(10 ** 12)})[0] == 413
    assert sorted(p.name for p in (f / "images").iterdir()) == ["Cell 1.tif", "c0.tif"] and [p.name for p in f.parent.glob("x*")] == []
    (f / "masks/notes").write_text("mine"); assert post(port, [*fields, ("notes", "n.tif", fields[1][2])], "noted")[0] == 400; (f / "masks/notes").unlink()  # no folder can be made there
    for d in ("images", "masks/model_1"): (f / d / "._c0.tif").write_bytes(b"a Mac leaves these on some disks")
    assert post(port, upload(3), "c0")[1]["files"] == post(port, upload(3), "c0")[1]["files"] is not None; [p.unlink() for p in f.rglob("._*")]
    # many at once, and the same case several times at once: one of them wins whole
    out = []; many = [threading.Thread(target=lambda i=i: out.append(post(port, upload(i % 10, masks=2), f"n{i}" if i < 40 else "same")[0])) for i in range(50)]
    [t.start() for t in many]; [t.join() for t in many]; assert out == [202] * 50
    won, = [s for s in range(10) if upload(s)[0][2] == (f / "images/same.tif").read_bytes()]
    assert all((f / f"masks/model_{k}/same.tif").read_bytes() == upload(won)[k][2] for k in (1, 2)) and len(list((f / "replaced").rglob("images/same.tif"))) == 9
    until(lambda: len(app.store.judged()) == 43 == len(app.store.cases) and app.store.run["status"] == "watching")
    assert all(c["status"] == "done" and c["files"] == readers.fingerprint(x, "lamella") for x in readers.scan(f)["cases"] for c in [app.store.cases[x["id"]]]), "a result is not about the files that are there"
    fails(lambda: app.open(SAMPLE, "lamella"), "works for your lab")
    # somebody hangs up in the middle: no page full of errors in the lab's terminal
    heard, keep = io.StringIO(), sys.stderr; sys.stderr = heard
    for data in (b"GET /api/st", b"POST /cases HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Length: 999\r\nContent-Type: multipart/form-data; boundary=x\r\n\r\n--x" % port) * 5:
        s = socket.create_connection(("127.0.0.1", port)); s.sendall(data); s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh" if os.name == "nt" else "ii", 1, 0)); s.close()
    time.sleep(.5); sys.stderr = keep; assert "Traceback" not in heard.getvalue(), heard.getvalue()[:900]
    # the second address: only POST /cases, and only with the password
    second = listen(app, "127.0.0.1:0", "open sesame"); threading.Thread(target=second.serve_forever, daemon=True).start(); q = second.server_address[1]
    good = {"Authorization": "Bearer open sesame", "Host": "lab.example"}
    assert post(q, fields, "far", **good)[0] == 202 and post(q, fields, "far")[0] == post(q, fields, "far", Authorization="Bearer open")[0] == 401; time.sleep(1.1)
    for path in ("/", "/api/state", "/api/say", "/results/decisions.csv"):
        assert post(q, fields, "far", path)[0] == 401 and post(q, fields, "far", path, **good)[0] == 404, path
    app.close()
    out = subprocess.run([sys.executable, str(HERE / "run.py"), "serve", str(TMP / "never"), "--object", "lamella", "--listen", "127.0.0.1:0"], capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != PASSWORD})
    assert out.returncode == 1 and PASSWORD in out.stderr and not (TMP / "never").exists()
    (TMP / "full/data").mkdir(parents=True); fails(lambda: lab.ready(TMP / "full"), "other things"); assert not (TMP / "full/images").exists()


def test_full_disk():
    """Not saved means not saved: what the page was told could not be kept does not count later. And a table is never a reason to say so."""
    f = folder("full_disk", 1); s = go(f); c = s.cases["c0"]; book = f / "results/answers.jsonl"; row = lambda: next(csv.DictReader(open(f / "results/decisions.csv")))["decided_by"]
    yes = lambda m: {"kind": "decision", "case": "c0", "files": c["files"], "judge": c["judge"], "outcome": "accept", "mask": m, "next_step": ""}; full = OSError(28, "No space left on device")
    s.say([yes(1)]); before = book.read_bytes(); real, swap = os.fsync, results.swap_in

    def no(*_): raise full
    try:
        os.fsync = no  # the lines are written, and then the disk says no
        for _ in range(2):
            try: s.say([yes(2)] * 60)
            except OSError: pass
            else: raise AssertionError("said to be saved")
        assert book.read_bytes() == before and s.said()["c0"]["mask"] == 0 == Store(f / "results").said()["c0"]["mask"]
        os.fsync, results.swap_in = real, no
        s.say([yes(3)]); assert s.said()["c0"]["mask"] == 2 and "No space left" in s.warning and "decisions.csv" in s.warning
    finally:
        os.fsync, results.swap_in = real, swap
    s.tables(); assert s.warning is None and row() == "person" and not list((f / "results").glob("*.tmp"))


def test_careless_people():
    """What clicking at random found: a part of the folder chosen, results among the images, a file deleted, a stick pulled out."""
    f = folder("careless", 2); s = go(f)
    for part in ("images", "masks", "masks/model_1", "results"):
        assert str(f.resolve()) in fails(lambda: readers.scan(f / part), "only a part"), part
    for place in ("images", "masks", "masks/model_1"):
        fails(lambda: Store(f / place, create=True), "holds images or masks"); assert not (f / place / "cases").exists()
    decide = lambda id, **more: s.say([{"kind": "decision", "case": id, "files": s.cases[id]["files"], "judge": s.cases[id]["judge"], "outcome": "accept", "mask": 1, "next_step": "", **more}])
    decide("c0"); (s.path / "answers.jsonl").unlink(); decide("c1")
    assert [x["case"] for x in read_lines(s.path / "answers.jsonl")] == ["c0", "c1"] and {id for id, x in Store(s.path).said().items() if x.get("outcome")} == {"c0", "c1"}, "a decision was lost with the file"
    app = App(); app.store = s; server = serve(app, 0); threading.Thread(target=server.serve_forever, daemon=True).start()
    def ask(path, body=None):
        h = http.client.HTTPConnection("127.0.0.1", server.server_address[1]); h.request("POST" if body else "GET", path, body and json.dumps(body), {"Content-Type": "application/json"}); r = h.getresponse(); return r.status, json.loads(r.read())
    line = {"kind": "decision", "case": "c0", "files": s.cases["c0"]["files"], "judge": s.cases["c0"]["judge"], "outcome": "reject", "mask": None, "next_step": "image again"}
    if os.name != "nt":  # Windows does not let anybody rename a folder that a program has open, so there it cannot happen
        f.rename(TMP / "away")
        code, x = ask("/api/say", {"lines": [line]}); assert code == 500 and "cannot be found" in x["error"] and "cannot be found" in ask("/api/state")[1]["run"]["warning"] and not f.exists(), x
        (TMP / "away").rename(f)
    assert s.said()["c0"]["outcome"] == "accept" and ask("/api/say", {"lines": [line]})[0] == 200 and s.said()["c0"]["outcome"] == "reject"
    until(lambda: not ask("/api/state")[1]["run"]["warning"])  # the folder approved looks again after some seconds
    server.shutdown(); server.server_close()


def test_killed_while_moving():
    """Stopped at any point of putting a new image in place of an old one: the next start ends up with all of the new and none of the old."""
    rename, body = os.rename, lambda fields: b"".join(f'\r\n--e\r\nContent-Disposition: form-data; name="{n}"; filename="{f}"\r\n\r\n'.encode() + d for n, f, d in fields) + b"\r\n--e--"
    take = lambda door, fields: door.take(io.BufferedReader(io.BytesIO(body(fields))), len(body(fields)), "e")
    old, new = upload(0, masks=3), [("image", "c0.tif", upload(5)[0][2]), *upload(5, masks=2)[1:]]
    for stop in range(12):
        f = lab.ready(TMP / f"moving{stop}"); door = lab.Door(f); take(door, old); left = [stop]

        def dies(a, b):
            if left[0] == 0: raise OSError("killed")
            left[0] -= 1; rename(a, b)
        os.rename = dies
        try: take(door, new); whole = True
        except OSError: whole = False
        finally: os.rename = rename
        came = whole or any(d.is_dir() for d in (f / ".incoming").iterdir())
        door.held.close(); lab.Door(f).finish()
        here = {p.relative_to(f).as_posix(): p.read_bytes() for d in ("images", "masks") for p in (f / d).rglob("*.tif")}
        want = new if came else old
        assert here == {("images" if n == "image" else f"masks/{n}") + "/c0.tif": d for n, _, d in want}, (stop, sorted(here))
        assert sorted(p.read_bytes() for p in (f / "replaced").rglob("*.tif")) == (sorted(d for *_, d in old) if came else []), "a file of the lab was lost"
    assert whole, "this must run until nothing is left to interrupt"


def test_decisions_go_out():
    by_mode = judge_file("modes", "def judge(*a):\n    r = good(*a); r['verdict']['cautious'] = 'review'; return r\n")
    r = Receiver()                                                          # down from the start
    app, port, f = lab_app("notify", r.url, by_mode); results = f / "results"
    for i in range(3):
        post(port, upload(i))
    state = lambda: app.state(0, None)["run"]["lab"]
    until(lambda: state()["waiting"] == 3 and state()["trouble"]); assert r.url not in json.dumps(app.state(0, None)) and state()["to"] == f"http://127.0.0.1:{r.port}"
    r.up(); until(lambda: not state()["trouble"] and not state()["waiting"]); assert [m["version"] for m in r.got] == [1, 1, 1]; agree(results, r.got)
    about = lambda id: {"kind": "decision", "case": id, "files": app.store.cases[id]["files"], "judge": app.store.cases[id]["judge"]}

    def told(n, **want):
        until(lambda: len(r.got) >= n and not state()["waiting"]); assert len(r.got) == n, r.got; agree(results, r.got)
        assert all(r.got[-1][k] == v for k, v in want.items()), (r.got[-1], want)
    # the loop: the person wants a new image, it comes, and the tool judges it as new. The same for masks
    app.store.say([{**about("c0"), "outcome": "reject", "next_step": "image again"}]); told(4, case="c0", version=2, outcome="reject", next_step="image again", decided_by="person")
    post(port, upload(7), "c0"); told(5, version=3, outcome="accept", decided_by="tool", mask="model_1")
    app.store.say([{**about("c0"), "outcome": "reject", "next_step": "segment again"}]); told(6, version=4)
    assert post(port, upload(7, image=False), "c0")[1]["unchanged"] is True; time.sleep(3); assert len(r.got) == 6, "the same files again are no news"
    assert post(port, [("model_4", "", upload()[1][2])], "c0")[1]["unchanged"] is False; told(7, version=5, event="needs_person")  # the best is still one they turned down
    app.store.say([{**about("c0"), "outcome": "accept", "mask": 2}]); told(8, mask="model_2", decided_by="person")
    post(port, [("model_5", "", upload()[1][2])], "c0"); told(9, event="needs_person", version=7)       # nobody asked for this
    Store(results).say([{**about("c0"), "outcome": "accept", "mask": 3}]); told(10, mask="model_3")   # in another window
    app.store.say([{**about("c0"), "outcome": None}]); told(11, event="needs_person", mask=None)      # undo: theirs again, not the tool's
    app.store.say([{"kind": "mode", "mode": "cautious"}]); told(13, event="needs_person", mode="cautious")  # c1 and c2
    app.store.say([{"kind": "mode", "mode": "balanced"}]); told(15, event="decided")
    r.code = 302; assert app.outbox.send({}) == ("answers with error 302", 302, 0); r.got.pop()   # followed, it could end on a page that says 200
    r.code = 500; app.store.say([{**about("c1"), "outcome": "accept", "mask": 2}]); until(lambda: len(r.got) >= 17 and state()["trouble"] == "answers with error 500 to the message about c1")
    assert r.got[-1] == r.got[-2]; r.code = 200; until(lambda: not state()["waiting"])
    agree(results, r.got); app.close(); r.server.shutdown(); r.server.server_close()
    assert "HIDDEN" not in "".join(p.read_text(errors="replace") for p in results.rglob("*") if p.is_file())
    fails(lambda: lab.Outbox(app.store, "http://lab example/HIDDEN"), "cannot be used")


def test_never_a_wrong_accept():
    """What an independent tester got through, on 16 Dec. The judge here accepts everything and ranks the first mask first."""
    r = Receiver(); r.up(); app, port, f = lab_app("safe", r.url, judge_file("yes", "def judge(*a): return good(*a)\n")); last = lambda id: max((m for m in r.got if m["case"] == id), key=lambda m: m["version"], default={})
    say = lambda id, **d: app.store.say([{"kind": "decision", "case": id, "files": app.store.cases[id]["files"], "judge": app.store.cases[id]["judge"], **d}])
    told = lambda id, **want: (until(lambda: all(last(id).get(k) == v for k, v in want.items())), last(id))[1]
    # 1. they turned these masks down and asked for others. One more comes, but the tool still likes an old one best: theirs, not the tool's
    post(port, upload(1)); told("c1", outcome="accept"); say("c1", outcome="reject", next_step="segment again"); told("c1", outcome="reject")
    post(port, [("model_9", "", upload()[1][2])], "c1"); told("c1", event="needs_person", decided_by=None)
    new = save_bytes(np.roll(picture(1)[1], 6, 0)); sent = post(port, [("model_1", "", new)], "c1")[1]["files"]; assert told("c1", outcome="accept", files=sent)["mask"] == "model_1"  # the best one is new
    # they found a mistake in the best mask, and then another mask comes
    c = app.store.cases["c1"]; c["masks"][0]["flags"] = [{"z": 0, "box": [1, 2, 3, 4], "path": "M0 0Z", "size": 9, "says": 2, "others": 1, "by": [2, 1, 1]}]
    app.store.say([{"kind": "answer", "case": "c1", "files": c["files"], "judge": c["judge"], "mask": 1, "place": 1, "says": "others"}]); told("c1", event="needs_person")
    n = last("c1")["version"]; post(port, [("model_8", "", save_bytes(np.roll(picture(1)[1], 9, 0)))], "c1"); until(lambda: last("c1")["version"] > n); assert last("c1")["outcome"] == "review"
    # 2. a new image is there, and its masks are not
    post(port, upload(2)); told("c2", outcome="accept"); image = upload(5)[0][2]; (f / "images/c2.tif").write_bytes(image)
    time.sleep(5); assert last("c2")["version"] == 1, "it did not wait for the new masks"
    for x in app.runner.settling: app.runner.settling[x] = app.runner.settling[x][0], 0  # half a minute later
    assert "after its masks" in told("c2", event="needs_person")["why"]
    # 4. nobody hears an Accept that a person has taken back meanwhile. 9. A message that is refused holds up no other
    r.code = {"c3": 400}; post(port, upload(3)); until(lambda: last("c3")); say("c3", outcome="reject", next_step="image again"); post(port, upload(4)); told("c4", outcome="accept")
    got = [m for m in r.got if m["case"] == "c3"]; assert [m["outcome"] for m in got[:1]] == ["accept"]; until(lambda: "c3" in (app.outbox.trouble or ""))  # it hears the refusal a moment after the lab has sent it
    r.code = 200; app.outbox.later.clear(); told("c3", outcome="reject"); until(lambda: not app.outbox.waiting and not app.outbox.trouble)
    # 5. whose files a message is about, and what holds now
    ask = lambda path, p=port, **h: (lambda a: (a.status, json.loads(a.read())))((lambda h_: (h_.request("GET", path, headers=h), h_.getresponse())[1])(http.client.HTTPConnection("127.0.0.1", p)))
    code, said = ask("/cases/c4"); assert code == 200 and said.pop("judging") is True and said == last("c4") and ask("/cases/nobody")[0] == 404 and ask("/cases")[1] == {"message": "It works. Send images to this address.", "judging": True, "waiting": 0}
    old = app.store.cases["c4"]; sent = post(port, upload(6), "c4")[1]["files"]; assert sent != said["files"] and ask("/cases/c4")[1]["files"] == sent
    fails(lambda: app.store.say([{"kind": "decision", "case": "c4", "files": old["files"], "judge": old["judge"], "outcome": "accept", "mask": 1}]), "changed"); told("c4", files=sent, outcome="accept")
    # a corrected mask: the lab hears of it, and can fetch it
    c = app.store.cases["c4"]; box = [[60, 50], [90, 50], [90, 70], [60, 70]]; base = {"case": "c4", "files": c["files"], "judge": c["judge"]}
    app.store.say([{**base, "kind": "spot", "spot": None, "path": box, "says": 3}]); assert told("c4", event="needs_person")["corrected"] is None and ask("/cases/c4/corrected")[0] == 404
    app.store.say([{**base, "kind": "decision", "outcome": "accept", "mask": 1, "corrected": "s:1=3"}]); assert told("c4", outcome="accept", decided_by="person")["corrected"]["places"] == 1
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/cases/c4/corrected") as a: assert (tifffile.imread(io.BytesIO(a.read()))[52:68, 62:88] == 3).all()
    # 7. a short fault: the run starts again by itself, and the lab is told meanwhile that nobody judges
    (f / "images").rename(f / "away"); until(lambda: app.store.run["status"] == "failed"); assert ask("/cases")[1]["judging"] is False
    (f / "away").rename(f / "images"); post(port, upload(7)); told("c7", outcome="accept"); assert app.store.run["status"] in ("running", "watching")
    agree(f / "results", r.got); app.close(); r.server.shutdown(); r.server.server_close()


def test_nothing_is_forgotten():
    """What a second tester got through with two steps in place of one. The judge accepts everything, and likes the first mask best."""
    dies = judge_file("forgets", "def judge(image, masks, *a):\n    if os.path.exists(os.path.join(os.path.dirname(__file__), 'die')): os._exit(9)\n    return good(image, masks, *a)\n")
    app, port, f = lab_app("memory", None, dies)
    mask = lambda k, **more: (lambda b: (tifffile.imwrite(b, np.roll(picture()[1], 3 * k, 0), **more), b.getvalue())[1])(io.BytesIO())
    image = lambda k, **more: (lambda b: (tifffile.imwrite(b, picture(50 + k)[0], **more), b.getvalue())[1])(io.BytesIO())

    def send(id, pic=None, **masks):
        sent = post(port, [("image", "x.tif", pic)] * bool(pic) + [(k, "m.tif", v) for k, v in masks.items()], id)[1]["files"]
        until(lambda: (c := app.store.cases[id])["status"] in ("done", "failed") and lab.tag(c["files"]) == sent); return now_(id)

    def now_(id):
        s = app.store.said(id).get(id, {}); return (*app.store.decision(app.store.cases[id], s, "balanced")[:2], s.get("held"))

    def say(id, outcome, step=""):
        c = app.store.cases[id]; app.store.say([{"kind": "decision", "case": id, "files": c["files"], "judge": c["judge"], "outcome": outcome, "next_step": step}])
    mine, yes, again, new = ("review", "", "turned down"), ("accept", "tool", None), "segment again", "image again"
    assert send("undone", image(1), m1=mask(1)) == yes; say("undone", "reject", again); assert send("undone", m2=mask(2)) == mine
    say("undone", "reject", again); say("undone", None); assert now_("undone") == mine == send("undone", m3=mask(3)) and send("undone", m1=mask(4)) == yes
    send("twice", image(2), m1=mask(1)); say("twice", "reject", again); assert send("twice", m1=mask(2)) == yes; say("twice", "reject", again); assert send("twice", m1=mask(1), m2=mask(3)) == mine
    send("back", image(3), m1=mask(1)); say("back", "reject", new); assert send("back", image(4), m1=mask(2)) == yes; say("back", "reject", new); assert send("back", image(3), m1=mask(5)) == ("review", "", "sent back")
    send("saved", image(5), m1=mask(1)); say("saved", "reject", again); assert send("saved", m1=mask(1, description="again", compression="zlib")) == ("reject", "person", None)
    assert send("saved", image(5, compression="zlib"), m2=mask(2)) == ("accept", "tool", None)                # a new image upload replaces all masks, and this one is new
    # a late repeat of masks for the image before; the process of the judge dies; the tool is started again
    send("late", image(6), m1=mask(1)); send("late", image(7), m1=mask(2)); assert send("late", m1=mask(1)) == ("review", "", "old masks")
    send("died", image(8), m1=mask(1)); die = TMP / "judges/forgets/die"; die.write_text(""); (f / "images/died.tif").write_bytes(image(9))
    app.runner.store.put({**app.store.cases["died"], "whole": True}); until(lambda: "crashed" in app.store.cases["died"].get("why", ""), 45); die.unlink(); app.close()
    answers = (f / "results/answers.jsonl").read_text()
    app, port, _ = lab_app("memory", None, dies); until(lambda: len(app.store.judged()) == 6 and app.store.run["status"] == "watching", 45)
    assert now_("died") == ("review", "", "old masks") == now_("late") and now_("undone") == yes and now_("back")[0] == "review"
    (f / "images/back.tiff").write_bytes(image(11)); until(lambda: "back.tiff" in app.store.cases); assert now_("back")[0] == "review"  # another file took no case's name
    # decisions of an older version of this tool, whose words for files were others: theirs again, never the tool's
    app.close(); (f / "results/answers.jsonl").write_text(re.sub(r'"files": "p', '"files": "', answers))
    app, port, _ = lab_app("memory", None, dies); until(lambda: app.store.run["status"] == "watching"); assert all(now_(id)[0] == "review" for id in ("undone", "twice", "back")); app.close()


def test_killed_while_telling():
    f, r = folder("telling", 3), Receiver()

    def start():
        p = begin([sys.executable, HERE / "run.py", "serve", f, "--object", "lamella", "--no-browser", "--port", "0", "--notify", r.url])
        p.stdout.readline(); return p
    lines = lambda kind: [x for x in read_lines(f / "results/messages.jsonl") if x["kind"] == kind]
    p = start(); until(lambda: len(lines("message")) == 3); p.kill(); p.wait(); assert not lines("delivered")   # made, not sent
    r.then = lambda: (p.kill(), p.wait(), time.sleep(1)) if len(r.got) == 2 else None      # the second is sent, and not written down. Gone before it gets an answer
    r.up(); p = start(); p.wait(20); assert len(r.got) == 2 and len(lines("delivered")) == 1, (r.got, lines("delivered"))
    one, two = r.got[0]["case"], r.got[1]["case"]; three, = {"c0", "c1", "c2"} - {one, two}             # in the order they were judged
    s = Store(f / "results"); c = s.cases[one]; s.say([{"kind": "decision", "case": one, "files": c["files"], "judge": c["judge"], "outcome": "reject", "next_step": "image again"}])  # while the tool is off
    save(f / f"masks/model_2/{three}.tif", picture()[1])                    # what was made about this one is out of date, so it is never sent
    p = start(); until(lambda: len(lines("delivered")) == 4); time.sleep(.5); out = ctrl_c(p)
    assert len(r.got) == 5 and sum(m == r.got[1] for m in r.got) == 2 and {(m["case"], m["version"]) for m in r.got} == {(one, 1), (two, 1), (one, 2), (three, 2)}, r.got
    assert "HIDDEN" not in out; agree(f / "results", r.got); r.server.shutdown(); r.server.server_close()


def test_server():
    f = folder("web & more", 2)
    app = App(); server = serve(app, 0); port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    assert server.server_address[0] == "127.0.0.1"

    def ask(path, body=None, **headers):
        h = http.client.HTTPConnection("127.0.0.1", port)
        h.request("POST" if body is not None else "GET", path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json", **{k.replace("_", "-"): v for k, v in headers.items()}})
        r = h.getresponse()
        return r.status, r.read()

    # What stopped us in front of the team: a place for the results given as a path from here, and a pasted path without its first slash
    if os.name != "nt":
        assert app.look(str(f.resolve())[1:])["folder"] == str(f.resolve())
    here = os.path.splitdrive(os.getcwd())[0] == os.path.splitdrive(f)[0]  # on Windows there is no way from D: to C: without its name
    short = App(results=os.path.relpath(f.parent / "short results") if here else str(f.parent / "short results")); seen = short.look(str(folder("short", 1))); assert pathlib.Path(seen["results"]).is_absolute()
    short.open(seen["folder"], "lamella", seen["results"]); short.runner.thread.join(); assert (f.parent / "short results/decisions.csv").is_file()
    secret = f / "secret.txt"; secret.write_text("secret")
    assert json.loads(ask("/api/state")[1])["open"] is False
    assert ask("/api/open", {"folder": str(f), "object": "spoon"})[0] == 400 and ask("/api/open", {"folder": str(TMP / 'nowhere'), "object": "lamella"})[0] == 400
    assert ask("/api/open", {"folder": f'"{f}"', "object": "lamella"})[0] == 200
    app.runner.thread.join()
    s = json.loads(ask("/api/state")[1]); assert s["run"]["status"] == "finished" and s["run"]["done"] == 2 and len(s["cases"]) == 2
    assert json.loads(ask(f"/api/state?since={s['rev']}&boot={s['boot']}")[1])["cases"] == []
    assert ask("/docs/")[0] == 200 and all(ask(f"/docs/{x}")[0] == 404 for x in ("../server.py", "nothing.md", "server.py", "%2e%2e/server.py"))
    assert ask("/results/cases/c0.webp")[0] == 200 and ask("/results/decisions.csv")[0] == 200
    with contextlib.suppress(OSError):  # on Windows not everyone may make one
        (f / "results/cases/link.webp").symlink_to(secret)
    for path in ("/../run.py", "/engine/server.py", "/results/cases/../run.json", "/results/cases/..%2f..%2fsecret.txt", "/results/cases/%2e%2e/run.json", "/results/run.json", "/results/cases/link.webp", "/results/cases/c0.json", "//etc/passwd", "/results/cases//etc/passwd"):
        code, text = ask(path); assert code == 404 and b"secret" not in text, path
    # another website in the same browser, or a name that points at this computer
    for h in ({"Origin": "http://evil.example"}, {"Host": f"evil.example:{port}"}, {"Origin": "null"}):
        assert ask("/api/pause", {}, **h)[0] == 403 and ask("/api/state", None, **h)[0] == 403
    assert ask("/api/pause", {}, Content_Type="text/plain")[0] == 400 and ask("/api/say", {"lines": "x"})[0] == 400
    c = s["cases"][0]
    assert ask("/api/say", {"lines": [{"kind": "decision", "case": c["id"], "files": c["files"], "judge": c["judge"], "outcome": "accept", "mask": 1}]})[0] == 200
    server.shutdown(); server.server_close()
    again = App(); again.show(f / "results")  # the tool is started again
    assert next(x for x in again.state(0, None)["cases"] if x["id"] == c["id"])["said"]["outcome"] == "accept"


SAMPLE = HERE / "mask_inbox/sample"


def test_sample():
    split = json.loads((HERE.parent / "splits/lamella_split.json").read_text())
    files = [f for f in SAMPLE.rglob("*") if f.is_file()]
    found = readers.scan(SAMPLE)
    ids = {c["id"] for c in found["cases"]}
    assert len(ids) == 20 and ids <= set(split["dev"]) and not ids & set(split["holdout"]), ids
    assert found["sources"] == ["model_1", "model_2", "model_3"] and all(len(c["masks"]) == 3 for c in found["cases"]) and not found["notes"], found
    assert len(files) == 81 and sum(f.stat().st_size for f in files) < 8e6, "something else came along with the sample"
    assert all(b"proofread" not in f.read_bytes() and not any(i.encode() in f.read_bytes() for i in split["holdout"]) for f in files)
    for word in ("CC BY 4.0", "24786597", "Berger", "half as wide"):
        assert word in (SAMPLE / "CREDITS.txt").read_text(), word
    cases = go(SAMPLE, TMP / "r-sample").cases.values()
    went = [c["verdict"]["balanced"] for c in cases]
    assert went.count("accept") > 10 and went.count("review") > 4 and not any(c["placeholder_scores"] for c in cases)
    # the case the tour takes: two places or more, and it needs the person
    first = max((c for c in cases if c["verdict"]["balanced"] == "review"), key=lambda c: sum(f["size"] for f in c["masks"][c["order"][0]]["flags"]))
    assert len(first["masks"]) == 3 and len(first["masks"][first["order"][0]]["flags"]) > 1, first["id"]
    # the four images of one place that only the sample page adds: an Accept of one offers the other three
    more, scene = SAMPLE.with_name("scene"), {c["id"]: c for c in readers.scan(SAMPLE.with_name("scene"))["cases"]}
    assert len(scene) == 4 and set(scene) <= set(split["dev"]) and not set(scene) & ids and all(len(c["masks"]) == 1 for c in scene.values()) and sum(f.stat().st_size for f in more.rglob("*")) < 2e6 and "24786597" in (more / "CREDITS.txt").read_text()
    both = TMP / "sample and scene"; [shutil.copytree(x, both, dirs_exist_ok=True) for x in (more, SAMPLE)]
    s = go(both, TMP / "r-scene"); app = App(); app.show(TMP / "r-scene"); s = app.store; s.scenes.look(s.judged(), 60); assert all(s.cases[i]["verdict"]["balanced"] == "review" for i in scene)
    c = s.cases[min(scene)]; s.say([{"kind": "decision", "case": c["id"], "files": c["files"], "judge": c["judge"], "outcome": "accept", "mask": 1}]); assert {c["id"], *app.state(0, None)["run"]["series"]["like"]} == set(scene)


def test_tour_leaves_yours_alone():
    f = folder("yours", 6)
    app = App(judge_file("slowly", "import time\ndef judge(*a): time.sleep(.5); return good(*a)\n"), workers=1); server = serve(app, 0); port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(path, body=None):
        r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode() if body is not None else None, {"Content-Type": "application/json"})
        with urllib.request.urlopen(r) as a:
            return json.loads(a.read())

    def sample_done():
        while ask("/sample/api/state")["run"]["status"] == "running":
            time.sleep(.1)
        return ask("/sample/api/state")

    seen = lambda: {str(p.relative_to(f)): (p.read_bytes(), p.stat().st_mtime_ns) for p in f.rglob("*") if p.is_file()}
    assert ask("/sample/api/state")["open"] is False and ask("/api/state")["open"] is False
    app.open(f, "lamella"); run = app.runner
    ask("/api/sample", {})                                                  # while their own run is going
    assert app.runner is run and run.alive() and ask("/api/state")["run"]["folder"] == str(f.resolve()), "the tour stopped their run"
    run.thread.join(); assert app.store.run["status"] == "finished" and len(app.store.judged()) == 6
    c = app.store.cases["c0"]; ask("/api/say", {"lines": [{"kind": "decision", "case": "c0", "files": c["files"], "judge": c["judge"], "outcome": "accept", "mask": 1}]})
    app.store.approved.settle(); before, s = seen(), sample_done()  # the accepted masks are copied in the background
    c = next(c for c in s["cases"] if c["id"] == "img_0022"); about = {"case": c["id"], "files": c["files"], "judge": c["judge"]}
    ask("/sample/api/say", {"lines": [{"kind": "mode", "mode": "lenient"}, {"kind": "answer", **about, "mask": c["order"][0] + 1, "place": 1, "says": "others"}, {"kind": "decision", **about, "outcome": "accept", "mask": 1}]})
    assert ask("/api/state")["mode"] == "balanced" and ask("/sample/api/state")["mode"] == "lenient" and len(ask("/api/state")["cases"]) == 6
    temporary = pathlib.Path(app.sample.temporary.name); assert (temporary / "results/answers.jsonl").exists()
    ask("/api/sample", {}); s = sample_done()                                # every tour starts fresh
    assert s["mode"] == "balanced" and all(c["said"] == {} for c in s["cases"]) and not temporary.exists()
    assert seen() == before, "the tour changed their folder"
    assert not [p for p in SAMPLE.iterdir() if p.name not in ("images", "masks", "CREDITS.txt")], "the tour wrote into the sample itself"
    fails(lambda: serve(App(), port), str(port), "Leave out --port"); fails(lambda: serve(App(), 99999), "Leave out --port")
    temporary = pathlib.Path(app.sample.temporary.name); server.shutdown(); server.server_close(); app.close(); assert not temporary.exists()


DOCS = HERE / "mask_inbox/docs"
FENCE = re.compile(r"^```(\w+) ?(.*)\n((?:.*\n)*?)```$", re.M)
slug = lambda s: re.sub(r"[^\w -]", "", s.lower()).replace(" ", "-")


def test_where_models_go_wrong():
    """Three models on 12 images of 12 scenes. fine is right. dark marks a crack where the slab is darkest. spill marks the slab too far
    out, in 9 images, and most in c3. c4 to c6 show one scene."""
    from mask_inbox import models
    judge = judge_file("models", "def judge(image, masks, object, spacing=None):\n    out = good(image, masks, object, spacing)\n"
                       "    for m, x in zip(masks, out['masks']): x['map'] = (m != masks[1]).astype(float)\n    return out\n")

    def make(name, sources, n=12):
        f = TMP / name
        for i in range(n):
            rng = np.random.default_rng(5 if i in (4, 5, 6) else i)
            im = np.kron(rng.integers(60, 200, (6, 8)), np.ones((20, 20))) + np.random.default_rng(i).normal(0, 2, (120, 160))
            m = np.zeros((120, 160), np.uint8); m[20:100, 20:140] = 2
            im[20:60, 20:60] = 20; im[60:100, 60:140] += 40
            dark, spill = m.copy(), m.copy()
            dark[25:50, 25:50] = 3
            spill[20:80 if i == 3 else 40, 140:152] = 2 if i < 9 else 0
            save(f / f"images/c{i}.tif", im.clip(0, 255).astype(np.uint8))
            for s, x in zip(sources, (dark, m, spill)):
                save(f / f"masks/{s}/c{i}.tif", x)
        return go(f, spec=judge)
    s = make("models", ("dark", "fine", "spill"))
    r = models.report(s); by = {m["model"]: m for m in r["models"]}
    assert r["images"] == 12 and [m["model"] for m in r["models"]] == ["dark", "spill", "fine"], r
    assert by["dark"]["says"] == "Marks Crack where the others say Lamella, mostly in dark parts of the image." and by["dark"]["more"] == "In 12 of 12 images.", by["dark"]
    assert by["spill"]["says"] == "Marks Lamella where the others say Background." and by["spill"]["more"] == "In 9 of 12 images.", by["spill"]
    assert by["fine"]["first"] == [] and "Too few" in by["fine"]["says"], "it blames a model that was never outvoted"
    first = by["spill"]["first"]
    assert first[0]["case"] == "c3" and len(first) == 5 and s.cases["c3"]["masks"][first[0]["mask"]]["source"] == "spill" and first[0]["marks"], first
    assert all(sum(x["case"] in ("c4", "c5", "c6") for x in m["first"]) <= 1 for m in r["models"]) and any(len(x["like"]) == 2 for x in first), "frames of one scene are listed one by one"
    # the person's word counts more than the other masks: fine is wrong in c0, and spill is right there
    c = s.cases["c0"]; j = next(j for j, m in enumerate(c["masks"]) if m["source"] == "spill")
    s.say([{"kind": "answer", "case": "c0", "files": c["files"], "judge": c["judge"], "mask": j + 1, "place": 1, "says": "mask"}])
    r = models.report(s); by = {m["model"]: m for m in r["models"]}
    assert r["answers"] == 1 and by["spill"]["more"] == "In 8 of 12 images." and by["fine"]["wrong"] and not by["fine"]["first"] and "Too few" in by["fine"]["says"], by

    app = App(sample=False); app.show(s.path); server = serve(app, 0); threading.Thread(target=server.serve_forever, daemon=True).start()
    get = lambda path: urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}{path}").read()
    assert json.loads(get("/api/models"))["models"] and b"modelsPage" in get("/models.js")
    rows = list(csv.DictReader(io.StringIO(get("/results/correct-first.csv").decode("utf-8-sig")))); server.shutdown(); server.server_close()
    assert rows[0]["model"] == "dark" and rows[0]["order"] == "1" and rows[0]["compared_with"] == "the other masks", rows[0]

    # where it cannot know, it says so and nothing else
    two = make("two models", ("dark", "fine"))
    assert "two models" in models.report(two)["nothing"]
    for c in list(two.cases.values())[:6]:
        j = next(j for j, m in enumerate(c["masks"]) if m["source"] == "dark")
        two.say([{"kind": "answer", "case": c["id"], "files": c["files"], "judge": c["judge"], "mask": j + 1, "place": 1, "says": "others"}])
    r = models.report(two); assert r["models"][0]["says"].startswith("Marks Crack where you say Lamella") and "In 6 of 12" in r["models"][0]["more"] and {x["from"] for x in r["models"][0]["first"]} == {"your answers"}, r
    for name, sources, n, word in (("one model", ("dark",), 12, "two or more"), ("numbers", ("pred_1", "pred_2", "pred_3"), 12, "two or more"), ("a few", ("dark", "fine", "spill"), 4, "images or more")):
        s = make(name, sources, n); r = models.report(s); assert list(r) == ["nothing"] and word in r["nothing"] and len(models.table(s)) == 1, r


def test_docs_read_well():
    """Links lead somewhere, and the pages use only the markdown that docs.js can show."""
    pages = {f.stem: f.read_text() for f in DOCS.glob("*.md")}
    listed = re.findall(r"^- \[.+?\]\((.+?)\.md\): ", pages["README"], re.M); assert sorted(listed) == sorted(set(pages) - {"README"}), "README.md is the list of pages"
    for name, text in pages.items():
        bare = FENCE.sub("", text); plain = re.sub(r"`[^`\n]+`", "x", bare)
        assert "```" not in bare and text.startswith("# ") and text.count("—") == 0, name
        odd = re.search(r"^[ \t]+\S|^[*+] |^#{4}|<\w|(?<!\*)\*(?!\*)|__|\b(simply|just)\b", plain, re.M); assert not odd, (name, odd)
        heads = re.findall(r"^#+ (.+)", bare, re.M); assert len(heads) == len(set(map(slug, heads))), f"{name} has the same heading twice"
        for to in re.findall(r"\]\(([^)]+)\)", plain):
            page, _, at = to.partition("#")
            if not to.startswith("https://"):
                assert (DOCS / page).is_file() and (not at or at in map(slug, re.findall(r"^#+ (.+)", pages[page[:-3]], re.M))), (name, to)
    assert all(f"`--object {k}` | {', '.join(f'{i} {c.lower()}' for i, c in enumerate(o['classes']))} |" in pages["your-folder"] for k, o in OBJECTS.items() if not o.get("free")), "the class numbers"
    # what the tool says about a bad file is what the page says it says
    f, (im, m) = folder("bad-files", 8, ("model_1",)), picture(shape=(60, 80))
    m[10:40, 10:40] = 2
    for k, (image, mask) in enumerate(((im, None), (None, m), (np.stack([im] * 3, -1), m), (im * 0, m), (im, m[:50]), (im, m * .3), (im, m * 4), (im, m * 0))):
        (f / f"images/c{k}.tif").write_bytes(b"hello") if image is None else save(f / f"images/c{k}.tif", image)
        (f / f"masks/model_1/c{k}.tif").unlink() if mask is None else save(f / f"masks/model_1/c{k}.tif", mask)
    table = pages["your-folder"].split("## What goes wrong")[1].split("\n## ")[0]
    said = [c["why"] for c in go(f).cases.values()]; rows = [r.split("|")[2].strip() for r in table.splitlines() if r.startswith("|")][2:]
    assert len(said) == len(rows) and all(s.startswith(r) for s, r in zip(said, rows)), [*zip(said, rows)]


class Reader:
    """Someone who follows one page in an empty folder, and types every block as it is printed. Only the ports are others, as these may be in use."""
    def __init__(self, page):
        self.page, self.here, self.running, self.out, self.text = page, TMP / "docs" / page, {}, "", (DOCS / f"{page}.md").read_text()
        self.here.mkdir(parents=True); bin = TMP / "docs-bin"; self.env = {**os.environ, "PATH": f"{bin}{os.pathsep}{os.environ['PATH']}"}
        holes = [socket.create_server(("127.0.0.1", 0)) for _ in range(3)]
        self.other = dict(zip(("8321", "8400", "9000"), (str(h.getsockname()[1]) for h in holes))) | {"0.0.0.0": "127.0.0.1", "lab-computer": "127.0.0.1"}
        [h.close() for h in holes]
        if page == "quick-start" or "sample my-images" not in self.text:  # there it comes last
            shutil.copytree(SAMPLE, self.here / "my-images")

    def ours(self, s):
        for a, b in self.other.items():
            s = s.replace(a, b)
        return s

    def heard(self):
        said = self.out + "".join(f.read_text() for f in self.here.glob("*.said"))
        return said.replace("\\", "/") if os.name == "nt" else said

    def stop(self, *which):
        for k in which or list(self.running):
            if p := self.running.pop(k, None):
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True) if os.name == "nt" else os.killpg(p.pid, signal.SIGTERM)
                p.wait(20)

    def follow(self):
        try:
            for kind, label, body in FENCE.findall(self.text):
                getattr(self, f"{kind}_")(label, body if kind == "prompt" else self.ours(body))  # a prompt is read, not run
            return self
        except BaseException as e:
            self.stop()
            raise AssertionError(f"{self.page}.md: {e!r}\n{self.heard()[-1500:]}") from e

    def sh_(self, label, body):
        if os.name != "nt":
            self.type(body, "bash", "-ec")
        elif "|| [" in body:
            pass  # for the shell of a workflow program, which is bash, also on Windows
        elif not re.search(rf"^{NAME.upper()}_\w+=", body, re.M):  # the page has a block of its own for this one. The rest is what it tells people to change
            self.type(re.sub(r"^curl ", "curl.exe ", re.sub(r" \\\n +", " ", body), flags=re.M), "powershell", "-NoProfile", "-Command")

    def powershell_(self, label, body):
        if os.name == "nt":
            self.type(body, "powershell", "-NoProfile", "-Command")

    def type(self, body, *shell):
        if "uv tool" in body or "astral.sh" in body:
            return  # installs. Done by hand, and test_package installs the same thing
        if self.page == "on-a-lab-computer":
            return  # server/try.sh follows this page, on a computer with Docker
        body = body.replace("~/", f"{self.here}/home/")  # not into the home of whoever runs the checks
        stays = next((k for k in ("receiver.py", "serve", "demo") if k in body), "page" if body.strip() in (NAME, f"{NAME} my-images") else None)
        if not stays:
            p = subprocess.run([*shell, body], cwd=self.here, env=self.env, capture_output=True, text=True, timeout=300); self.out += p.stdout + p.stderr
            assert p.returncode == 0 and '"error"' not in p.stdout, (body, p.stdout, p.stderr)
            return
        self.stop(stays)
        said = self.here / f"{len(list(self.here.glob('*.said')))}.said"
        with open(said, "w") as out:
            p = self.running[stays] = subprocess.Popen([*shell, body], cwd=self.here, env=self.env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        until(lambda: p.poll() is not None or (self.knock() if stays == "receiver.py" else "Press Ctrl-C" in said.read_text())); assert p.poll() is None, f"{body} did not start"
        if stays in ("demo", "page"):
            self.stop(stays)

    def knock(self):
        with contextlib.suppress(OSError):
            socket.create_connection(("127.0.0.1", int(self.other["9000"])), 1).close()
            return True

    def python_(self, label, body):
        f = self.here / label.removeprefix("at the end of "); assert f.suffix == ".py", f"a block of Python needs the name of its file: {label!r}"
        f.write_text((f.read_text() if f.exists() else "") + body)

    def csv_(self, label, body):
        head, *rows = body.splitlines(); there = (self.here / label).read_text().splitlines()
        assert head == there[0] and set(rows) <= set(there), (label, there)

    def json_(self, label, body):
        x = json.loads(body)
        if label == "message":
            until(lambda: x in [y["message"] for y in read_lines(self.here / "my-images/results/messages.jsonl") if y["kind"] == "message"], 180)
        elif label == "test":
            assert x == lab.TEST
        elif label == "answer":
            assert json.dumps(x, separators=(",", ":")) in self.out
        else:
            assert label == "error" and x["error"] in (HERE / "mask_inbox/lab.py").read_text(), label

    def text_(self, label, body):
        if label == "output":
            until(lambda: all(line in self.heard() for line in body.splitlines()))

    def prompt_(self, label, body):
        """For a coding agent. The commands and pages it names must exist."""
        there = {f.stem for f in DOCS.glob("*.md")}; named = set(re.findall(r"grounded docs ([\w-]+)", body)) | {w for line in re.findall(r"^Read (.+)\.$", body, re.M) for w in re.split(r", | and ", line)}
        assert named and named <= there, named - there
        assert re.search(r"uv tool install .*", body)[0] in (DOCS / "quick-start.md").read_text(), "another install command than in the quick start"


def test_docs_run():
    """Every code block in the docs, run as printed."""
    if not all(map(shutil.which, ("powershell" if os.name == "nt" else "bash", "curl", "uv"))):
        return print("    skipped: needs bash or PowerShell, curl and uv")
    (TMP / "docs-bin").mkdir(); (TMP / "docs-bin/tool.py").write_text(f"import sys, webbrowser\nsys.path.insert(0, {str(HERE)!r})\nwebbrowser.open = lambda *a: True\nif __name__ == '__main__':\n    from mask_inbox.cli import main\n    sys.exit(main())\n")
    (TMP / f"docs-bin/{NAME}.cmd").write_text(f'@"{sys.executable}" "{TMP}\\docs-bin\\tool.py" %*\n') if os.name == "nt" else None
    (TMP / "docs-bin" / NAME).write_text(f'#!/bin/sh\nexec "{sys.executable}" "{TMP}/docs-bin/tool.py" "$@"\n'); (TMP / "docs-bin" / NAME).chmod(0o755)
    readers_ = {f.stem: Reader(f.stem) for f in DOCS.glob("*.md")}
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        done = [pool.submit(r.follow) for r in readers_.values()]
    try:
        [d.result() for d in done]
        r = readers_["sending-images"]
        rows = lambda: {x["case"] for x in csv.DictReader(open(r.here / "cases/results/decisions.csv"))}
        until(lambda: rows() == {"grid3", "grid4"})
        assert {f.parent.name for f in (r.here / "cases/masks").glob("*/grid3.tif")} == {"model_1", "model_3"} and len(list((r.here / "cases/replaced").rglob("*.tif"))) == 3
        r = readers_["writing-a-judge"]; r.sh_("", f"{NAME} check-judge my_judge.py:my_judge"); assert "count as real" in r.out
        r = readers_["your-folder"]; np.save(r.here / "from-my-program.npy", np.array([[0, .4], [.5, .9]]))
        subprocess.run([sys.executable, "convert.py"], cwd=r.here, check=True); assert tifffile.imread(r.here / "my-images/masks/model_1/grid1.tif").tolist() == [[0, 0], [1, 1]]
        # the receiver does the right thing with a repeat and with an old version
        r = readers_["receiving-decisions"]; message = lambda v: {"event": "needs_person", "case": "img_0022", "version": v, "outcome": "review", "mask": None, "next_step": None}
        secret, box = (r.here / "secret.txt").read_text().strip(), Store(r.here / "other", create=True); box = lab.Outbox(box, f"http://127.0.0.1:{r.other['9000']}/decisions", {"secret": secret, "old": []})
        assert [box.send(m)[1] for m in (*map(message, (3, 3, 2, 1, 4)), lab.TEST, lab.TEST)] == [204] * 7 and "A test message arrived" in r.heard() and all(m["event"] != "test" for m in json.loads((r.here / "last_messages.json").read_text()).values())
        # nobody else can send it a decision: no signature, a wrong one, or a real message that is sent again much later
        box.signs = None; unsigned = box.send(message(9))[1]; box.signs = {"secret": "whsec_" + "A" * 40, "old": []}; wrong = box.send(message(9))[1]; box.signs["secret"] = secret
        time_ = time.time; time.time = lambda: time_() - 400
        try: late = box.send(message(9))[1]
        finally: time.time = time_
        assert unsigned == wrong == late == 401
        assert re.findall(r"^img_0022 version (\d)", r.heard(), re.M) == ["1", "3", "4"] and json.loads((r.here / "last_messages.json").read_text())["img_0022"]["version"] == 4
    finally:
        [r.stop() for r in readers_.values()]


def test_package():
    """What gets installed is complete, has nothing in it that should stay here, and works far from the repository."""
    about = tomllib.loads((HERE / "pyproject.toml").read_text())["project"]
    assert about["name"] == NAME and list(about["scripts"]) == [NAME], "the working name is not the same everywhere"
    for script in ("run.py", "test_app.py", "make_sample.py", "judge_numbers.py", "demo/build.py"):
        head = (HERE / script).read_text(encoding="utf-8")
        assert json.loads(re.search(r"# dependencies = (.*)", head)[1]) == about["dependencies"] and f'# requires-python = "{about["requires-python"]}"' in head, script
    if not shutil.which("uv"):
        return print("    skipped the rest: uv is not here")
    opened = lambda p: next(line for line in p.stdout if "open at" in line).split()[-1]
    uv = lambda *a: subprocess.run(["uv", *map(str, a)], check=True, capture_output=True, text=True)
    uv("build", HERE, "--out-dir", TMP / "dist")  # the archive first, and the wheel from that
    wheel, = (TMP / "dist").glob("*.whl")
    with zipfile.ZipFile(wheel) as z:
        names = [n for n in z.namelist() if ".dist-info/" not in n]
        assert all(n.startswith("mask_inbox/") for n in names), names
        assert z.read("mask_inbox/judgement.py") == (HERE.parent / "interface/judgement.py").read_bytes()
        for f in (HERE / "mask_inbox").rglob("*"):
            assert f.is_dir() or "__pycache__" in f.parts or f.name == ".DS_Store" or f.relative_to(HERE).as_posix() in names, f"{f} is not in the package"
        assert not [n for n in names if "split" in n or "key" in n]
    assert not (HERE / "mask_inbox/judgement.py").exists(), "a second copy of the checker"
    (TMP / "far").mkdir(); uv("venv", "--python", sys.executable, TMP / "venv"); uv("pip", "install", "--python", TMP / "venv", wheel)
    tool = TMP / "venv" / ("Scripts" if os.name == "nt" else "bin") / NAME
    out = subprocess.run([tool, "run", folder("far away", 2), "--object", "lamella"], cwd=TMP / "far", capture_output=True, text=True); assert out.returncode == 0, out
    out = subprocess.run([tool, "run", organisers(TMP / "from the organisers"), "--ranking"], cwd=TMP / "far", capture_output=True, text=True); assert out.returncode == 0 and len((TMP / "from the organisers/results/ranking.csv").read_text().splitlines()) == 20, out
    p = begin([tool, "demo", "--no-browser", "--port", "0"], cwd=TMP / "far")
    try:
        address = p.stdout.readline().split()[-1]; assert address.endswith("/sample/"), address
        assert b"app.js" in urllib.request.urlopen(address).read()
        docs = address.replace("sample/", "docs"); assert b"docs.js" in urllib.request.urlopen(docs).read()  # sent on to docs/
        for f in DOCS.iterdir():
            assert urllib.request.urlopen(f"{docs}/{f.name}").read() == (judges.page(f.read_text(encoding="utf-8")).encode() if f.suffix == ".md" else f.read_bytes()), f.name
        state = lambda: json.loads(urllib.request.urlopen(address + "api/state").read())["run"]
        until(lambda: state()["status"] != "running", 300)
        assert (state()["status"], state()["done"]) == ("finished", 24), state()
        there = pathlib.Path(state()["results"]); assert there.is_dir() and "Nothing from the sample is kept." in ctrl_c(p) and p.returncode == 0 and not there.exists()
        # the same on somebody's own folder. An answer is on disk before the page hears yes, so it is there also after a crash
        shutil.copytree(SAMPLE, TMP / "theirs"); p = begin([tool, "serve", TMP / "theirs", "--object", "lamella", "--no-browser", "--port", "0"], cwd=TMP / "far"); address = opened(p)
        until(lambda: state()["done"] == 20, 300); c = json.loads(urllib.request.urlopen(address + "api/state").read())["cases"][0]
        said = {"kind": "decision", "case": c["id"], "files": c["files"], "judge": c["judge"], "outcome": "reject", "next_step": "image again"}
        urllib.request.urlopen(urllib.request.Request(address + "api/say", json.dumps({"lines": [said]}).encode(), {"Content-Type": "application/json"})).read(); p.kill(); p.wait(20)
        p = begin([tool, "view", TMP / "theirs/results", "--no-browser", "--port", "0"], cwd=TMP / "far"); address = opened(p)
        assert json.loads(urllib.request.urlopen(address + "api/state").read())["cases"][0]["said"]["outcome"] == "reject"; assert "Everything you decided is saved." in ctrl_c(p)
    finally:
        p.kill(); p.wait(20)
    assert not list((TMP / "far").iterdir()), "it left something in the folder it was started from"


def test_limits():
    """The page draws limits only where the judge has them on the score."""
    f = folder("limits", 1); c = go(f).cases["c0"]
    assert set(c["cuts"]) == set(judging.MODES) and all(a > b for a, b in c["cuts"].values())
    assert go(folder("limits-one", 1, ("m",))).cases["c0"]["cuts"] is None
    body = "def judge(*a): return good(*a)\njudge.cuts = {'cautious': (.9, .1), 'balanced': (.8, .2), 'lenient': (.7, .3)}\n"
    assert go(f, TMP / "r-limits", spec=judge_file("limits", body)).cases["c0"]["cuts"]["lenient"] == [.7, .3]
    fails(lambda: judging.load_judge(judge_file("limits2", body.replace(".9", ".5"))), "wrong order")


def test_says_so_for_other_models():
    """The limits for Accept were set on the masks we were given. With anyone else's masks the page says so. Not for what we tested, and not for a judge of their own."""
    f = folder("others", 1); s = go(f); assert s.run["other_models"] is True
    app = App(); app.show(f / "results"); assert app.state(0, None)["run"]["other_models"] is True
    assert go(f, TMP / "r-theirs", spec=judge_file("theirs", "def judge(*a): return good(*a)\n")).run["other_models"] is False
    assert go(SAMPLE, TMP / "r-sample-others", spec="sample").run["other_models"] is False
    for name, object, says in (("CryoET001", "vesicle", False), ("grid1", "vesicle", True), ("grid1", "placenta", "placenta" not in judges.card(judges.DEFAULT)["holds"])):  # the card of the judge says where its limits held
        g = TMP / f"set-{name}-{object}"; im, m = picture()
        save(g / f"image/{name}.tif", im); [save(g / f"segmentations/{name}_pred_{k}.tif", m) for k in range(3)]
        assert go(g, object=object).run["other_models"] is says, (name, object)


def test_the_judges_that_come_along():
    """One line names the judge of the tool. Its numbers are on its card, and the docs show them. With another judge, images are judged again and decisions stay."""
    page = (DOCS / "what-it-cannot-do.md").read_text(encoding="utf-8"); marks = (judges.cards.HOW, judges.cards.OWN); assert all(page.count("\n" + m) == 1 for m in marks) and judges.DEFAULT in judges.names()
    for name in judges.names():
        card, out = judges.card(name), judges.page(page, name); m = card.get("measured", {}).get("lamella"); assert card["name"] == name and card["date"] and card["how"] and set(card["holds"]) <= set(OBJECTS) and not any(k in out for k in marks) and f"uses now, {name}" in out
        assert not m or f"| {m['accepted']} of {m['images']} (" in out and f"{m['bad']} of {m['accepted']} (" in out, (name, m)
        for object, image, masks in judge_cases():
            r = judges.load(name)(image, [m.copy() for m in masks], object); odd = [x for x in (r["why"], *(p["reason"] for m in r["masks"] for p in m["pillars"].values() if p)) if re.search(judges.plain.ODD, x, re.I)]
            assert not odd, f"{name} says what people do not understand: {odd[0]} Add it to judge/plain.py"
    assert judges.page(page, "my_judge").count(judges.cards.THEIRS) == 2 and "Not measured" in judges.cards.how({"name": "x"})
    f = folder("other-judge", 2); s = go(f, spec="v5"); assert s.run["judge"]["name"] == "v5" and not s.run["placeholder_scores"]
    s.say([{"kind": "decision", "case": "c0", "files": s.cases["c0"]["files"], "judge": s.cases["c0"]["judge"], "outcome": "accept", "mask": 2}]); was = s.cases["c0"]["judge"]
    s = go(f); assert s.run["judge"]["name"] == judges.DEFAULT and s.cases["c0"]["judge"] != was and s.said()["c0"]["outcome"] == "accept" and any("Before it was v5" in n for n in s.run["notes"]), s.run["notes"]
    assert not any("Before it was" in n for n in go(f).run["notes"]), "said once"
    out = subprocess.run([sys.executable, HERE / "run.py", "docs", "what-it-cannot-do"], capture_output=True, text=True, encoding="utf-8"); assert f"uses now, {judges.DEFAULT}" in out.stdout, out


def judge_cases():
    """Small images for comparing two judges, (object, image, masks), with one, two and more masks, and things that go wrong in real ones."""
    rng = np.random.default_rng(3)
    im, m = picture(shape=(203, 301)); m[12:30, 200:290] = 4; m[95:99, 50:90] = 3; m[5:7, 5:8] = 2  # odd sizes, and every class
    def worse(m, k):  # shifted, with a hole and a loose piece, so every mask is wrong in its own way
        out = np.roll(m, k, 1); out[40 + 3 * k:50 + 4 * k, 60:60 + 9 * k] = 0; out[-8:-4, 9 * k:9 * k + 3] = m.max(); return out
    flat = [worse(m, k) for k in range(5)]; flat[1][:10] = 0  # only this one has its lamella in one piece
    flat[4][flat[4] == 3] = 2; alone = flat[3].copy(); alone[60:64, 70:110] = 3  # one without a crack, and one with a crack that no other mask has
    zz, yy, xx = np.mgrid[:21, :65, :78]; balls = sum((2 * (zz - z)) ** 2 + (yy - y) ** 2 + (xx - x) ** 2 < r * r for z, y, x, r in ((8, 20, 20, 13), (12, 45, 50, 15), (10, 15, 60, 8))) > 0
    deep = [np.roll(balls, (k // 2, k, -k), (0, 1, 2)).astype(np.uint8) for k in range(7)]; deep[2][:, 30:34, 5:9] = 1; deep[4][12:] = 0; deep[6][:] = 1  # one that is all marked
    volume = rng.normal(90, 14, balls.shape) + 50 * balls
    for object, image, masks in (("lamella", im, [*flat, alone]), ("vesicle", volume.astype(np.float32), deep), ("placenta", volume.clip(0, 255).astype(np.uint8), deep), ("other", im, [*flat, alone]), ("other", volume.astype(np.float32), deep)):
        for some in (masks[:1], masks[3:4], masks[1:3], masks[:3], masks[2:6], masks[:5], masks, [masks[0]] * 3):
            yield object, image, some
    yield "lamella", im.astype(np.uint16) * 200, flat[:3]


def compare(a, b, what, maps=True):
    """Two judges gave the same: verdicts, scores, what the reasons score and, if asked, the maps. The sentences may differ."""
    near = lambda x, y: (x is None) == (y is None) and (x is None or abs(x - y) < 1e-5)
    assert a["verdict"] == b["verdict"], (what, a["verdict"], b["verdict"])
    for x, y in zip(a["masks"], b["masks"], strict=True):
        assert near(x["rank_score"], y["rank_score"]) and near(x["quality"], y["quality"]), (what, x["rank_score"], y["rank_score"], x["quality"], y["quality"])
        assert not maps or x["map"] is None is y["map"] or np.allclose(x["map"], y["map"], atol=1e-3), (what, "the map")
        for k in x["pillars"]:
            assert near(*(p[k] and p[k]["score"] for p in (x["pillars"], y["pillars"]))), (what, k, x["pillars"][k], y["pillars"][k])


def test_connect_page():
    """The page "Connect your lab": turn it on, set and change the address, try it. Nothing that waits is lost, and nothing is sent to two addresses."""
    f, app = folder("connect", 3), App(judge_file("says yes", "def judge(*a): return good(*a)\n")); server = serve(app, 0); port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(path, body=None, **headers):
        h = http.client.HTTPConnection("127.0.0.1", port, timeout=40)
        h.request("POST" if body is not None else "GET", path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json", **{k.replace("_", "-"): v for k, v in headers.items()}})
        r = h.getresponse(); return r.status, json.loads(r.read())
    ends = lambda: ask("/api/lab")[1]
    address = lambda to: ask("/api/address", {"address": to})
    say = lambda id, **d: app.store.say([{"kind": "decision", "case": id, "files": app.store.cases[id]["files"], "judge": app.store.cases[id]["judge"], **d}])
    no, new = {"outcome": "reject", "next_step": "segment again"}, {"outcome": "reject", "next_step": "image again"}
    a, b = Receiver(), Receiver()
    lab.note(None)  # what other checks left
    # off: the page offers the folder that is open. What was judged and decided stays
    assert ends() == {"on": False, "folder": "", "object": None, "decided": 0, "was": None, "loop": True, "suggest": str(pathlib.Path.home() / "lab-images")} and ask("/api/send-sample", {})[0] == 400 and address(a.url)[0] == 400 == ask("/api/test", {})[0] == ask("/api/secret", {})[0]
    app.open(f, "lamella"); app.runner.thread.join(); say("c0", **no); before = {id: c["files"] for id, c in app.store.cases.items()}
    assert ends()["folder"] == str(f.resolve()) and address(a.url)[0] == 400 and not lab.keeps(f.resolve() / "results").exists()
    (TMP / "mine/data").mkdir(parents=True)
    for bad in ({"folder": str(TMP / "mine"), "object": "lamella"}, {"folder": "here", "object": "lamella"}, {"folder": str(f), "object": "spoon"}): assert ask("/api/connect", bad)[0] == 400, bad
    assert not app.door and app.store.run["status"] == "finished" and ask("/sample/api/connect", {"folder": str(f), "object": "lamella"})[0] == 400
    with contextlib.closing(lab.Lock(f / "results/.notify.lock")): assert ask("/api/connect", {"folder": str(f), "object": "lamella"})[0] == 400 and not app.door      # another window has it
    assert ask("/api/connect", {"folder": str(f), "object": "lamella"})[0] == 200 == ask("/api/connect", {"folder": str(f), "object": "lamella"})[0], "once more changes nothing"
    assert {id: c["files"] for id, c in app.store.cases.items()} == before and app.store.said("c0")["c0"]["outcome"] == "reject"
    # no address yet: the messages wait, and no notice says that something is wrong
    until(lambda: ends()["waiting"] == 3); assert ends()["to"] is ends()["trouble"] is app.state(0, None)["run"]["lab"] is None
    # another website cannot turn it on, read it, or change where decisions go. Nor can a form, which needs no permission to send text
    for path, body in (("/api/lab", None), ("/api/connect", {}), ("/api/address", {"address": b.url}), ("/api/address", {}), ("/api/test", {}), ("/api/secret", {}), ("/api/secret", {"new": True}), ("/api/let-in", {"where": "network"}), ("/api/new-key", {}), ("/api/keep-out", {}), ("/api/outer", {"address": b.url}), ("/api/leave", {})):
        for h in ({"Origin": "http://evil.example"}, {"Origin": "null"}, {"Origin": f"http://127.0.0.1:{port + 1}"}, {"Host": f"evil.example:{port}"}): assert ask(path, body, **h)[0] == 403, (path, h)
        assert body is None or ask(path, body, Content_Type="text/plain")[0] == 400
    second = listen(app, "127.0.0.1:0", "open sesame"); threading.Thread(target=second.serve_forever, daemon=True).start()
    assert post(second.server_address[1], [], None, "/api/address", Authorization="Bearer open sesame")[0] == 404 and ends()["to"] is None; second.shutdown()
    for bad in ("lab.example", "ftp://lab.example", "http://lab example/HIDDEN", "http://lab.example:99999/HIDDEN", "http://lab.example/\nHIDDEN", "http://lab.example/" + "x" * 2000):
        code, said = address(bad); assert code == 400 and "HIDDEN" not in said["error"] and "example" in said["error"], (bad, said)
    # an address that is down, then another one. What waits goes there, and the first hears nothing
    assert address(a.url)[0] == 200; until(lambda: ends()["trouble"]); x = ends(); assert "no program is listening" in x["trouble"] and x["to"] == f"http://127.0.0.1:{a.port}" and x["waiting"] == 3 and not x["sent"]
    file = lab.keeps(app.store.path); assert a.url in file.read_text() and (os.name == "nt" or file.stat().st_mode & 0o77 == 0 == file.parent.stat().st_mode & 0o77)
    b.up(); address(b.url); until(lambda: not ends()["waiting"], 5); assert len(b.got) == 3 and not ends()["trouble"]; agree(f / "results", b.got)   # at once, not after the pause of the old one
    # the new one is refused a message: changed back, the first gets only that one
    b.code = 500; say("c1", **no); until(lambda: ends()["trouble"] == "answers with error 500 to the message about c1"); b.got.clear(); a.up(); address(a.url); until(lambda: not ends()["waiting"], 5)
    assert [(m["case"], m["version"]) for m in a.got] == [("c1", 2)]; agree(f / "results", [*a.got, *(x["message"] for x in read_lines(f / "results/messages.jsonl") if x["kind"] == "message" and x["message"]["case"] != "c1")])
    # changed while a message is on its way. The old one says yes: it is not sent again. It says no: the new one gets it, at once
    for code, gets in ((200, 0), (500, 1)):
        a.got.clear(); b.got.clear(); a.code, a.slow, b.code = code, 1, 200; say("c2", **(no if gets else new)); until(lambda: a.got); address(b.url)
        until(lambda: not ends()["waiting"], 5); assert (len(a.got), len(b.got)) == (1, gets), (code, a.got, b.got); address(a.url)
    a.code, a.slow = 200, 0
    # taken away: decisions wait, and only the newest is sent once there is an address again, also when the tool was off in between
    assert address("")[0] == 200 and "HIDDEN" not in file.read_text() and ends()["to"] is None; a.got.clear(); b.got.clear()
    say("c1", outcome="accept", mask=1); until(lambda: ends()["waiting"] == 1); say("c1", **new); until(lambda: app.outbox.last["c1"]["message"]["next_step"] == "image again"); assert not a.got and ask("/cases/c1")[1]["outcome"] == "reject"
    app.close(); again = App(app.spec); again.serve(f, "lamella"); time.sleep(1); assert not a.got and len(again.outbox.waiting) == 1 and not again.outbox.to
    again.notify(a.url); until(lambda: not again.outbox.waiting); assert [(m["case"], m["version"], m["next_step"]) for m in a.got] == [("c1", 4, "image again")]; again.close()
    # started again, it knows the address. One from the command wins, is not saved, and cannot be changed on the page
    again = App(app.spec); again.serve(f, "lamella"); assert again.outbox.to.endswith(str(a.port)) and not again.given; again.close()
    app.serve(f, "lamella", notify=b.url); assert ends()["given"] and ends()["to"].endswith(str(b.port)) and address(a.url)[0] == address("")[0] == 400 and a.url in file.read_text()
    b.got.clear(); app.close(); app.serve(f, "lamella"); assert ends()["to"].endswith(str(a.port))
    # a test is marked as one, is no news about any case, and says what came back
    made = (f / "results/messages.jsonl").read_bytes(); a.got.clear(); test = lambda to=a.url: (address(to), ask("/api/test", {})[1])[1]
    x = test(); assert (x["trouble"], x["status"]) == (None, 200) and a.got == [lab.TEST] and lab.TEST["event"] == "test" and not (lab.TEST["outcome"] or lab.TEST["case"] or lab.TEST["mask"] or lab.TEST["version"])
    for code, words in ((500, "error 500"), (302, "error 302"), (404, "error 404")): a.code = code; x = test(); assert x["status"] == code and words in x["trouble"]
    hangs = socket.create_server(("127.0.0.1", 0)); lab.WAIT = 1; x = test(f"http://127.0.0.1:{hangs.getsockname()[1]}/HIDDEN"); lab.WAIT = 20; hangs.close()  # takes the call and never answers
    assert "within 20 seconds" in x["trouble"] and .9 < x["seconds"] < 4 and "HIDDEN" not in json.dumps(x)
    assert "no program" in test("http://127.0.0.1:9/HIDDEN")["trouble"] and "cannot find" in test("http://nobody.invalid/HIDDEN")["trouble"] and "HTTPS" in test(a.url.replace("http:", "https:"))["trouble"]
    a.code = 200; test(); assert (f / "results/messages.jsonl").read_bytes() == made and ends()["to"].endswith(str(a.port)), "a test left a trace"
    # it comes back: a test that arrives ends the waiting
    a.code = 500; say("c2", outcome="accept", mask=2); until(lambda: ends()["trouble"]); a.code = 200; app.outbox.later = {"c2": (time.monotonic() + 60, 60, "x")}; test(); until(lambda: not ends()["waiting"], 5)
    # the examples work as they are printed, and the page sees them come in. The one in Python also waits for the decision
    here = TMP / "example"; here.mkdir(); im, m = picture(9); save(here / "image.tif", im); save(here / "mask.tif", m); x = ends()["examples"]["here"]; (here / "send.py").write_text(x["send"]["python"]); (here / "ask.py").write_text(x["ask"]["python"])
    for cmd in ([sys.executable, "send.py"], *([["bash", "-ec", x["send"]["curl"]]] if os.name != "nt" and shutil.which("curl") else [])):
        seen = len(read_lines(f / "results/seen.jsonl")); out = subprocess.run(cmd, cwd=here, capture_output=True, text=True); assert "my-image" in out.stdout and "rue" in out.stdout, out
        assert ends()["arrived"]["case"] == "my-image" and len(read_lines(f / "results/seen.jsonl")) > seen
    out = subprocess.run([sys.executable, "ask.py"], cwd=here, capture_output=True, text=True, timeout=30); assert out.stdout == "my-image accept model_1\n", out
    if os.name != "nt" and shutil.which("curl"): out = subprocess.run(["bash", "-ec", f"{x['try']}; {x['ask']['curl']}"], capture_output=True, text=True); assert "It works." in out.stdout and out.stdout.count('"case":"my-image"') == 2, out
    until(lambda: (ends()["sent"] or {}).get("case") == "my-image"); log = ends()["log"]; ways = [x["way"] for x in log if x["case"] == "my-image"]  # it was sent twice: one line, or two if a second passed between them
    assert len(log) == 8 and ways.count("out") == 1 and ways[-1] == "in" and log == sorted(log, key=lambda x: x["time"], reverse=True), log
    # nowhere but in that one file
    assert "HIDDEN" not in json.dumps([ends(), app.state(0, None)]) + "".join(p.read_text(errors="replace") for p in f.rglob("*") if p.is_file() and p.stat().st_size)
    app.close(); app.door = None; file.write_text("{"); fails(lambda: app.serve(f, "lamella"), "cannot be read"); assert not app.door; file.unlink(); app.serve(f, "lamella", notify=b.url); app.close()
    for r in (a, b): r.server.shutdown(); r.server.server_close()
    server.shutdown(); server.server_close()


def genuine(secret, headers, body):
    """Is it signed as the Standard Webhooks spec says? Written here from the spec, and not with the tool's own code."""
    import base64, hashlib, hmac
    want = hmac.new(base64.b64decode(secret.removeprefix("whsec_")), f"{headers['webhook-id']}.{headers['webhook-timestamp']}.{body}".encode(), hashlib.sha256).digest()
    return abs(time.time() - int(headers["webhook-timestamp"])) < 30 and "v1," + base64.b64encode(want).decode() in headers["webhook-signature"].split(" ")


def test_send_a_sample():
    """"Send a sample image for me": a real upload for every kind of object, and the page hears of the decision and of who asked. The loop is offered only where it is."""
    from mask_inbox import server as web
    for kind, numbers in (("lamella", None), ("lamella", {"5": "Lamella", "6": "Crack"}), ("vesicle", None), ("placenta", None), ("other:Nucleus", None), ("other:Nucleus", {"300": "Nucleus"})):
        f = TMP / f"try-{kind[:5]}-{len(numbers or {})}"; app = App("built-in"); server = serve(app, 0); port = server.server_address[1]; threading.Thread(target=server.serve_forever, daemon=True).start()

        def ask(path, body=None, **headers):
            h = http.client.HTTPConnection("127.0.0.1", port, timeout=60); h.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), {"Content-Type": "application/json", **headers}); a = h.getresponse(); return a.status, json.loads(a.read())
        ends = lambda: ask("/api/lab")[1]
        for path in ("/api/send-sample", "/api/loop"): assert ask(path, {}, Origin="http://evil.example")[0] == 403 and not app.loop
        code, said = ask("/api/connect", {"folder": str(f), "object": kind, "numbers": numbers}); assert code == 200, said
        x = ends(); assert x["arrived"] is x["heard"] is x["told"] is x["contact"] is None
        code, said = ask("/api/send-sample", {}); assert code == 200, (kind, numbers, said)
        until(lambda: ends()["heard"], 60); x = ends(); assert x["heard"]["case"] == x["arrived"]["case"] == "sample-1" and x["theirs"] is x["told"] is x["contact"] is None and app.store.cases["sample-1"]["status"] == "done", (kind, numbers, app.store.cases)
        assert ask("/cases")[0] == 200 and ends()["told"] is None and ask("/decisions?after=0")[0] == 200; x = ends(); assert x["contact"] and not x["theirs"] and bool(x["told"]) == (x["heard"]["event"] == "decided"), "only a decision counts as one"
        if kind == "lamella" and not numbers: [ask("/api/send-sample", {}) for _ in range(2)]; until(lambda: len(app.outbox.since(0)["decisions"]) == 3, 60); assert app.outbox.last["sample-3"]["message"]["outcome"] == "reject"
        app.close(); server.shutdown(); server.server_close()
    was, web.LOOP = web.LOOP, TMP / "no loop"; app = App("built-in"); assert app.ends(1)["loop"] is False; fails(app.play, "not here"); web.LOOP = was
    at = app.play(); assert at == app.play() and b"<canvas" in (page := urllib.request.urlopen(at, timeout=20).read()) or b"<svg" in page; app.close(); until(lambda: app.loop[0].poll() is not None)


def test_the_page_knows_the_lab():
    """The prompt to copy is about the tool that runs. The page sees what the lab's software does, and not only its own sample. After a restart one click goes on, and nothing opens before that click."""
    from mask_inbox import server as web
    web.FROM["network"] = "127.0.0.1"; f, spec = TMP / "knows", judge_file("knows", "def judge(*a): return good(*a)\n")

    def begin_():
        app = App(spec); server = serve(app, 0); threading.Thread(target=server.serve_forever, daemon=True).start(); return app, server, server.server_address[1]

    def ask(path, body=None, p=None, **headers):
        h = http.client.HTTPConnection("127.0.0.1", p or port, timeout=40); h.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), {"Content-Type": "application/json", **headers}); a = h.getresponse(); return a.status, json.loads(a.read())
    lab.note(None); app, server, port = begin_(); ends = lambda: ask("/api/lab")[1]
    assert ends()["was"] is None and ask("/api/go-on", {})[0] == ask("/api/prompt", {"where": "here"})[0] == 400 and ask("/api/go-on", {}, Origin="http://evil.example")[0] == 403
    assert ask("/api/connect", {"folder": str(f), "object": "lamella", "numbers": {"1": "Platinum", "2": "Lamella", "7": "Crack"}})[0] == 200
    # the prompt: the docs' own text, with the facts of this tool in it
    general = (HERE / "mask_inbox/docs/coding-agent.md").read_text(encoding="utf-8"); said = ask("/api/prompt", {"where": "here"})[1]["prompt"]
    assert all(x in said for x in (f"http://127.0.0.1:{port} ", str(f.resolve()), "In the images: Lamella", "7 is Crack", "It needs no key")) and all(part in general for part in said.split("\n\n") if not part.startswith("THE TOOL RUNS")) and said.count("THE TOOL RUNS ALREADY") == 1 and len(said) > 3000
    assert ask("/api/prompt", {"where": "network"})[0] == 400; key = ask("/api/let-in", {"where": "network"})[1]["key"]; q = app.second.server_address[1]; assert "Save" not in said and ask("/api/prompt", {"where": "else"})[0] == 400
    ask("/api/outer", {"address": "https://masks.lab.example"}); said = ask("/api/prompt", {"where": "else"})[1]["prompt"]; assert "https://masks.lab.example " in said and key[:8] in said and key not in said and f"{NAME.upper()}_KEY" in said and f":{q}" in ask("/api/prompt", {"where": "network"})[1]["prompt"]
    # whose image it was, and whether the lab's software got a decision
    ask("/api/send-sample", {}); until(lambda: ends()["heard"]); x = ends(); assert x["arrived"]["case"] == "sample-1" and x["theirs"] is x["told"] is None
    good = {"Authorization": f"Bearer {key}"}; m = upload(1)
    assert post(q, m, "sample-1", **good)[0] == 202; x = ends(); assert x["theirs"]["case"] == "sample-1" and x["contact"], "a sample's name that the lab uses is the lab's"
    assert post(q, upload(1)[:1], "bad", **good)[0] == 400 and "no mask" in ends()["refused"]["why"] and post(q, m, "sample-1", **good)[0] == 202 and ends()["refused"] is None, "the page says what went wrong, until it goes right"
    until(lambda: app.store.cases["sample-1"]["status"] == "done"); assert ask("/cases/sample-1", p=q, **good)[1]["event"] == "decided"; x = ends(); assert x["told"]["case"] == "sample-1" and x["told"]["outcome"] == "accept"
    # closed and started again without a folder
    app.note(); app.close(); server.shutdown(); server.server_close(); assert not listens(q); text = (lab.keeps("").parent / "last.json").read_text(); assert key not in text and app.way_in is None and "hash" not in text
    app, server, port = begin_(); y = ends(); assert not y["on"] and y["was"] == {"folder": str(f.resolve()), "called": "Lamella", "since": x["since"], "contact": x["contact"]} and not listens(q) and post(port, m)[0] == 503, "nothing opens by itself, and the lab's software is told to try again"
    assert ask("/api/go-on", {})[0] == 200 and ask("/cases", p=q, **good)[0] == 200; y = ends(); assert y["on"] and all(y[k] == x[k] for k in ("folder", "numbers", "since", "told", "theirs"))
    # another folder: still connected since then. Disconnected: forgotten. A folder that is gone is not made anew
    assert ask("/api/connect", {"folder": str(TMP / "knows-2"), "object": "lamella"})[0] == 200 and ends()["since"] == x["since"]; assert ask("/api/leave", {})[0] == 200 and ends()["was"] is None
    ask("/api/connect", {"folder": str(TMP / "knows-2"), "object": "lamella"}); app.close(); server.shutdown(); server.server_close(); shutil.rmtree(TMP / "knows-2"); app, server, port = begin_(); code, said = ask("/api/go-on", {}); assert code == 400 and "cannot be found" in said["error"] and not (TMP / "knows-2").exists()
    (lab.keeps("").parent / "last.json").write_text('{"folder": 3}'); assert ends()["was"] is None; lab.note(None); app.close(); server.shutdown(); server.server_close()
    # with a command, the command says it each time
    app = App(spec); app.serve(f, "lamella", notify="http://127.0.0.1:9/x"); assert lab.last() is None; app.close(); web.FROM["network"] = "0.0.0.0"


def test_decisions_wait_in_order():
    """The lab's program is down while decisions are made. When it is back, each comes once, in the order they were made."""
    r = Receiver(); app, port, f = lab_app("in-order", r.url, judge_file("in order", "def judge(*a): return good(*a)\n"))
    for i in (3, 1, 4, 0, 2): post(port, upload(i)); until(lambda: f"c{i}" in app.outbox.last)
    until(lambda: app.outbox.trouble); time.sleep(3.5); r.up(); until(lambda: not app.outbox.waiting, 30); assert [m["case"] for m in r.got] == ["c3", "c1", "c4", "c0", "c2"], [m["case"] for m in r.got]
    app.close(); r.server.shutdown(); r.server.server_close()


def test_whose_upload_it_was():
    """Asked right after the 202, the page knows of the upload, also while another thread reads the same news. And a sample stays a sample if moving it in fails the first time."""
    s = Store(TMP / "whose", create=True); add_lines(s.path / "seen.jsonl", [{"time": results.now(), "kind": "came", "case": "a", "posted": True}]); real, reads = results.read_lines, threading.Event()

    def slow(f, *a): reads.set(); time.sleep(.4); return real(f, *a)
    results.read_lines = slow
    try: other = threading.Thread(target=s.listen); other.start(); reads.wait(5); s.listen(); assert [x["case"] for x in s.arrived] == ["a"], "it did not wait for the one who reads"; other.join()
    finally: results.read_lines = real; s.approved.stop()
    app, port, f = lab_app("whose lab", None, judge_file("whose", "def judge(*a): return good(*a)\n")); was = Runner.came

    def once(self, id): Runner.came = was; raise OSError("made up")
    for send, whose in ((lambda: app.send_sample(port), "here"), (lambda: post(port, upload(3), "mine"), True)):
        Runner.came = once; send(); until(lambda: app.ends(1)["arrived"] and app.ends(1)["arrived"]["posted"] == whose, 20); x = app.ends(1)["theirs"]; assert (x and x["case"]) == (None if whose == "here" else "mine"), x
    time.sleep(2.5); assert sorted(x["case"] for x in app.store.arrived) == ["mine", "sample-1"], "each is counted once"; app.close()


def test_changed_while_it_runs():
    """An update under a running tool: the workers have the new judge, and the run expects the old. It stops and says so."""
    f, spec = folder("changed", 1), judge_file("changes", "def judge(*a): return good(*a)\n"); s = Store(f / "results", create=True); run = Runner(s, f, "lamella", spec, 1)
    run.judge = {**run.judge, "version": "before"}; run.start(); run.thread.join(60); assert s.run["status"] == "failed" and "Start the tool again" in s.run["error"], s.run


def test_standard_webhooks():
    """Messages follow https://github.com/standard-webhooks/standard-webhooks/blob/main/spec/standard-webhooks.md"""
    r = Receiver(); r.up(); r.code = 500; app, port, f = lab_app("signed", r.url, judge_file("fine", "def judge(*a): return good(*a)\n")); store = app.store
    post(port, upload(1), "a"); until(lambda: len(r.raw) > 1); one, two = r.raw[:2]
    assert one[0]["webhook-id"] == two[0]["webhook-id"] and one[1] == two[1] and re.fullmatch(r"msg_\w{32}", one[0]["webhook-id"]) and r.got[0]["case"] == "a", "a repeat is the same message"
    # the secret is shown once. A new one takes over, and for a day the old one signs too, so nothing is lost meanwhile
    old = app.reveal(); assert re.fullmatch(r"whsec_[A-Za-z0-9+/]{43}=", old) and genuine(old, *one) and not genuine(old, one[0], one[1] + " "); fails(app.reveal, "shown before")
    new = app.reveal(new=True); assert new != old; fails(app.reveal, "shown before"); r.code = 200; until(lambda: not app.outbox.waiting); last = r.raw[-1]
    assert genuine(old, *last) and genuine(new, *last) and len(last[0]["webhook-signature"].split()) == 2 and last[0]["webhook-id"] == one[0]["webhook-id"]
    app.outbox.test(); x, y = r.raw[-1][0]["webhook-id"], (app.outbox.test(), r.raw[-1])[1]; assert x != y[0]["webhook-id"] and genuine(new, *y)
    post(port, upload(2), "a"); until(lambda: (r.got[-1]["case"], r.got[-1]["version"]) == ("a", 2)); v2 = r.raw[-1]; assert v2[0]["webhook-id"] != one[0]["webhook-id"] and genuine(new, *v2)
    file = lab.keeps(store.path); saved = json.loads(file.read_text()); entry, = saved["secrets"].values(); entry["old"][0]["until"] = 1; file.write_text(json.dumps(saved)); app.close()
    # started again: the same secret, and the old one is out after its day. Another address gets one of its own
    app, port, _ = lab_app("signed", r.url, app.spec); app.outbox.test(); assert genuine(new, *r.raw[-1]) and not genuine(old, *r.raw[-1]); app.close()
    other = Receiver(); other.up(); app, port, _ = lab_app("signed", other.url, app.spec); app.outbox.test(); assert not genuine(new, *other.raw[-1]) and genuine(app.reveal(), *other.raw[-1]); app.close()
    # one of their own, from the environment. It is not kept, and a bad one is refused without being repeated
    mine = "whsec_MfKQ9r8GKYqrTwjUPD8ILPZIo2LaLaSw"; os.environ[lab.SECRET] = mine; before = file.read_bytes(); app, port, _ = lab_app("signed", r.url, app.spec); assert lab.SECRET not in os.environ
    app.outbox.test(); assert genuine(mine, *r.raw[-1]) and app.ends(1)["secret"] == "given" and file.read_bytes() == before; fails(lambda: app.reveal(new=True), lab.SECRET)
    for bad in ("secretHIDDEN", "whsec_HIDDEN", "whsec_" + "A" * 100): assert bad[6:] not in fails(lambda: lab.key(bad), lab.SECRET)
    # the official library says so too, and its own example comes out the same here
    sent = []; app.outbox.call, time_ = lambda url, body, headers: sent.append(headers) or (None, 200, 0), time.time; time.time = lambda: 1614265330; dumps = json.dumps; lab.json.dumps = lambda *a, **k: '{"test": 2432232314}'
    try: app.outbox.send({}, id="msg_p5jXN8AQM9LWM0D4loKWxJek")
    finally: time.time, lab.json.dumps = time_, dumps
    del app.outbox.call; assert sent[0]["webhook-signature"] == "v1,g0hM9SsE+OTPJTGt/tmIKtSyZlE3uFJELVlNIOLJ1OE="
    if shutil.which("uv"):
        code = "import sys, json; from standardwebhooks import Webhook\nfor s, h, b in json.load(sys.stdin): print(Webhook(s).verify(b, h)['event'])"
        out = subprocess.run(["uv", "run", "--no-project", "--with", "standardwebhooks", "python", "-c", code], input=json.dumps([(old, *last), (new, *last), (new, *v2), (mine, *r.raw[-1])]), capture_output=True, text=True, cwd=TMP); assert out.stdout.split() == ["decided"] * 3 + ["test"], out
    # it says when to come back: not before. One that has too much to do (503) gets nothing at all until then
    box = app.outbox; left = lambda due: due - time.monotonic(); r.more = {"Retry-After": "30"}; r.code = 503; post(port, upload(3), "b"); until(lambda: box.trouble); assert 25 < left(box.down[0]) < 38 and not box.later
    r.code = 400; box.down = 0, 1, None; until(lambda: box.later); assert 25 < left(box.later["b"][0]) < 38 and box.down[0] == 0
    for rest, least, most in (("12", 12, 12), ("x", 0, 0), ("", 0, 0), ("-5", 0, 0), ("9" * 30, 86400, 86400), (time.strftime("%a, %d %b %Y %H:%M:%S GMT", time.gmtime(time.time() + 60)), 55, 60)): assert least <= lab.asked(rest) <= most, rest
    waits = {box.pause(8, 0) for _ in range(50)}; assert len(waits) > 10 and 8 <= min(waits) and max(waits) <= 10
    # 410 Gone: no more messages, and the page says so. A test that arrives starts it again
    r.more, r.code = {}, 410; box.later = {}; until(lambda: box.stopped); n = len(r.got); post(port, upload(4), "c"); until(lambda: len(box.waiting) == 2); time.sleep(1.5); state = app.state(0, None)["run"]["lab"]
    assert len(r.got) == n and state["stopped"] and "410" in state["trouble"] and app.ends(1)["stopped"]; box.test(); assert box.stopped; r.code = 200; box.test(); until(lambda: not box.waiting); assert not box.stopped
    agree(f / "results", [m for m in r.got if m["event"] != "test"])
    said = json.dumps([app.ends(1), app.state(0, None)]) + "".join(p.read_text(errors="replace") for p in f.rglob("*") if p.is_file() and p.stat().st_size); assert not any(s[6:] in said for s in (old, new, mine)), "a secret got out"
    app.close(); [(x.server.shutdown(), x.server.server_close()) for x in (r, other)]


def test_openapi():
    """The description of the web calls says what the tool really answers. Read by the usual packages, not by us."""
    api, page = json.loads((DOCS / "openapi.json").read_text()), (DOCS / "sending-images.md").read_text(); about = tomllib.loads((HERE / "pyproject.toml").read_text())["project"]
    assert (api["info"]["title"], api["info"]["version"]) == (SHOWN, about["version"]); said = api["paths"]["/cases"]["post"]["responses"]
    assert sorted(said) == re.findall(r"^\| (\d{3}) \|", page, re.M), "the table of errors in the docs"
    r = Receiver(); r.up(); app, port, f = lab_app("openapi", r.url, judge_file("fine too", "def judge(*a): return good(*a)\n")); seen = []; second = listen(app, "127.0.0.1:0", "open sesame"); threading.Thread(target=second.serve_forever, daemon=True).start()

    def got(path, code, kind="application/json", p=None, **headers):
        h = http.client.HTTPConnection("127.0.0.1", p or port); h.request("GET", path, headers=headers); a = h.getresponse(); body = a.read(); assert (a.status, a.getheader("Content-Type")) == (code, kind), (path, a.status)
        seen.append((re.sub(r"(/cases/)[^/]+", r"\1{case}", path.partition("?")[0]), "get", code, json.loads(body) if "json" in kind else None)); return seen[-1][3]

    def sent(code, *a, **k):
        x = post(k.pop("p", port), *a, **k); assert x[0] == code, x; seen.append(("/cases", "post", *x)); return x[1]
    sent(202, upload(1))
    sent(400, upload(1)[:1], "new"); sent(401, upload(1), p=second.server_address[1]); sent(403, upload(1), Origin="http://evil.example"); sent(404, upload(1), path="/cases/c1"); sent(413, [], **{"Content-Length": str(10 ** 12)})
    h = http.client.HTTPConnection("127.0.0.1", port); h.putrequest("POST", "/cases"); h.putheader("Content-Type", "multipart/form-data; boundary=x"); h.endheaders(); a = h.getresponse(); assert a.status == 411; seen.append(("/cases", "post", 411, json.loads(a.read())))
    take = app.door.take; app.door.take = lambda *a: (_ for _ in ()).throw(OSError(28, "No space left on device")); sent(500, upload(1)); app.door.take = take
    app.close(); app, port, _ = lab_app("openapi", r.url, app.spec); until(lambda: app.store.cases["c1"]["status"] == "done" and not app.outbox.waiting); time.sleep(2.5); got("/cases", 200); got("/decisions", 200); got("/decisions?after=1", 200); got("/decisions?after=x", 400); got("/decisions", 403, Origin="null"); got("/cases", 403, Origin="null"); got("/cases/nobody", 404); got("/cases/c1/corrected", 404); got("/cases/c1/corrected", 403, Host="evil.example")
    assert got("/cases/c1", 200)["outcome"] == "accept"; got("/cases/c1", 403, Host="evil.example"); c = app.store.cases["c1"]; about = {"case": "c1", "files": c["files"], "judge": c["judge"]}
    app.store.say([{**about, "kind": "decision", "outcome": "reject", "next_step": "image again"}]); got("/cases/c1", 200)
    app.store.say([{**about, "kind": "decision", "outcome": None}, {**about, "kind": "spot", "spot": None, "path": [[60, 50], [90, 50], [90, 70], [60, 70]], "says": 3}, ]); app.store.say([{**about, "kind": "decision", "outcome": "accept", "mask": 1, "corrected": "s:1=3"}]); assert got("/cases/c1", 200)["corrected"]
    got("/cases/c1/corrected", 200, "image/tiff"); app.runner.stop(); sent(202, upload(2), "c1"); assert got("/cases/c1", 200)["event"] == "waiting"
    second = listen(app, "127.0.0.1:0", "open sesame"); threading.Thread(target=second.serve_forever, daemon=True).start(); q = second.server_address[1]; got("/cases", 401, p=q); got("/cases/c1", 401, p=q); got("/cases/c1/corrected", 401, p=q); got("/decisions", 401, p=q); got("/cases", 200, p=q, Authorization="Bearer open sesame")
    got("/cases", 401, p=q, Authorization="Bearer open"); [got(x, 429, p=q, Authorization="Bearer open sesame") for x in ("/cases", "/cases/c1", "/cases/c1/corrected", "/decisions")]; sent(429, upload(1), p=q)
    app.outbox.test(); door, app.door = app.door, None  # started again, and nobody has clicked yet: its software must go on trying. With 404 it would stop for good
    for was, code in (({"folder": "", "object": "", "called": "", "results": "", "since": "", "numbers": {}, "contact": None, "told": None}, 503), (None, 404)): lab.note(was); [got(x, code) for x in ("/cases", "/cases/c1", "/cases/c1/corrected", "/decisions")]; sent(code, upload(1))
    app.door = door
    hooks = [("test" if m["event"] == "test" else "message", m, sorted(k for k in h_ if k.startswith("webhook-"))) for m, (h_, _) in zip(r.got, r.raw)]; assert {h_[0] for h_ in hooks} == {"test", "message"}
    # every answer that is described was really given, and nothing else. Every field too
    described = {(path, way, int(code)) for path, ways in api["paths"].items() for way, x in ways.items() for code in x["responses"]}; assert described == {x[:3] for x in seen}, described ^ {x[:3] for x in seen}
    for m, schema in [(m, api["components"]["schemas"]["Test" if n == "test" else "Message"]) for n, m, _ in hooks]: assert list(m) == list(schema["properties"])
    assert all(h_[2] == sorted(p["name"] for p in api["webhooks"][h_[0]]["post"]["parameters"]) for h_ in hooks)
    if shutil.which("uv"):
        code = """import sys, json
from openapi_spec_validator import validate
from jsonschema import Draft202012Validator
api, seen, hooks = json.load(sys.stdin); validate(api)
def fits(x, schema): Draft202012Validator({**schema, "components": api["components"]}).validate(x)
for path, way, code, x in seen:
    for kind in api["paths"][path][way]["responses"][str(code)]["content"].values(): x is None or fits(x, kind["schema"])
for name, x, _ in hooks: fits(x, api["webhooks"][name]["post"]["requestBody"]["content"]["application/json"]["schema"])
print("fits")"""
        out = subprocess.run(["uv", "run", "--no-project", "--with", "openapi-spec-validator", "--with", "jsonschema", "python", "-c", code], input=json.dumps([api, seen, hooks]), capture_output=True, text=True, cwd=TMP); assert out.stdout.strip() == "fits", out.stderr[-1500:]
    app.close(); second.shutdown(); r.server.shutdown(); r.server.server_close()


def test_demo():
    """The public demo: its script gives the page the same answers as the real tool, and it knows every call the page makes."""
    sys.path.insert(0, str(HERE / "demo"))
    import build
    f = folder("for the demo", 6)
    for c in ("c4", "c5"):  # with one mask a person decides, and then the same scene comes in one overview
        (f / f"masks/model_2/{c}.tif").unlink(); (f / f"masks/model_3/{c}.tif").unlink()
    store = go(f)
    site = TMP / "demo site"
    v = TMP / "demo volume"; ball = sum((a - 20) ** 2 for a in np.ogrid[:40, :40, :40]) < 90; save(v / "image/v.tif", (50 + 100 * ball).astype(np.uint8)); [save(v / f"segmentations/v_pred_{k}.tif", np.roll(ball, k, 1).astype(np.uint8)) for k in range(3)]
    build.site(site, {"lamella": store.path, "vesicle": go(v, object="vesicle").path}, picks=None)
    build.check(site, dev=None)
    text = (site / "demo/lamella.json").read_text(encoding="utf-8")
    assert str(TMP) not in text and json.loads(text)["counts"] == {"lamella": 6, "vesicle": 1}
    assert json.loads(text)["without"] == [] and json.loads((site / "demo/vesicle.json").read_text(encoding="utf-8"))["without"] == ["images"] and (site / "demo/files/vesicle/segmentations/v_pred_0.tif").exists()
    (site / "results/cases/c0.masks.bin").rename(TMP / "elsewhere")
    fails_with(lambda: build.check(site, dev=None), "results/cases")
    (TMP / "elsewhere").rename(site / "results/cases/c0.masks.bin")
    for name, bad in {"w.md": "after an idea of Fred", "v.js": "// see workspaces/someone", "x.md": "look in /Users/someone/data", "y.json": "write to someone@example.com", "z.js": "img_0000"}.items():  # each of these stops a build
        if build.PUBLIC and name in ("w.md", "v.js"):
            continue  # our names and folders may be read as soon as the repository may
        (site / name).write_text(bad, encoding="utf-8")
        fails_with(lambda: build.check(site, dev={"img_0001"}), name)
        (site / name).unlink()

    app = App(sample=False); app.show(store.path)
    c = {x["id"]: x for x in app.state(0, "")["cases"]}
    say = lambda kind, id, **more: {"kind": kind, "case": id, "files": c[id]["files"], "judge": c[id]["judge"], **more}
    asks = [i + 1 for i in c["c1"]["order"] if c["c1"]["masks"][i]["flags"]]  # the masks with a place to ask about, best first
    a, b = asks[0], asks[-1]; assert a != b, c["c1"]
    steps = [[say("answer", "c1", mask=a, place=1, says="others")], [say("answer", "c1", mask=b, place=1, says="unsure"), say("answer", "c1", mask=a, place=1, says=0)], [say("answer", "c1", mask=a, place=1, says=None)],
             [say("answer", "c1", mask=a, place=1, says="else")], [{"kind": "mode", "mode": "lenient"}],
             [say("spot", "c2", spot=None, path=[[20, 20], [60, 20], [60, 60], [20, 60]], says=3)], [say("spot", "c2", spot=None, path=[[90, 70], [110, 70], [110, 80]], says=0)], [say("spot", "c2", spot=1, path=None, says=None)],
             [say("decision", "c0", outcome="accept", mask=2, next_step="", saw=None)], [say("decision", "c3", outcome="reject", mask=None, next_step="image again", saw=None)],
             [say("decision", "c0", outcome=None, mask=None, next_step="", saw="accept")], [say("decision", "c0", outcome="reject", mask=None, next_step="segment again", saw=None)],
             [{"kind": "mode", "mode": "cautious"}], [say("decision", "c4", outcome="accept", mask=c["c4"]["order"][0] + 1, next_step="", saw=None)],  # c5 looks the same, so it is offered, and taken
             [say("decision", "c5", outcome="accept", mask=c["c5"]["order"][0] + 1, next_step="", saw=None, like="c4")]]
    def seen(s):  # an outline covers the pixels it touches here, and those whose middle is inside there: the same but for its edge
        return {x["id"]: {**x["said"], "spots": {str(k): [v["says"], v["by"], v["path"]] for k, v in x["said"].get("spots", {}).items()}} for x in s["cases"]}
    want = []
    for lines in steps:
        app.store.say(lines)
        rows = {t: [r for r in csv.reader(io.StringIO(app.store.table(t))) if not r[2].startswith("drawn")] for t in ("decisions", "answers", "scores")}
        want.append([seen(app.state(0, "")), app.state(0, "")["mode"], rows, app.state(0, "")["run"]["series"]])
    lock = [say("decision", "c1", outcome="accept", mask=1, next_step="", saw=None), say("answer", "c1", mask=a, place=1, says=0)]
    app.store.say(lock[:1]); no = fails(lambda: app.store.say(lock[1:]), "Undo that first")  # answers are locked after a decision, there and here
    assert [x[3] for x in want][-2:] == [{"case": "c4", "like": ["c5"], "later": False}, None], [x[3] for x in want]
    (TMP / "demo.mjs").write_text("""
import fs from 'node:fs'; import vm from 'node:vm';
const [site, [steps, LOCK]] = [process.argv[2], JSON.parse(fs.readFileSync(0, 'utf8'))], kept = {};
const store = { getItem: (k) => kept[k] ?? null, setItem: (k, v) => { kept[k] = v; }, removeItem: (k) => { delete kept[k]; } };
Object.assign(globalThis, { window: globalThis, localStorage: store, sessionStorage: store, location: { search: '', hash: '#/case/c0' }, history: { replaceState() {} }, addEventListener() {}, document: { getElementById: () => null },
  fetch: async (f) => new Response(fs.readFileSync(`${site}/${f}`)) });
globalThis.HTMLAnchorElement = class { click() {} }; for (const f of ['own', 'demo']) vm.runInThisContext(fs.readFileSync(`${site}/demo/${f}.js`, 'utf8'));
const ask = async (what, body) => (await fetch(`api/${what}`, body && { body: JSON.stringify(body) })).json(), out = [];
for (const lines of steps) {
  const r = await ask('say', { lines }); if (r.error) throw r.error;
  const s = await ask('state?since=0&boot='), files = {};
  for (const t of ['decisions', 'answers', 'scores']) files[t] = await (await fetch(`results/${t}.csv`)).text();
  out.push([s.cases, s.mode, files, s.run]);
}
const lines = JSON.parse(kept['demo-lamella']).lines; await ask('say', { lines: LOCK.slice(0, 1) }); const locked = await ask('say', { lines: LOCK.slice(1) });
console.log(JSON.stringify({ out, lines, locked, calls: DEMO.calls, models: await ask('models'), small: await ask('say', { lines: [{ ...steps[5][0], path: [[1, 1], [2, 1], [2, 2]] }] }), other: await ask('nothing', {}) }));""", encoding="utf-8")
    if not (node := shutil.which("node")):
        return print("    no Node.js here, so the script itself was not run")
    (TMP / "together.js").write_text("\n".join((site / f).read_text(encoding="utf-8") for f in re.findall(r'<script src="(.+?)">', (site / "index.html").read_text(encoding="utf-8"))), encoding="utf-8")
    assert not (err := subprocess.run([node, "--check", TMP / "together.js"], capture_output=True, text=True, encoding="utf-8").stderr), err  # two scripts of one page cannot use the same name
    got = subprocess.run([node, TMP / "demo.mjs", site], input=json.dumps([steps, lock]), capture_output=True, text=True, encoding="utf-8"); assert got.returncode == 0, got.stderr
    got = json.loads(got.stdout)
    drop = lambda said: {id: {k: {x: v[x] for x in ("file", "places", "key")} if k == "corrected" else v for k, v in s.items()} for id, s in said.items()}
    for lines, (cases, mode, rows, series), (cases_, mode_, files, run) in zip(steps, want, got["out"]):
        assert drop(cases) == drop(seen({"cases": cases_})) and mode == mode_, (lines, cases, seen({"cases": cases_}))
        assert (series and (series["case"], sorted(series["like"]))) == ((x := run["series"]) and (x["case"], sorted(x["like"]))), (lines, series, x)
        for t in rows:
            assert rows[t] == [r for r in csv.reader(io.StringIO(files[t].lstrip("\ufeff"))) if not r[2].startswith("drawn")], (t, lines)
        assert run["folder"] == run["results"] == "" and (run["status"], run["done"]) == ("finished", 6)
    # The page Export there: the tool's Python in the browser gets the samples and what was said about them, and writes the same files
    build.tool(TMP / "tool.zip"); zipfile.ZipFile(TMP / "tool.zip").extractall(TMP / "tool-there")
    (TMP / "said.json").write_text(json.dumps(got["lines"])); export = json.loads((site / "demo/export/lamella.json").read_text(encoding="utf-8"))
    for path, url, size in export["files"]:
        (at := TMP / "there/lamella" / path).parent.mkdir(parents=True, exist_ok=True); shutil.copy(site / url, at); assert at.stat().st_size == size
    code = f'''
import sys, pathlib, json; sys.path.insert(0, {str(TMP / 'tool-there')!r}); import threading; threading.Thread.start = lambda *a: 1 / 0
import inside; inside.IN, inside.OUT = pathlib.Path({str(TMP / "there")!r}), pathlib.Path({str(TMP / "written")!r})
inside.samples("lamella", pathlib.Path({str(site / "demo/export/lamella.json")!r}).read_text(encoding="utf-8")); inside.told(pathlib.Path({str(TMP / "said.json")!r}).read_text())
assert not inside.step(); s, _, out = inside.ask("POST", "/api/export", json.dumps({{"what": "masks,decisions,ranking,error-maps,pictures,images", "since": "all"}})); assert s == 200, out
pathlib.Path({str(TMP / "there.zip")!r}).write_bytes(inside.ask("GET", f"/results/exports/{{json.loads(out)['id']}}.zip")[2])'''
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8"); assert done.returncode == 0, done.stderr[-3000:]
    from mask_inbox import exports, models
    before = App(sample=False); before.show(store.path); before.store.say([{"kind": "decision", "case": "c1", "files": c["c1"]["files"], "judge": c["c1"]["judge"], "outcome": None, "mask": None, "next_step": ""}])  # the last thing said here, after the demo's lines
    exports.make(before.store, [*exports.PARTS], "all", to=TMP / "by the tool"); before.close()
    theirs = {n.partition("/")[2]: z.read(n) for z in [zipfile.ZipFile(TMP / "there.zip")] for n in z.namelist()}; ours = {f.relative_to(TMP / "by the tool").as_posix(): f.read_bytes() for f in (TMP / "by the tool").rglob("*") if f.is_file()}
    drop_time = lambda b: re.sub(rb"\d{4}-\d\d-\d\dT[^,\n]*", b"", b)
    assert theirs.keys() == ours.keys() and len(theirs) > 15, theirs.keys() ^ ours.keys()
    for n in theirs:
        assert drop_time(theirs[n]) == drop_time(ours[n]) or n in ("README.txt", "export.json"), n
    assert str(TMP).encode() not in theirs["README.txt"] + theirs["export.json"] and b"the samples of the demo on the web" in theirs["README.txt"], theirs["README.txt"]
    assert got["models"] == json.loads(json.dumps(models.report(store))) and got["locked"]["error"] == no and "too small" in got["small"]["error"] and "installed tool" in got["other"]["error"]
    asked = {w for p in (HERE / "mask_inbox/web").glob("*.js") for w in re.findall(r"\bask\(['`]([a-z][\w-]*)", p.read_text(encoding="utf-8"))}
    assert {"state", "say", "open"} <= asked <= set(got["calls"]), f"the page makes calls that demo/demo.js does not know: {asked - set(got['calls'])}"


def test_demo_inside():
    """The demo with a visitor's own folder runs the tool's Python in their browser. Here the same files run on this computer, and must give what the tool gives."""
    sys.path.insert(0, str(HERE / "demo"))
    import build
    build.tool(TMP / "tool.zip"); zipfile.ZipFile(TMP / "tool.zip").extractall(TMP / "tool-in-browser")
    f = folder("for a browser", 3)
    with tifffile.TiffWriter(f / "images/c1.tif") as t:  # LZW in short strips, with and without a predictor, as microscopes write it
        t.write(picture(1)[0], compression="lzw", rowsperstrip=50)
    tifffile.imwrite(f / "images/c2.tif", picture(2)[0].astype(np.uint16) * 200, compression="lzw", predictor=True)
    tifffile.imwrite(f / "images/c9.tif", picture(1)[0], compression="jpeg2000"); save(f / "masks/model_1/c9.tif", picture(1)[1])
    s = go(f, TMP / "r-not-in-a-browser")
    theirs = TMP / "organisers"; (theirs / "data").mkdir(parents=True)
    im, m = picture(5); save(theirs / "data/i.tif", im); [save(theirs / f"data/{x}.tif", np.roll(m, k, 1)) for k, x in enumerate("ABCD")]
    (theirs / "data.csv").write_text("image_id,image,label_A,label_B,label_C,label_D\nimg_0001,data/i.tif,data/A.tif,data/B.tif,data/C.tif,data/D.tif\n"); (theirs / "key.csv").mkdir()  # nobody can read this, so nobody does
    code = f"""
import json, sys, pathlib; sys.path.insert(0, {str(TMP / 'tool-in-browser')!r})
import threading; threading.Thread.start = lambda *a: 1 / 0  # a browser has none
import inside; inside.OUT = pathlib.Path({str(TMP / "browser")!r});
import tifffile; from tifffile import _imagecodecs; tifffile.tifffile.imagecodecs = _imagecodecs  # what it uses when the package is not there, as in a browser
def ask(path, body=None):
    status, kind, out = inside.ask("GET" if body is None else "POST", path, json.dumps(body) if body is not None else ""); assert status == 200, (path, out)
    return out if kind.startswith(("application/zip", "text", "image")) else json.loads(out)
out = []
for name, where in (("mine", {str(f)!r}), ("theirs", {str(theirs)!r})):
    inside.opened(name); look = ask("/api/look", {{"folder": where}}); ask("/api/open", {{"folder": where, "object": "lamella"}}); seen = []
    while inside.step(): seen.append(ask("/api/state?since=0")["run"])
    out.append([look["sources"], seen, ask("/api/state?since=0")])
c = out[1][2]["cases"][0]; ask("/api/say", {{"lines": [{{"kind": "decision", "case": c["id"], "files": c["files"], "judge": c["judge"], "outcome": "accept", "mask": 1, "next_step": "", "saw": None}}]}})
import io, zipfile; print(json.dumps([out, zipfile.ZipFile(io.BytesIO(ask("/results/approved.zip"))).namelist()])); assert b"To go on: the page in your browser." in (inside.OUT / "mine/approved/NOT-COMPLETE.txt").read_bytes()
x = ask("/api/export", {{"what": "masks,decisions", "since": "all"}}); names = zipfile.ZipFile(io.BytesIO(ask(f"/results/exports/{{x['id']}}.zip"))).namelist(); assert any(n.endswith("masks/approved/i.tif") for n in names) and ask("/api/export?what=masks,decisions")["last"], names"""
    got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8"); assert got.returncode == 0, got.stderr[-3000:]
    ((sources, seen, mine), (slots, _, other)), names = json.loads(got.stdout.splitlines()[-1])
    strip = lambda c: {k: v for k, v in c.items() if k not in ("seconds", "said", "at")}
    here, there = ({c["id"]: strip(c) for c in x} for x in (mine["cases"], json.loads(json.dumps(list(s.cases.values())))))
    for id in ("c0", "c1", "c2"):
        assert here[id] == there[id], (id, {k: (here[id].get(k), v) for k, v in there[id].items() if here[id].get(k) != v})
    assert sources == ["model_1", "model_2", "model_3"]
    for x in ("webp", "thumb.webp", "masks.gz", "marks.gz"):
        assert (TMP / f"browser/mine/cases/c1.{x}").read_bytes() == (TMP / f"r-not-in-a-browser/cases/c1.{x}").read_bytes(), x
    assert "JPEG2000" in here["c9"]["why"] and "installed tool can" in here["c9"]["why"], here["c9"]
    assert any(r["status"] == "running" and r["current"] == ["c1"] for r in seen) and mine["run"]["status"] == "finished"
    assert slots == ["pred_A", "pred_B", "pred_C", "pred_D"] and len(other["cases"][0]["masks"]) == 4 and other["cases"][0]["status"] == "done" and "approved/i.tif" in names, names


def test_first_page():
    """What it is in two short sentences, three ways in, and the credit that the licence of the picture asks for."""
    code = (HERE / "mask_inbox/web/start.js").read_text(encoding="utf-8")
    assert len(re.search(r"ONE_LINE = '(.+)'", code)[1].split()) < 24 and code.count("${way(") == 3 and "Berger and Darrow" in code and "licenses/by/4.0" in code


def test_find_a_folder():
    """While somebody types a path, the folders that are there. And a wrong path says which part of it is wrong."""
    at = TMP / "find"; [(at / d).mkdir(parents=True) for d in ("My-images/images", "my-notes", "other", ".hidden")]; (at / "my-file").write_text("x"); app = App(sample=False)
    names = lambda p: app.folders(str(p))["names"]
    assert (names(f"{at}{os.sep}"), names(at / "MY"), names(at / "my-i"), names(at / ".h"), names(at / "nothing/x"), names("relative")) == (["My-images", "my-notes", "other"], ["My-images", "my-notes"], ["My-images"], [".hidden"], [], [])
    assert app.folders("")["at"] == str(pathlib.Path.home()) and app.folders(f"'{at}{os.sep}'")["at"] == str(at)
    fails(lambda: app.look(str(at / "my-imags/images")), f"There is no folder called my-imags in {at}.", "Did you mean My-images?"); fails(lambda: app.look(str(at / "zzz")), "no folder called zzz"); fails(lambda: app.look(str(at / "my-file/images")), "my-file is a file")
    app.close()


def fails_with(act, word):
    try:
        act()
    except SystemExit as e:
        assert "NOT READY" in str(e) and word in str(e), e
        return
    raise AssertionError(f"nothing stopped {word}")




def test_one_place_one_answer():
    """What the page asks about: each place has one answer, the sure ones come first, and the page can tell more than seven apart."""
    base = np.zeros((300, 400), np.uint8); base[:, 200:] = 2; a, b, c = base.copy(), base.copy(), base.copy()
    b[20:80, 20:120] = 2; c[20:80, 20:120] = 2          # both others say lamella: sure
    b[80:140, 20:120] = 4; c[80:140, 20:120] = 4        # touches the one above, but it is about something else: sure
    b[200:280, 20:160] = 2                              # bigger, but only one of two says so
    b[150:190, 220:260] = 0; b[150:190, 300:340] = 0; b[169:171, 260:300] = 0  # two parts that hang together by a thread
    b[5:9, 5:9] = 4; c[5:9, 5:9] = 4                    # a crumb
    masks, least = np.stack([a, b, c])[:, None], judging.LEAST
    share = np.mean([m != masks[0] for m in masks[1:]], 0); bad = share >= .5
    found, number = judging.places(bad, masks, 0, least, share * bad)
    assert [(p["by"], p["sure"], p["strength"]) for p in found[:3]] == [([0, 2, 2], True, 1), ([0, 4, 4], True, 1), ([0, 2, 0], False, .5)], found
    assert [p["size"] for p in found[:3]] == [6000, 6000, 11200] and len(found) == 5 and {tuple(p["by"]) for p in found[3:]} == {(2, 0, 2)}, found
    for k, p in enumerate(found, 1):
        for m, by in zip(masks, p["by"]):  # all but the small gaps that were closed
            assert (m[number == k] == by).mean() > .97, "a place with two answers"
        assert (masks[0][number == k] == p["says"]).all(), "a correction would change what this mask has beside the place"
    apart_ = np.zeros((1, 300, 400), np.uint8); apart_[0, 50:150, 50:250] = 2; apart_[0, 156:162, 100:110] = 2; gone = np.stack([apart_, apart_ * 0, apart_ * 0]); gone[1:, 0, 156:162, 100:110] = 2; part = np.mean([m != gone[0] for m in gone[1:]], 0)
    p, number = judging.places(part >= .5, gone, 0, least, part); assert len(p) == 1 and not number[0, 156:162, 100:110].any(), "a small piece that all masks agree on was taken along"
    holed = np.zeros((1, 300, 400), np.uint8); holed[0, 50:150, 50:250] = 2; holed[0, 90:96, 90:96] = 0; other = np.stack([holed * 0, holed, holed]); part = np.mean([m != other[0] for m in other[1:]], 0)
    p, number = judging.places(part >= .5, other, 0, least, part); assert len(p) == 1 and (number[0, 50:150, 50:250] == 1).all() and (number > 0).sum() == 20000 == p[0]["size"], "a hole that shows which picture was filled in"
    two = judging.places(bad, masks[:2], 0, least, share * bad)[0]; assert not any(p["sure"] for p in two), "one other mask cannot make a place sure"
    assert judging.places(bad & False, masks, 0, least, share * 0)[0] == []
    many = np.zeros((1, 400, 800), np.uint8); [many.__setitem__((0, slice(y, y + 20), slice(x, x + 20)), 2) for y in range(0, 400, 50) for x in range(0, 800, 50)]
    found, number = judging.places(many > 0, np.stack([many, many * 0, many * 0]), 0, least, many / 2.); assert len(found) == number.max() == judging.MOST < 64
    # in the file: the class, the number and the strength of each pixel, and no doubt without a mark
    f = TMP / "bits"; im = picture(shape=(300, 400))[0]; save(f / "images/a.tif", im); [save(f / f"masks/m{k}/a.tif", m) for k, m in enumerate((a, b, c))]
    s = go(f, spec=judge_file("share", "def judge(image, masks, *a):\n    r = good(image, masks, None, v='review')\n    for x, m in zip(r['masks'], masks): x['map'] = sum((m != o).astype(float) for o in masks) / 2\n    return r\n"))
    v = correct.small(s, s.cases["a"])[0]; assert (v & 15 == a).all() and set(np.unique(v[20:140, 20:120] >> 10)) == {63} and set(np.unique(v[210:270, 30:150] >> 10)) == {1} and v[0, 0] >> 10 == 0
    assert set(np.unique(v[20:80, 20:120] >> 4 & 63)) == {1} and [p["sure"] for p in s.cases["a"]["masks"][0]["flags"]] == [True, True, False, False, False]


def test_no_key_answers_and_decides():
    """Whoever taps through the questions must not accept the image with the next tap. The page reads its keys from these two tables only."""
    page = (HERE / "mask_inbox/web/app.js").read_text(encoding="utf-8")
    table = lambda name: dict(re.findall(r"'?(\w[\w ]*)'?: '(.)'", re.search(rf"const {name} = {{(.+)}};", page)[1]))
    answers, decides = table("ANSWERS"), table("DECIDES")
    digits = {str(k) for o in OBJECTS.values() for k in range(len(o["classes"]))}  # each names a material
    assert {"A", "B", "name", "more", "else", "unsure", "draw"} <= set(answers) and set(decides) == {"accept", "image again", "segment again"}, (answers, decides)
    assert not {*answers.values(), *digits, *"0123456789"} & set(decides.values()) and len(set(decides.values())) == 3 and all(k.isalpha() for k in decides.values()), (answers, decides)
    for key in (*answers.values(), *decides.values()): assert f"`{key}`" in (DOCS / "checking-images.md").read_text(encoding="utf-8").split("## Keys")[1], f"{key} is not in the docs"
    # the screen for a series opens by itself after an Accept, so there no key accepts, and the one that goes on means nothing anywhere else
    series = (HERE / "mask_inbox/web/series.js").read_text(encoding="utf-8"); later = re.search(r"const LATER = '(.)'", series)[1]; assert later not in {*answers.values(), *decides.values(), "C", *digits} and "DECIDES" not in series
    keys = re.search(r"  keys = \(e\) => \{(.+)\};", series)[1]; assert "take" not in keys and "#not-now" in keys and series.count("$('#take').onclick") == 1 and "if (!meant() || moved()) return;" in series
    assert "<kbd>A</kbd>" not in page and not re.search(r"\b[A-Z]: (?:\$\()?'\[data-do", page), "a key that is written beside the tables"


def test_answers_stay_with_their_place():
    """Another order of the places, or another judge that marks the same spot: an answer stays where it was given, and never moves to another place."""
    f = folder("places", 1); spec = judge_file("marks-1", "def judge(image, masks, *a):\n    r = good(image, masks, None, v='review')\n    for x in r['masks']: x['map'] = np.zeros(image.shape); x['map'][95:115, 5:30] = 1; x['map'][5:25, 120:150] = 1\n    return r\n")
    s = go(f, spec=spec); c = s.cases["c0"]; assert [p["size"] for p in c["masks"][0]["flags"]] == [600, 500]
    say = lambda n, says: s.say([{"kind": "answer", "case": "c0", "files": s.cases["c0"]["files"], "judge": s.cases["c0"]["judge"], "mask": 1, "place": n, "says": says}])
    say(1, 3); say(2, 0); assert s.said("c0")["c0"]["flags"] == {"0:0": 3, "0:1": 0}, "0 is an answer too"
    body = pathlib.Path(spec.rsplit(":", 1)[0]).read_text().split("\ndef judge")[1]
    s = go(f, spec=judge_file("marks-2", "def judge" + body.replace("[5:25, 120:150]", "[5:15, 120:150]")))  # the first place is smaller now, so another outline, and comes second
    assert [p["size"] for p in s.cases["c0"]["masks"][0]["flags"]] == [500, 300] and s.said("c0")["c0"]["flags"] == {"0:0": 0}, s.said("c0")
    say(1, None); assert s.said("c0")["c0"]["flags"] == {}
    s = go(f, spec=spec); assert s.said("c0")["c0"]["flags"] == {"0:0": 3}, "what they took back stays taken back, and the rest is still there"
    s.run["format"] = 2; s.write(); fails(lambda: App().show(f / "results"), "another version", "are kept")  # no page of wrong pictures
def cells(name, numbers=(0, 1, 2), n=2, masks=3):
    """Something we have no settings for: blobs with a rim, in masks that are each wrong in their own way. numbers: how the lab writes 0, 1 and 2."""
    f, (yy, xx), write = TMP / name, np.mgrid[:200, :260], np.array(numbers, np.uint16)
    for i in range(n):
        m = np.zeros(yy.shape, np.uint8)
        for y, x in ((60, 70), (120, 180), (150, 60)):
            far = np.hypot(yy - y - 5 * i, xx - x); m[far < 30] = 1; m[far < 22] = 2
        save(f / f"images/c{i}.tif", (np.random.default_rng(i).normal(0, 8, m.shape) + np.array([150, 60, 110])[m]).clip(0, 255).astype(np.uint8))
        for k in range(masks):
            mine = np.roll(m, k, 1); mine[40 + 20 * k:70 + 20 * k, 50:80] = 0; mine[5:8, 10 * k + 5:10 * k + 8] = k % 3
            save(f / f"masks/net_{k}/c{i}.tif", write[mine])
    return f


def test_something_else():
    """Any other object: the person names it, and decides about every image. The judge is general.py."""
    f = cells("cells")
    c = go(f, object="other: Mito  DNA ").cases["c0"]
    assert c["classes"] == ["Background", "Mito DNA"] and c["status"] == "done" and len(c["masks"]) == 3 and best_flags(c), c
    assert set(c["verdict"].values()) == {"review"} and "always decides" in c["limit"] and judging.question([{"by": [0, 1, 1], "sure": True}], c["classes"], False) == "Mito DNA or not?" and not c["placeholder_scores"]
    run = Store(f / "results").run; assert run["called"] == "Mito DNA" and any("You decide about every image" in n for n in run["notes"]), run
    s = go(f, TMP / "r-cells", object="other:Mitochondria", numbers={"1": "Rim", "2": "Inside"}); c = s.cases["c0"]
    assert c["classes"] == ["Background", "Rim", "Inside"] and {k for f_ in best_flags(c) for k in f_["by"]} <= {0, 1, 2}, c
    for few in (1, 2):
        c = go(cells(f"cells-{few}", masks=few), object="other:Nuclei").cases["c0"]; assert c["status"] == "done" and set(c["verdict"].values()) == {"review"} and c["order"]
    # what is asked of a name, and that nothing is written before it is right
    for bad, numbers, word in (("other", {}, "other:Nucleus"), ("other:", {}, "other:Nucleus"), ("lamella:x", {}, "no kind of object"), ("cell", {}, "other:NAME"), ("other:<b>", {}, "cannot be used"), ("other:" + "x" * 41, {}, "too long"), ("other:A", {str(n): f"c{n}" for n in range(1, 9)}, "8 different names"), ("other:A", {"1": "background"}, "nothing would be left")):
        fails(lambda: kinds.kind(bad, numbers), word)
    out = subprocess.run([sys.executable, HERE / "run.py", "run", cells("cells-no-name"), "--object", "other"], capture_output=True, text=True); assert out.returncode == 1 and "other:Nucleus" in out.stderr and not (TMP / "cells-no-name/results").exists(), out
    # no judge can accept it, and nothing that was typed can become a part of the page
    c = go(f, TMP / "r-cells-own", object="other:Cell", spec=judge_file("accepts-all", "def judge(*a): return good(*a)\n")).cases["c0"]; assert set(c["verdict"].values()) == {"review"} and "a person decides" in c["limit"], c
    evil = "<img src=x onerror=alert(1)>"; app = App(); server = serve(app, 0); threading.Thread(target=server.serve_forever, daemon=True).start()
    for body in ({"object": f"other:{evil}"}, {"object": "other:Cell", "numbers": {"1": evil}}):
        h = http.client.HTTPConnection("127.0.0.1", server.server_address[1]); h.request("POST", "/api/open", json.dumps({"folder": str(f), **body}), {"Content-Type": "application/json"}); r = h.getresponse(); assert r.status == 400 and "cannot be used" in json.loads(r.read())["error"]
        out = subprocess.run([sys.executable, HERE / "run.py", "run", f, "--object", body["object"], *(["--numbers", f"1={evil.replace('=', '')}"] if "numbers" in body else [])], capture_output=True, text=True); assert out.returncode == 1 and "cannot be used" in out.stderr, out
    server.shutdown(); server.server_close(); app.close()
    # another thing under the same choice is another kind: decisions about one do not hold for the other
    s.say([{"kind": "decision", "case": "c0", "files": s.cases["c0"]["files"], "judge": s.cases["c0"]["judge"], "outcome": "accept", "mask": 1}])
    fails(lambda: go(f, TMP / "r-cells", object="other:Nuclei"), "your decisions about mitochondria"); assert go(f, TMP / "r-cells", object="other").said()["c0"]["outcome"] == "accept", "asked again what was said before"
    from mask_inbox import look; p, css = look.palette(), (HERE / "mask_inbox/web/style.css").read_text(); assert len(p["other"]) == kinds.MOST, "a colour for each name"
    assert [tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) for h in re.findall(r"--class-[1-4]: #(\w{6})", css)] == look.colours_of(OBJECTS["lamella"]["classes"]), "colours.js and style.css have other colours"


def best_flags(c):
    return c["masks"][c["order"][0]]["flags"]


def test_numbers():
    """Masks with other numbers than ours. Said once, kept with the run, and the files stay as they are."""
    ours, theirs = folder("numbers-ours", 2), folder("numbers-theirs", 2)
    for m in (theirs / "masks").rglob("*.tif"):
        save(m, np.array([0, 500, 10], np.uint16)[tifffile.imread(m)])
    before = {m: m.read_bytes() for m in theirs.rglob("*.tif")}
    s = go(theirs); assert all(c["status"] == "failed" and "unless you say what your numbers mean" in c["why"] for c in s.cases.values())
    a, b = go(ours).cases, go(theirs, numbers={"500": "platinum", "10": "Lamella"}).cases
    for k in a:  # the same result to the last number, only the files and the run are others
        assert {x: v for x, v in a[k].items() if x not in ("seconds", "at", "files")} == {x: v for x, v in b[k].items() if x not in ("seconds", "at", "files")}
        assert all((ours / f"results/cases/{k}.{e}").read_bytes() == (theirs / f"results/cases/{k}.{e}").read_bytes() for e in ("masks.gz", "marks.gz", "webp"))
    s = go(theirs); assert s.cases["c0"]["files"] == b["c0"]["files"] and s.run["numbers"] == {"0": "Background", "10": "Lamella", "500": "Platinum"}, "not remembered"
    # a corrected mask is written in their numbers
    c = s.cases["c0"]; m = c["order"][0]; line = {"case": "c0", "files": c["files"], "judge": c["judge"]}
    s.say([{**line, "kind": "spot", "path": [[10, 10], [30, 10], [30, 25], [10, 25]], "says": 2}]); key = correct.fixes(c, s.said("c0")["c0"], m)[1]
    s.say([{**line, "kind": "decision", "outcome": "accept", "mask": m + 1, "corrected": key}])
    new = tifffile.imread(s.path / s.said("c0")["c0"]["corrected"]["file"]); assert set(np.unique(new)) == {0, 10, 500} and (new[12:24, 12:28] == 10).all()
    s.say([{**line, "kind": "decision", "outcome": None}, {**line, "kind": "spot", "path": [[10, 80], [30, 80], [30, 95], [10, 95]], "says": 4}]); key = correct.fixes(c, s.said("c0")["c0"], m)[1]
    fails(lambda: s.say([{**line, "kind": "decision", "outcome": "accept", "mask": m + 1, "corrected": key}]), "no number for vacuum")
    s.say([{**line, "kind": "decision", "outcome": "accept", "mask": m + 1}])
    # two numbers swapped means other masks: judged again, and the decision is asked for again. A number that nobody explained is never accepted
    s = go(theirs, numbers={"500": "lamella", "10": "platinum"}); assert s.cases["c0"]["files"] != c["files"] and s.said()["c0"]["held"] == "kind"
    m = theirs / "masks/model_1/c1.tif"; a = tifffile.imread(m); a[0, :5] = 7; save(m, a); s = go(theirs, numbers={"500": "platinum", "10": "lamella"}); assert s.cases["c1"]["why"].endswith("uses class number 7, and nobody has said what that means.") and set(s.cases["c1"]["verdict"].values()) == {"review"}
    found = kinds.survey(theirs, ["c1"], seconds=0); assert found["numbers"] == [0, 10, 500] and found["case"] == "c0" and len(__import__("base64").b64decode(found["at"])) == np.prod(found["size"])
    assert kinds.survey(theirs)["numbers"] == [0, 7, 10, 500]; before[m] = m.read_bytes(); assert all(f.read_bytes() == x for f, x in before.items()), "a file of the lab was changed"
    for f in theirs.glob("masks/*/c1.tif"):  # no mask of it can be read: the files are fine, so what to do is to say what 7 is
        a = tifffile.imread(f); a[0, :5] = 7; save(f, a)
    s = go(theirs, numbers={"500": "platinum", "10": "lamella"}); assert s.cases["c1"]["status"] == "failed" and s.cases["c1"]["fix"].startswith("Open the folder again")
    # several numbers for one thing, one number for nothing, and a set of one thing in which only some numbers count
    k = kinds.kind("lamella", numbers={"1": "Lamella", "2": "lamella", "9": "background"}); assert kinds.ours(k) == {0: 0, 1: 2, 2: 2, 9: 0}
    assert kinds.kind("lamella", numbers={str(i): c for i, c in enumerate(OBJECTS["lamella"]["classes"])})["tag"] == "lamella", "these are ours"
    assert readers.translate(np.float32([[0, 3], [1, 0]]), {0: 0, 1: 1, 3: 0}, "x").tolist() == [[0, 0], [1, 0]]
    for bad, word in ((("lamella", {"1": "tissue"}), "cannot be tissue"), (("lamella", {"-1": "lamella"}), "cannot be a number"), (("lamella", {"70000": "lamella"}), "0 to 65535")):
        fails(lambda: kinds.kind(bad[0], numbers=bad[1]), word)
    fails(lambda: kinds.pairs("10:lamella"), "10=lamella"); fails(lambda: kinds.pairs("1=a,1=b"), "two meanings"); assert kinds.pairs(" 10 = lamella, 2=platinum") == {"10": " lamella", "2": "platinum"}
    each = TMP / "each"; save(each / "images/a.tif", picture()[0]); save(each / "masks/m/a.tif", np.arange(120 * 160, dtype=np.int32).reshape(120, 160)); assert kinds.survey(each) == {"numbers": None}, "each thing has its own number"
    # the same over the page's calls, the commands and serve
    app = App(); server = serve(app, 0); port = server.server_address[1]; threading.Thread(target=server.serve_forever, daemon=True).start()
    def call(what, **body): return json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/api/{what}", json.dumps(body).encode(), {"Content-Type": "application/json"})).read())
    assert call("look", folder=str(theirs))["before"]["numbers"]["10"] == "Lamella" and call("numbers", folder=str(theirs))["numbers"] == [0, 7, 10, 500]
    call("open", folder=str(cells("cells-page", (0, 30, 60))), object="other:Mitochondria", numbers={"0": "Background", "30": "Rim", "60": "Inside"}); app.runner.thread.join()
    state = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state").read()); assert state["run"]["called"] == "Mitochondria" and state["cases"][0]["classes"] == ["Background", "Rim", "Inside"] and state["classes"]["other"] == []
    server.shutdown(); server.server_close(); app.close()
    out = subprocess.run([sys.executable, HERE / "run.py", "run", cells("cells-run", (0, 30, 60)), "--object", "other:Mitochondria", "--numbers", "30=Rim,60=Inside"], capture_output=True, text=True); assert out.returncode == 0 and "0 accepted, 2 need a person" in out.stdout, out
    out = subprocess.run([sys.executable, HERE / "run.py", "check-folder", cells("cells-look", (0, 30, 60)), "--object", "other:Mitochondria", "--numbers", "30=Rim,60=Inside", "--picture", TMP / "look.png"], capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0 and "1 rim: " in out.stdout and "2 inside: " in out.stdout and (np.asarray(Image.open(TMP / "look.png")) == (86, 180, 233)).all(-1).any(), out
    app = App(); app.serve(TMP / "cells-serve", "other:Mitochondria", numbers={"30": "Rim", "60": "Inside"}); told = app.ends(1)["command"]; assert "--object other:Mitochondria --numbers" in told.replace('"', "") and "60=Inside" in told, told
    x = app.ends(1); assert (x["kind"], x["numbers"]["60"]) == ("other:Mitochondria", "Inside")
    # on the page the same again changes nothing, and other numbers are another kind. If that cannot be done, all is as before
    was = app.runner; app.connect(str(TMP / "cells-serve"), "other:Mitochondria", x["numbers"]); assert app.runner is was
    fails(lambda: app.connect(str(TMP / "cells-serve"), "other:<b>", {}), "cannot be used"); assert app.runner is was and app.judging()
    app.connect(str(TMP / "cells-serve"), "other:Mitochondria", {"30": "Inside", "60": "Rim"}); assert app.runner is not was and app.ends(1)["numbers"]["60"] == "Rim"
    app.connect(str(TMP / "cells-serve"), "lamella", {}); assert app.ends(1)["kind"] == "lamella" and app.ends(1)["numbers"] == {}
    app.close()


def mrc(path, a, voxel=None, imod=None, axes=None, big=False):
    """Write an MRC file as other programs would. imod: the flags IMOD keeps in the header. axes: which axis is stored where. big: the other byte order."""
    import mrcfile
    path.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(path, overwrite=True) as f:
        f.set_data(a)
        if a.ndim == 3: f.set_volume()
        if voxel: f.voxel_size = voxel
        if axes: f.header.mapc, f.header.mapr, f.header.maps = axes
    if imod is not None:
        with open(path, "rb+") as f: f.seek(152); f.write(struct.pack("<ii", 1146047817, imod))
    if big:
        raw = path.read_bytes(); head = np.frombuffer(raw[:1024], mrcfile.dtypes.HEADER_DTYPE); head = head.astype(head.dtype.newbyteorder(">")); head["machst"] = [[0x11, 0x11, 0, 0]]
        path.write_bytes(head.tobytes() + a.astype(a.dtype.newbyteorder(">")).tobytes())


def test_file_types():
    """MRC and PNG give the same result as TIFF, the right way up, and a damaged one never looks like a good one."""
    tif, png, f = folder("as-tiff", 2), TMP / "as-png", TMP / "as-mrc"
    for x in tif.rglob("*.tif"):
        a, to = tifffile.imread(x), x.relative_to(tif).with_suffix("")
        (png / to).parent.mkdir(parents=True, exist_ok=True); p = Image.fromarray(a)
        if "masks" in to.parts: p = p.convert("P"); p = Image.fromarray(a); p.putpalette([0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255])  # colours in a list, as drawing programs save a mask
        p.save(png / f"{to}.png"); mrc(f / f"{to}.mrc", a.astype(np.int16 if "masks" in to.parts else np.float32), voxel=20.)
    results = [go(x).cases for x in (tif, png, f)]
    for k in ("c0", "c1"):  # the same pixels, so the same numbers and the same fingerprint: a decision holds when only the type of the file changed
        a, b, c = ({x: v for x, v in r[k].items() if x not in ("seconds", "at")} for r in results); assert a["status"] == "done" and a == b == c, (a, c)
    assert readers.image(f / "images/c0.mrc")[1] == (2., 2.) and not Store(f / "results").run["notes"]
    # a volume with a different thing in every corner: nothing is turned or mirrored, whatever the order of the axes and bytes
    v = np.zeros((6, 50, 70), np.int16); v[0, 2:9, 3:12] = 1; v[5, 40:47, 5:9] = 2; v[2:4, 5:20, 50:66] = 3; T = TMP / "axes"
    mrc(T / "plain.mrc", v, voxel=(10., 10., 20.)); mrc(T / "turned.map", v.transpose(1, 2, 0), axes=(3, 1, 2)); mrc(T / "big.rec", v, big=True); save(T / "v.tif", v.astype(np.uint8)); mrc(T / "half.mrc", v.astype(np.float16)); mrc(T / "blank.mrc", v, axes=(0, 0, 0)); mrc(T / "flat.mrc", v[2:3])
    for name in ("plain.mrc", "turned.map", "big.rec", "half.mrc", "blank.mrc"):
        a = readers.mask(T / name, "m", v.shape, ["Background", "A", "B", "C"]); assert (a == v).all() and readers.stamp(T / name) == readers.stamp(T / "v.tif"), name
    assert readers.image(T / "plain.mrc")[1] == (2., 1., 1.) and readers.image(T / "half.mrc")[1] is None and readers.voxels(T / "big.rec") == (v.size, 2) and readers.image(T / "flat.mrc")[0].shape == (50, 70)
    # bytes: IMOD says with a flag if they have a sign. Read wrongly, the bright half of an image turns dark
    bright = np.arange(256, dtype=np.uint8).reshape(16, 16); mrc(T / "old.mrc", bright.view(np.int8), imod=0); mrc(T / "new.mrc", bright.view(np.int8), imod=1)
    assert (readers.image(T / "old.mrc")[0] == bright).all() and (readers.image(T / "new.mrc")[0] == bright.view(np.int8)).all()
    before = (T / "plain.mrc").read_bytes(); a, _ = readers.image(T / "plain.mrc"); a[:] = 9; assert (T / "plain.mrc").read_bytes() == before, "a judge could write in the lab's file"
    # damage: cut, longer, one bit, another type under this name. Either refused, or not a single pixel is different
    im, m = picture(); rng = np.random.default_rng(0)
    for k, raw in enumerate([before[:-1], before[:1500], before[:500], before + b"x", b"", b"hello", before[:208] + b"XXXX" + before[212:], (T / "v.tif").read_bytes()]):
        (T / "bad.mrc").write_bytes(raw); fails(lambda: readers.image(T / "bad.mrc"), "could not be read")
    mrc(T / "odd.mrc", v, axes=(1, 1, 2)); fails(lambda: readers.image(T / "odd.mrc"), "order the tool does not know"); mrc(T / "complex.mrc", v.astype(np.complex64)); fails(lambda: readers.image(T / "complex.mrc"), "complex")
    for a in (m, im):
        Image.fromarray(a).save(T / "good.png"); good = (T / "good.png").read_bytes(); seen = 0
        for at in rng.integers(0, len(good), 250):
            raw = bytearray(good); raw[at] ^= 1 << int(rng.integers(8)); (T / "bad.png").write_bytes(raw)
            try: assert (readers._read(T / "bad.png", "x", a.shape)[0] == a).all(), at
            except Problem: seen += 1
        assert seen > 240, seen
        for n in (0, 20, len(good) // 2, len(good) - 5): (T / "bad.png").write_bytes(good[:n]); fails(lambda: readers._read(T / "bad.png", "x"), "could not be read")
    for a, word in ((Image.fromarray(np.stack([im] * 3, -1)), "colour"), (Image.fromarray(im).convert("P"), "colour"), (Image.fromarray(im).convert("LA"), "colour")): a.save(T / "c.png"); fails(lambda: readers.image(T / "c.png"), word)
    Image.fromarray(im.astype(np.uint16) * 250).save(T / "deep.png"); assert (readers.image(T / "deep.png")[0] == im.astype(np.uint16) * 250).all() and readers.voxels(T / "deep.png") == (im.size, 2)
    # OME-TIFF with one channel, with two, and as a set of files. Its masks match by name
    o = TMP / "ome"; (o / "images").mkdir(parents=True); save(o / "masks/m/a.tif", m); Image.fromarray(m).save(o / "masks/m/b.png"); tifffile.imwrite(o / "images/a.ome.tif", im[None, None], ome=True, metadata={"axes": "CZYX"}); tifffile.imwrite(o / "images/b.ome.tif", np.stack([im, im]), ome=True, metadata={"axes": "CYX"})
    s = go(o); assert s.cases["a"]["status"] == "done" and "several channels" in s.cases["b"]["why"], s.cases
    save(T / "ome/one.ome.tif", im)
    with tifffile.TiffFile(o / "images/a.ome.tif") as t: about = t.ome_metadata
    about = re.sub(r"<TiffData.*?(/>|</TiffData>)", "", about, flags=re.S).replace('SizeZ="1"', 'SizeZ="2"'); id_ = lambda z: f"urn:uuid:0000000{z}-0000-0000-0000-000000000000"
    about = about.replace("</Pixels>", "".join(f'<TiffData IFD="0" FirstZ="{z}" FirstC="0" FirstT="0" PlaneCount="1"><UUID FileName="p{z}.ome.tif">{id_(z)}</UUID></TiffData>' for z in (0, 1)) + "</Pixels>")
    for z in (0, 1):
        tifffile.imwrite(T / f"ome/p{z}.ome.tif", im, description=re.sub('UUID="[^"]*"', f'UUID="{id_(z)}"', about, count=1), metadata=None)
        if z == 0: fails(lambda: readers.image(T / "ome/p0.ome.tif"), "could not be read")  # its other half is not there
    fails(lambda: readers.image(T / "ome/p0.ome.tif"), "several files")
    # only one of the two is MRC: it is said, on the page too
    for x in (f / "masks").rglob("*.mrc"): save(x.with_suffix(".tif"), readers._read(x, "x")[0].astype(np.uint8)); x.unlink()
    assert any("right way up" in n for n in go(f).run["notes"]) and kinds.survey(f)["mixed"] and not kinds.survey(tif)["mixed"]
    # over the web too. A file of another type takes the place of the old one, and a corrected mask comes back as TIFF
    app, port, _ = lab_app("types"); field = lambda name, x: (name, x.name, x.read_bytes())
    assert post(port, [field("image", f / "images/c0.mrc"), field("m", png / "masks/model_1/c0.png")], "a")[0] == 202; until(lambda: app.store.cases.get("a", {}).get("status") == "done")
    assert (app.door.folder / "images/a.mrc").is_file() and (app.door.folder / "masks/m/a.png").is_file()
    assert post(port, [field("m", tif / "masks/model_2/c0.tif")], "a")[0] == 202; until(lambda: app.store.cases["a"]["status"] == "done"); assert [x.name for x in (app.door.folder / "masks/m").iterdir()] == ["a.tif"] and len(list((app.door.folder / "replaced").rglob("a.png"))) == 1
    assert "MRC or PNG" in str(post(port, [("m", "m.gif", b"GIF89a")], "a")); app.close()
    s = Store(png / "results"); c = s.cases["c0"]; line = {"case": "c0", "files": c["files"], "judge": c["judge"]}; i = c["order"][0]
    s.say([{**line, "kind": "spot", "path": [[10, 10], [30, 10], [30, 25], [10, 25]], "says": 2}]); s.say([{**line, "kind": "decision", "outcome": "accept", "mask": i + 1, "corrected": correct.fixes(c, s.said("c0")["c0"], i)[1]}])
    s.approved.settle(); ok = s.approved.folder; assert (ok / "c0.tif").read_bytes() == (s.path / s.said("c0")["c0"]["corrected"]["file"]).read_bytes(), "a corrected mask is a TIFF, also here"
    # an approved mask keeps its own type, whatever the image is, and never carries the ending of another one
    for x, image, masks in (("png", png, None), ("mrc", TMP / "ok-mrc", ".mrc"), ("tif", TMP / "ok-mix", ".tif")):
        if masks: [(to := image / y.relative_to(tif)).parent.mkdir(parents=True, exist_ok=True) or (mrc(to.with_suffix(".mrc"), tifffile.imread(y).astype(np.int16)) if masks == ".mrc" or "images" in to.parts else shutil.copy(y, to)) for y in tif.rglob("*.tif") if "results" not in y.parts and "approved" not in y.parts]
        go(image); y = Store(image / "results"); e = y.cases["c1"]; y.say([{"case": "c1", "files": e["files"], "judge": e["judge"], "kind": "decision", "outcome": "accept", "mask": 2}])
        y.approved.settle(); w = y.approved.wanted(); assert "c1" in w and not y.approved.left and not y.approved.trouble, (x, y.approved.left, y.approved.trouble)
        for id, v in w.items():
            if not v["corrected"]: assert (y.approved.folder / f"{id}.{x}").read_bytes() == (image / f"masks/{v['source']}/{id}.{x}").read_bytes()
    file = s.said("c0")["c0"]["corrected"]["file"]; assert file.endswith("c0.tif") and tifffile.imread(s.path / file)[15, 15] == 2


def test_settings_and_agents():
    """Options from the environment, the page through a container or a tunnel, and what coding agents read."""
    run_ = lambda *a, cwd=None, **env: subprocess.run([sys.executable, str(HERE / "run.py"), *map(str, a)], capture_output=True, text=True, cwd=cwd, env={**os.environ, **{f"{NAME.upper()}_{k}": v for k, v in env.items()}})
    f = folder("env", 1)
    out = run_("run", f, OBJECT="lamella", RESULTS=str(TMP / "env-results"), MODE=""); assert out.returncode == 0 and (TMP / "env-results/run.json").is_file(), out
    assert "invalid choice: 'spoon'" in run_("run", f, OBJECT="spoon").stderr and run_("run", f, "--object", "lamella", OBJECT="spoon").returncode == 0, "the command line wins"
    # the docs on disk, also from a folder that has a folder called docs
    (TMP / "project/docs").mkdir(parents=True); out = run_("docs", cwd=TMP / "project").stdout; pages = re.findall(r"^- \[.+?\]\((.+?)\): ", out, re.M)
    assert out.startswith(f"# {SHOWN}\n\n> ") and {pathlib.Path(p) for p in pages} == set(DOCS.glob("*.md")) - {DOCS / "README.md"} and run_("docs", "quick-start").stdout.strip() == (DOCS / "quick-start.md").read_text().strip()
    app = App(); server = serve(app, 0); port = server.server_address[1]; threading.Thread(target=server.serve_forever, daemon=True).start()
    def ask(path, **headers):
        h = http.client.HTTPConnection("127.0.0.1", port); h.request("GET", path, headers=headers); r = h.getresponse(); return r.status, r.read().decode()
    code, text = ask("/llms.txt"); assert code == 200 and [p.rsplit("/", 1)[1] for p in re.findall(r"\((http.+?)\)", text)] == [pathlib.Path(p).name for p in pages]
    for p in re.findall(r"\((http.+?)\)", text):
        assert urllib.request.urlopen(p).read().startswith(b"# ")
    # another port on the way is fine. Another name, or another page of this computer, is not
    assert ask("/api/state", Host="localhost:9321", Origin="http://localhost:9321")[0] == 200 and ask("/healthz", Host="x") == (200, '{"ok":true}')
    for h in ({"Host": "lab-computer:8321"}, {"Host": "localhost.evil.example"}, {"Host": "evil.example:8321"}, {"Host": "localhost:9321", "Origin": "http://localhost:3000"}, {"Host": "localhost:9321", "Origin": "https://localhost:9321"}, {"Host": ""}):
        assert ask("/api/state", **h)[0] == 403 == ask("/llms.txt", **h)[0], h
    app.store = Store(TMP / "env-results"); app.store.run["status"] = "failed"; assert ask("/healthz")[0] == 503; server.shutdown(); server.server_close()
    # the skill: in the shared format, with the same words as the prompts on the docs page
    out = run_("skill", TMP / "skills"); text = (TMP / "skills" / NAME / "SKILL.md").read_text(); _, head, body = text.split("---\n", 2); fields = dict(x.split(": ", 1) for x in head.splitlines())
    assert out.returncode == 0 and fields["name"] == NAME and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", NAME) and len(fields["description"]) <= 1024 and ": " not in fields["description"] and len(fields["compatibility"]) <= 500, head
    jobs = [b for kind, _, b in FENCE.findall((DOCS / "coding-agent.md").read_text()) if kind == "prompt"]; assert len(jobs) == 4 == len(re.findall(r"^## ", body, re.M)) == len(re.findall(r"^- \*\*", body, re.M)) and all(b.strip() in body for b in jobs) and "```" not in body
    # one address of the repository, so that moving it is one command
    home, name = REPOSITORY, REPOSITORY.rsplit("/", 1)[1]; assert home == home.rstrip("/") and home.startswith("https://github.com/")
    for f in [*DOCS.glob("*.md"), *(HERE / "server" / x for x in ("Dockerfile", "compose.yaml", "example.env", "grounded.service"))]:
        words = f.read_text(encoding="utf-8")
        assert "git@" not in words and "git+ssh" not in words and "not public" not in words, f"{f.name} is not for a public repository"
        for line in words.splitlines():
            assert not re.search(rf"(uvx|uv tool install|uv tool run|pipx? install|pip install)\s+[\"'`]?{NAME}\b", line), f"{f.name}: on PyPI this name is another program: {line}"
            assert not re.search(r"uv tool install.*git\+|git clone|/releases/|blob/main", line) or home in line or "astral" in line, f"{f.name}: another repository: {line}"
            assert not re.search(r"[\w-]+/shared/app", line) or f"{name}/shared/app" in line or f"{home}/tree/main/shared/app" in line or "shared/app/server" in line, f"{f.name}: another repository: {line}"


def test_check_folder():
    """Before a run: did every image find its masks, and a picture that shows what the class numbers mean."""
    run_ = lambda *a: subprocess.run([sys.executable, str(HERE / "run.py"), "check-folder", *map(str, a)], capture_output=True, text=True)
    f = folder("look", 4); out = run_(f, "--object", "lamella", "--picture", TMP / "look/out/check.png"); assert out.returncode == 0 and "Every image has a mask from every model" in out.stdout and "3 crack: 0.0%  (never used" in out.stdout, out
    shown = np.array(Image.open(TMP / "look/out/check.png").convert("RGB")).astype(int); im, m = picture(0); y, x = 12 + 22, 12 + im.shape[1] + 12  # the first mask of the first image, beside it
    tint = shown[y:y + m.shape[0], x:x + m.shape[1]] - shown[y:y + m.shape[0], 12:12 + m.shape[1]]; assert (abs(tint)[m == 0].max(), abs(tint)[m == 2].sum(-1).min() > 0) == (0, True), "the colour is not where the class is"
    (f / "masks/model_2/c1.tif").unlink(); save(f / "masks/model_1/c2.tif", np.zeros((9, 9), np.uint8)); (f / "masks/model_1/extra.tif").write_bytes(b"x"); before = sorted(p.name for p in f.rglob("*"))
    out = run_(f, "--object", "lamella"); assert out.returncode == 1 and "c1: no mask from model_2" in out.stdout and "c2: The mask from model_1 is 9 x 9" in out.stdout and "extra" in out.stdout and before == sorted(p.name for p in f.rglob("*")), out
    v = TMP / "look-volume"; ball = sum((a - 20) ** 2 for a in np.ogrid[:40, :40, :40]) < 90; save(v / "images/v.tif", (50 + 100 * ball).astype(np.uint8)); save(v / "masks/a/v.tif", ball.astype(np.uint8) * 255)
    out = run_(v, "--object", "vesicle", "--picture", v / "x.png"); assert out.returncode == 0 and Image.open(v / "x.png").size[0] >= 600, out


def approved_setup(name, n=4):
    """Images c0 to c3: the tool accepts the first two, asks about c2 and sends c3 back. Which one it is, is in the first pixel."""
    f = folder(name, n)
    for i, v in enumerate((10, 10, 60, 110)[:n]):
        im = picture(i)[0]; im[0, 0] = v; save(f / f"images/c{i}.tif", im)
    spec = judge_file("by-pixel", "def judge(image, masks, *a):\n    r = good(image, masks, None, v='accept' if image[0, 0] < 50 else 'review' if image[0, 0] < 100 else 'reject')\n    r['verdict']['cautious'] = 'reject' if image[0, 0] > 100 else 'review'\n"
                      "    for x in r['masks'][:1]: x['map'] = np.zeros(image.shape); x['map'][95:115, 5:30] = 1\n    return r\n")
    s = go(f, spec=spec); s.approved.settle()
    say = lambda id, s=s, **d: s.say([{"kind": "decision", "case": id, "files": s.cases[id]["files"], "judge": s.cases[id]["judge"], **d}])
    return f, spec, s, say, f / "results/approved"


tifs = lambda way: {p.name: p.read_bytes() for p in way.glob("*") if p.suffix in (".tif", ".tiff")}
origins = lambda way: {r["file"]: (r["source"], r["accepted_by"], r["corrected"]) for r in csv.DictReader(open(way / "approved.csv"))}


def test_approved_masks():
    """One mask for each accepted image, and never another one: the way out of the tool."""
    f, spec, s, say, way = approved_setup("way-out"); mask = lambda m, i: (f / f"masks/model_{m}/c{i}.tif").read_bytes(); left = way / "NOT-COMPLETE.txt"
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for d in ("images", "masks") for p in (f / d).rglob("*.tif")}
    assert tifs(way) == {"c0.tif": mask(1, 0), "c1.tif": mask(1, 1)} and origins(way) == {"c0.tif": ("model_1", "tool", "False"), "c1.tif": ("model_1", "tool", "False")} and "1 image waits for a person: c2." in left.read_text()
    # they decide: it is there. They take it back: it is gone before that is written down, and the folder says that it is not complete
    say("c2", outcome="accept", mask=2); s.approved.settle(); assert tifs(way)["c2.tif"] == mask(2, 2) and origins(way)["c2.tif"] == ("model_2", "person", "False") and not left.exists()
    say("c2", outcome="accept", mask=3); assert tifs(way).get("c2.tif") in (None, mask(3, 2)); s.approved.settle(); assert tifs(way)["c2.tif"] == mask(3, 2)
    real = results.add_lines

    def look(file, lines): assert "c2.tif" not in tifs(way) and left.exists(), "it was still there when the decision was written"; real(file, lines)
    def full(*_): assert "c2.tif" not in tifs(way); raise OSError(28, "No space left on device")
    try:
        results.add_lines = full
        try: say("c2", outcome=None); raise AssertionError("said to be saved")
        except OSError: pass
        s.approved.settle(); assert tifs(way)["c2.tif"] == mask(3, 2) and not left.exists(), "not saved, so it is still accepted"
        results.add_lines = look; say("c2", outcome=None)
    finally:
        results.add_lines = real
    s.say([{"kind": "mode", "mode": "cautious"}]); assert tifs(way) == {}, "the tool accepts nothing in this mode"
    s.approved.settle(); assert "3 images wait" in left.read_text() and origins(way) == {}; s.say([{"kind": "mode", "mode": "balanced"}]); s.approved.settle(); assert len(tifs(way)) == 2
    c = s.cases["c1"]; place = {"kind": "answer", "case": "c1", "files": c["files"], "judge": c["judge"], "mask": 1, "place": 1}
    s.say([{**place, "says": 3}]); assert set(tifs(way)) == {"c0.tif"}, "they found a mistake in it"
    s.say([{"kind": "decision", "case": "c1", "files": c["files"], "judge": c["judge"], "outcome": "accept", "mask": 1, "corrected": "0:0=3"}]); s.approved.settle()
    fixed = (f / "results/corrected/model_1/c1.tif").read_bytes(); assert tifs(way)["c1.tif"] == fixed != mask(1, 1) and origins(way)["c1.tif"] == ("model_1", "person", "True")
    # a program writes into a file here, saves its own version, and adds one: theirs stays theirs, ours stays right, the originals are never touched
    with open(way / "c0.tif", "r+b") as x: x.seek(0); x.write(b"broken")
    save(way / "c1.tif", np.ones((9, 9), np.uint8)); save(way / "extra.tif", np.ones((9, 9), np.uint8)); theirs = {n: (way / n).read_bytes() for n in ("c0.tif", "c1.tif")}
    s.approved.settle(look=True); assert tifs(way)["c0.tif"] == mask(1, 0) and tifs(way)["c1.tif"] == fixed and "extra.tif" in tifs(way) and tifs(f / "results/not-approved") == theirs and "extra.tif" in s.approved.trouble
    (way / "extra.tif").unlink(); save(way / "c2.tif", np.ones((9, 9), np.uint8)); say("c2", outcome="accept", mask=1); s.approved.settle(); assert tifs(way)["c2.tif"] == mask(1, 2) and "c2.tif" in tifs(f / "results/not-approved")
    (way / "c0.tif").unlink(); s.approved.settle(look=True); assert tifs(way)["c0.tif"] == mask(1, 0) and s.approved.trouble is None
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before} == before and all(os.stat(way / n).st_nlink == 1 for n in tifs(way))
    # a copy of the whole folder has other dates, and lists get lost. That is no reason to call our files somebody else's
    n = len(tifs(f / "results/not-approved")); [os.utime(p) for p in way.glob("*.tif")]; s.approved.settle(look=True); (f / "results/.approved.json").unlink(); Store(f / "results").approved.settle(); assert len(tifs(way)) == 3 and len(tifs(f / "results/not-approved")) == n
    # their files change after the decision. While a page is open, and while the tool is closed
    save(f / "masks/model_1/c2.tif", np.roll(picture()[1], 5, 1)); s.approved.settle(look=True); assert set(tifs(way)) == {"c0.tif", "c1.tif"} and "c2" in left.read_text()
    im = picture(7)[0]; im[0, 0] = 10; save(f / "images/c0.tif", im); s = go(f, spec=spec); s.approved.settle(); assert set(tifs(way)) == {"c1.tif"}, "new image, old masks"
    s.put({"id": "c1", "status": "waiting", "object": "lamella", "files": "new"}); assert tifs(way) == {}, "it is judged again, so nothing holds"
    # like the image, also when the mask ends otherwise, and when a disk takes two names for one
    g = TMP / "names"; im, m = picture(); [save(g / "images" / n, im) for n in ("a.tiff", "ä b.TIF")]; [save(g / f"masks/m{k}" / n, m) for k in range(3) for n in ("a.tif", "ä b.TIF")]
    t = go(g, spec=judge_file("yes3", "def judge(*a): return good(*a)\n")); t.approved.settle(); assert len(tifs(g / "results/approved")) == 1 and [p.name for p in (g / "results/approved").glob("*.TIF")], list((g / "results/approved").iterdir())
    t.approved.paths = {"X": {"image": pathlib.Path("X.tif")}, "x": {"image": pathlib.Path("x.tif")}}; assert t.approved.names()["X"] == "X.tif" and t.approved.names()["x"].lower() != "x.tif"


def test_approved_killed():
    """Killed at any point of any change: what is in the folder is accepted and right, or it is not there. And the next start finishes the work."""
    f, spec, s, say, way = approved_setup("way-killed")
    real = {(x, k): getattr(x, k) for x, k in ((os, "replace"), (os, "rename"), (os, "unlink"), (os, "fsync"), (os, "utime"), (pathlib.Path, "touch"))}
    steps = [lambda s: say("c2", s, outcome="accept", mask=2), lambda s: say("c2", s, outcome="accept", mask=3), lambda s: say("c2", s, outcome=None), lambda s: say("c2", s, outcome="reject", next_step="image again"), lambda s: say("c2", s, outcome=None), lambda s: s.say([{"kind": "mode", "mode": "cautious"}]), lambda s: s.say([{"kind": "mode", "mode": "balanced"}]), lambda s: say("c0", s, outcome="reject", next_step="segment again")]
    for at, step in enumerate(steps):
        start = TMP / f"way-start{at}"; shutil.copytree(f / "results", start)
        for stop in range(60):
            shutil.rmtree(f / "results"); shutil.copytree(start, f / "results"); s = Store(f / "results"); left = [stop]

            def dying(act):
                def do(*a, **k):
                    if left[0] <= 0: left[0] = -1; raise OSError(5, "killed")
                    left[0] -= 1; return act(*a, **k)
                return do
            for k, act in real.items(): setattr(*k, dying(act))
            try:
                try: step(s)
                except (OSError, Problem): pass
                s.approved.settle()
            finally:
                for k, act in real.items(): setattr(*k, act)
            now = Store(f / "results"); want = {f"{i}.tif": (f / f"masks/{w['source']}/{i}.tif").read_bytes() for i, w in now.approved.wanted().items()}; there = tifs(way)
            assert all(want.get(n) == b for n, b in there.items()), (at, stop, set(there), set(want))
            assert there == want and not now.count()["review"] or (way / "NOT-COMPLETE.txt").exists(), (at, stop, "it looks complete")
            if "c2.tif" in there:  # the first thing they do now is to take it back
                shutil.copytree(f / "results", f / "again"); again = Store(f / "again"); say("c2", again, outcome=None); gone = "c2.tif" not in tifs(f / "again/approved"); again.approved.settle(); shutil.rmtree(f / "again"); assert gone, (at, stop, "a file of ours was not known as ours")
            now.approved.settle(); assert tifs(way) == want and not list((f / "results/.approving").glob("*.tmp")) and {n: tuple(v)[:1] for n, v in origins(way).items()}.keys() == want.keys(), (at, stop)
            if left[0] >= 0: break
        else:
            raise AssertionError("this must run until nothing is left to interrupt")


def test_approved_two_windows():
    """Two windows decide about the same image at once, again and again. After each decision nothing lies there that is not accepted any more."""
    f, spec, s, say, way = approved_setup("way-two"); masks = {m: (f / f"masks/model_{m}/c2.tif").read_bytes() for m in (1, 2, 3)}
    windows = s, Store(f / "results"); wrong = []

    def person(w, seed):
        rng = np.random.default_rng(seed)
        for _ in range(25):
            m = int(rng.integers(0, 4)); say("c2", w, **({"outcome": "accept", "mask": m} if m else {"outcome": None}))
            with w.approved.alone():  # nobody is in the middle of something
                w.listen(); now = w.said("c2").get("c2", {}).get("mask"); there = tifs(way).get("c2.tif")
                if there is not None and (now is None or there != masks[now + 1]): wrong.append((seed, now))
    # exactly between two steps of the other one: after the copy is made, and while a decision is being written
    a, b = windows; b.approved.settle(); commit, write, batches = a.approved.commit, results.add_lines, []

    def late(batch):
        if "c2" in batch: batches.append(1); say("c2", b, outcome=None); commit(batch); assert "c2.tif" not in tifs(way), "put there after it was taken back"
        else: commit(batch)
    a.approved.commit = late; say("c2", a, outcome="accept", mask=1); a.approved.settle(); a.approved.commit = commit; b.approved.settle(); assert batches and not a.approved.trouble, a.approved.trouble
    say("c2", a, outcome="accept", mask=1); a.approved.settle(); held = dict(a.approved.have); tmp = f / "copy.tmp"

    def slow(file, lines):
        results.add_lines = write; shutil.copy2(f / "masks/model_1/c2.tif", tmp); other = threading.Thread(target=commit, args=({"c2": (held["c2"], tmp)},)); other.start(); time.sleep(.3)
        assert "c2.tif" not in tifs(way), "put back while the decision was being written"; write(file, lines); late_.append(other)
    results.add_lines, late_ = slow, []; say("c2", b, outcome=None); late_[0].join(); assert "c2.tif" not in tifs(way); b.approved.settle()
    both = [threading.Thread(target=person, args=(w, k)) for k, w in enumerate(windows)]; [t.start() for t in both]; [t.join() for t in both]; assert not wrong, wrong
    for w in windows: w.approved.settle()
    now = Store(f / "results").said("c2").get("c2", {}).get("mask"); assert tifs(way).get("c2.tif") == (None if now is None else masks[now + 1])


def test_approved_from_the_page():
    """The folder opens, or comes as one zip file. A file that is missing breaks the download, so that nobody takes half of it for all."""
    from mask_inbox import server as web
    f, spec, s, say, way = approved_setup("way-page"); app = App(); app.show(f / "results"); server = serve(app, 0); port = server.server_address[1]; threading.Thread(target=server.serve_forever, daemon=True).start()
    def ask(path, body=None):
        h = http.client.HTTPConnection("127.0.0.1", port); h.request("GET" if body is None else "POST", path, body, {"Content-Type": "application/json"}); r = h.getresponse(); return r.status, r.read()
    app.store.approved.settle(); run = json.loads(ask("/api/state")[1])["run"]; assert (run["approved"]["ready"], run["approved"]["left"], run["warning"]) == (2, 0, None)
    with zipfile.ZipFile(io.BytesIO(ask("/results/approved.zip")[1])) as z: assert z.testzip() is None and {n.removeprefix("approved/"): z.read(n) for n in z.namelist()} == {p.name: p.read_bytes() for p in way.iterdir()} and len(z.namelist()) == 4
    opened, real, zipped = [], web.show_folder, app.store.approved.zip
    def hole(out): (way / "c1.tif").unlink(); zipped(out)
    try:
        web.show_folder = opened.append; assert ask("/api/folder", "{}") == (200, b'{"ok":true}') and opened == [way.resolve()]
        app.store.approved.settle(); app.store.approved.zip = hole
        try: ask("/results/approved.zip"); raise AssertionError("half a zip file looked like a whole one")
        except http.client.IncompleteRead: pass
    finally:
        web.show_folder, app.store.approved.zip = real, zipped
    assert len(zipfile.ZipFile(io.BytesIO(ask("/results/approved.zip")[1])).namelist()) == 4, "and the next time it is whole again"
    server.shutdown(); server.server_close(); app.close()


def add_many(f, who):
    for k in range(100):
        add_lines(f, [{"kind": "answer", "who": who, "k": k, "text": "x" * 300}])


def test_every_system():
    """What Windows and Linux do in another way than a Mac. The tool itself must not count on the letters of the system, so it is called from outside."""
    for f in (HERE / "mask_inbox").rglob("*.py"):
        odd = re.search(r"""(read_text|write_text)\((?!.*encoding)|(?<!def )(?<![.\w])open\((?!.*(encoding|"[rwa]b\+?"))|text=True""", f.read_text()); assert not odd, (f.name, odd)
    if shutil.which("uv"):  # the oldest Python we promise must be able to read all of it. We write on a newer one, where a mistake does not show
        oldest = re.search(r'requires-python = ">=([\d.]+)', (HERE / "pyproject.toml").read_text())[1]
        out = subprocess.run(["uv", "run", "--no-project", "--python", oldest, "python", "-c", "import pathlib, sys; [compile(f.read_text(encoding='utf-8'), str(f), 'exec') for d in sys.argv[1:] for f in pathlib.Path(d).rglob('*.py')]", HERE / "mask_inbox", HERE.parent / "interface"], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr[-600:]
    # two windows that save answers at the same moment
    f = TMP / "together.jsonl"; many = [multiprocessing.get_context("spawn").Process(target=add_many, args=(f, who)) for who in range(4)]
    [p.start() for p in many]; [p.join() for p in many]; assert {(x["who"], x["k"]) for x in read_lines(f)} == {(w, k) for w in range(4) for k in range(100)}, "an answer was lost"
    # any name, while what it prints goes to a file
    f, (im, m) = folder("\u7ec6\u80de \u00fc", 1), picture(); save(f / "images/gr\u00fc\u00dfe \u7ec6\u80de.tif", im); save(f / "masks/model_1/gr\u00fc\u00dfe \u7ec6\u80de.tif", m)
    if sys.platform == "linux":  # only there a name can be no text at all
        (f / os.fsdecode(b"images/caf\xe9.tif")).write_bytes(b"x")
    spec = judge_file("letters", "def judge(*a): print('\\u7ec6\\u80de'); return good(*a)\n")
    out = subprocess.run([sys.executable, str(HERE / "run.py"), "run", str(f), "--object", "lamella", "--judge", spec], capture_output=True, env={k: v for k, v in os.environ.items() if not k.startswith("PYTHON")} | {"LC_ALL": "C"})
    text = out.stdout.decode("utf-8"); assert out.returncode == 0 and "gr\u00fc\u00dfe \u7ec6\u80de: accept" in text and text.count("\n\u7ec6\u80de") == 2 and ("caf?.tif" in text) == (sys.platform == "linux"), (text, out.stderr)
    # another file with the same size and the same date is another file
    a, b = TMP / "stamp/a.tif", TMP / "stamp/b.tif"; a.parent.mkdir(); [(tifffile.imwrite(x, np.full((9, 9), k, np.uint8)), os.utime(x, (1e9, 1e9)), time.sleep(.05)) for k, x in enumerate((a, b))]
    was, word = readers.identity(a), readers.stamp(a); a.read_bytes(); assert readers.identity(a) == was; time.sleep(.05); shutil.copy2(b, a); assert a.stat().st_mtime == 1e9 and readers.identity(a) != was and readers.stamp(a) != word  # on Windows a copy keeps also this time of the file it came from
    assert 1e9 < readers.memory() < 1e14 and abs(readers.identity(a)[-1] / 1e9 - time.time()) < 60
    # a table is open in another program, which Windows does not let us replace: nobody's answer is refused for that
    if os.name == "nt":
        s = go(folder("open", 1)); c = s.cases["c0"]; hold = open(s.path / "decisions.csv")
        s.say([{"kind": "decision", "case": "c0", "files": c["files"], "judge": c["judge"], "outcome": "reject", "next_step": "image again"}]); assert "open in another program" in s.warning and Store(s.path).said()["c0"]["outcome"] == "reject"
        hold.close(); s.tables(); assert s.warning is None and "image again" in (s.path / "decisions.csv").read_text()


def test_other_computers():
    """The second address: off until a person turns it on at the page, then on until they turn it off. Only with the key, and only for cases and decisions."""
    from mask_inbox import server as web
    web.FROM["network"] = "127.0.0.1"  # not your real network, for a test
    r = Receiver(); app, port, f = lab_app("others", None, judge_file("also fine", "def judge(*a): return good(*a)\n")); results = f / "results"; file = lab.keeps(app.store.path)

    def ask(path, body=None, p=port, line=None, **headers):
        h = line or http.client.HTTPConnection("127.0.0.1", p, timeout=20); h.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), {"Content-Type": "application/json", **{k.replace("_", "-"): v for k, v in headers.items()}})
        a = h.getresponse(); return a.status, json.loads(a.read())
    out = lambda: ask("/api/lab")[1]["outside"]; heard = lambda: {(k["from"], k["what"]): k for k in out()["knocks"]}
    assert out() is None and app.state(0, None)["run"]["open"] is False and ask("/api/let-in", {"where": "moon"})[0] == ask("/api/new-key", {})[0] == ask("/api/keep-out", {})[0] == 400 and not app.second and ask("/sample/api/let-in", {"where": "network"})[0] == 400
    code, x = ask("/api/let-in", {"where": "network"}); key = x["key"]; q = out()["port"]; good = {"Authorization": f"Bearer {key}"}; assert code == 200 and re.fullmatch(r"key_[\w-]{43}", key) and ask("/api/let-in", {"where": "else"})[0] == 400
    assert out()["start"] == key[:8] and app.state(0, None)["run"]["open"] and out()["number"] is None or out()["number"].endswith(f":{q}")
    code, x = ask("/cases", p=q, **good); assert code == 200 and x["message"].startswith("It works") and heard()["127.0.0.1", "asked"]
    # nothing else is there, also with the key, and no web page can use it
    for path in ("/", "/api/state", "/api/lab", "/results/decisions.csv", "/results/cases/c0.webp", "/docs/", "/sample/", "/app.js"): assert ask(path, p=q, **good)[0] == 404 and ask(path, p=q)[0] == 401, path
    assert ask("/api/let-in", {"where": "network"}, p=q, **good)[0] == ask("/decisions", {}, p=q, **good)[0] == 404
    # a wrong key waits a second, and then the next one is looked at. The page says who it was and why, and never the key that was tried
    assert ask("/cases", p=q)[0] == 401 and "no key" in heard()["127.0.0.1", "key"]["why"] and ask("/cases", p=q, Authorization="Bearer HIDDEN")[0] == 401 and ask("/cases", p=q, **good)[0] == 429; time.sleep(1.05); assert ask("/cases", p=q, **good)[0] == 200
    assert "wrong key" in heard()["127.0.0.1", "key"]["why"] and ask("/cases", p=q, Authorization=key)[0] == 401 and "Bearer" in heard()["127.0.0.1", "key"]["why"]; time.sleep(1.05)
    assert post(q, upload(1)[:1], "bad", **good)[0] == 400 and "no mask" in heard()["127.0.0.1", "refused"]["why"]
    assert post(q, upload(1), **good, **{"X-Forwarded-For": "6.6.6.6, 192.168.1.20"})[0] == 202 and heard()["192.168.1.20", "image"]["times"] == 1  # behind Tailscale or Caddy, the last one is who called
    s = socket.create_connection(("127.0.0.1", q)); s.sendall(b"\x16\x03\x01\x02\x00\x01"); until(lambda: ("127.0.0.1", "https") in heard()); s.close()
    for i in range(70): app.knock(f"10.0.0.{i}", "key", "x")
    assert len(app.knocks) == 50
    # another key: the old one stops at once, also on a line that is open
    line = http.client.HTTPConnection("127.0.0.1", q); assert ask("/cases", line=line, **good)[0] == 200; new = ask("/api/new-key", {})[1]["key"]; assert new != key and ask("/cases", line=line, **good)[0] == 401; time.sleep(1.05); old, key, good = key, new, {"Authorization": f"Bearer {new}"}; assert ask("/cases", p=q, **good)[0] == 200
    # the address others use: only for the examples, and never with a secret in it
    for bad in ("masks.lab.example", "https://me:HIDDEN@lab.example", "https://lab.example/?key=HIDDEN"): code, x = ask("/api/outer", {"address": bad}); assert code == 400 and "HIDDEN" not in x["error"]
    ask("/api/outer", {"address": "https://masks.lab.example/cases/"}); x = ask("/api/lab")[1]; assert out()["address"] == "https://masks.lab.example" and "https://masks.lab.example/cases" in x["examples"]["else"]["send"]["curl"] and "YOUR-KEY" in x["examples"]["else"]["send"]["curl"] and "KEY" not in x["examples"]["here"]["send"]["curl"]
    # it stays on after a restart, at the same port and with the same key. If another program has the port, it says so and tries again
    until(lambda: app.store.judged() and app.store.run["status"] == "watching"); app.close(); until(lambda: not listens(q)); spec = app.spec; again = App(spec); again.serve(f, "lamella"); assert again.second.server_address[1] == q and ask("/cases", p=q, **good)[0] == 200 and again.outside()["start"] == key[:8]; again.close(); until(lambda: not listens(q))
    taken = socket.create_server(("127.0.0.1", q)); again = App(spec); again.serve(f, "lamella"); assert not again.second and str(q) in again.outside()["shut"]; taken.close(); again.let_in_again(); assert again.second and not again.outside()["shut"] and ask("/cases", p=q, **good)[0] == 200
    line = http.client.HTTPConnection("127.0.0.1", q); assert ask("/cases", line=line, **good)[0] == 200
    # off again: nobody gets in, not even on a line that was open, and it stays off
    again.keep_out(); assert ask("/cases", line=line, **good)[0] == 401 and json.loads(file.read_text())["open"] is None; until(lambda: not listens(q)); again.close(); again = App(spec); again.serve(f, "lamella"); assert not again.second and again.outside() is None; again.close()
    assert file.stat().st_mode & 0o77 == 0 or os.name == "nt"
    said = "".join(p.read_text(errors="replace") for d in (f, file.parent) for p in d.rglob("*") if p.is_file()); assert old not in said and key not in said and "HIDDEN" not in said, "a key was written down"
    # in a container the settings do it: what the page saves would be lost with the container, and it cannot know the address
    web.BOXED = True; again = App(spec); again.serve(f, "lamella"); fails(lambda: again.let_in("network"), PASSWORD); assert again.ends(1)["boxed"] and not again.second; again.close(); web.BOXED = False
    # the command wins
    p = subprocess.Popen([sys.executable, str(HERE / "run.py"), "serve", str(f), "--object", "lamella", "--no-browser", "--port", "0", "--listen", "127.0.0.1:0"], stdout=subprocess.PIPE, text=True, env={**os.environ, PASSWORD: "open sesame"})
    try:
        said = ""
        while "Cases come in" not in said: said += p.stdout.readline()
        own, theirs = int(re.search(r"127.0.0.1:(\d+)/\n", said)[1]), int(re.search(r"port (\d+) of", said)[1]); x = ask("/api/lab", p=own)[1]["outside"]
        assert x["by_command"] and x["port"] == theirs and ask("/cases", p=theirs, Authorization="Bearer open sesame")[0] == 200 and all(ask(f"/api/{w}", {"where": "network"}, p=own)[0] == 400 for w in ("let-in", "new-key", "keep-out")) and "sesame" not in json.dumps(x) + said
    finally: p.terminate(); p.communicate(timeout=20)
    web.FROM["network"] = "0.0.0.0"


def test_change_the_connection():
    """The wrong kind of object, or the wrong folder: a person can change both on the page, or disconnect. Nothing that came in is lost, and the lab's software notices only new decisions."""
    from mask_inbox import server as web
    web.FROM["network"] = "127.0.0.1"; r = Receiver(); r.up(); f, g, spec = TMP / "change", TMP / "change-to", judge_file("fine by me", "def judge(*a): return good(*a)\n"); app = App(spec); server = serve(app, 0); port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(path, body=None, p=port, **headers):
        h = http.client.HTTPConnection("127.0.0.1", p, timeout=40); h.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), {"Content-Type": "application/json", **headers}); a = h.getresponse(); return a.status, json.loads(a.read())
    last = lambda id: max((m for m in r.got if m["case"] == id), key=lambda m: m["version"], default={"version": 0, "outcome": None}); settled = lambda: not app.outbox.waiting and len(app.store.judged()) == len(app.store.cases) > 0
    say = lambda id, **d: app.store.say([{"kind": "decision", "case": id, "files": app.store.cases[id]["files"], "judge": app.store.cases[id]["judge"], **d}])
    # the wrong kind. A person decides about two of them all the same
    assert ask("/api/leave", {})[0] == 400 and ask("/api/connect", {"folder": str(f), "object": "vesicle"})[0] == 200; key = ask("/api/let-in", {"where": "network"})[1]["key"]; q = app.second.server_address[1]; good = {"Authorization": f"Bearer {key}"}; ask("/api/address", {"address": r.url})
    for i in range(3): post(q, upload(i), **good)
    until(lambda: len({m["case"] for m in r.got}) == 3 and settled()); say("c0", outcome="reject", next_step="segment again"); say("c1", outcome="reject", next_step="image again"); until(lambda: settled() and last("c1")["outcome"] == "reject"); was = {id: last(id)["version"] for id in ("c0", "c1", "c2")}; at = app.outbox.since(0)["next"]
    # what cannot work changes nothing: the lab is still connected, in and out
    (TMP / "not-mine/data").mkdir(parents=True); busy = Store(TMP / "taken/results", create=True); taken = lab.Lock(busy.path / ".lock")
    for bad in ({"folder": str(TMP / "not-mine"), "object": "lamella"}, {"folder": "x", "object": "lamella"}, {"folder": str(f), "object": "spoon"}, {"folder": str(TMP / "taken"), "object": "lamella"}): assert ask("/api/connect", bad)[0] == 400, bad
    taken.close(); assert ask("/api/lab")[1]["folder"] == str(f.resolve()) and ask("/cases", p=q, **good)[0] == 200 and app.outbox.to and lab.kept(busy.path)["open"] is None
    # the right kind: same key, same port, same address. What nobody decided is judged, and what a person decided comes back to them, never as an Accept
    assert ask("/api/connect", {"folder": str(f), "object": "lamella"})[0] == 200; until(lambda: settled() and all(last(id)["version"] > was[id] for id in was)); assert (last("c2")["outcome"], last("c0")["outcome"], last("c1")["outcome"]) == ("accept", "review", "review") and not [m for m in r.got if m["version"] > was[m["case"]] and m["case"] != "c2" and m["outcome"] == "accept"]
    assert ask("/cases", p=q, **good)[0] == 200 and len(app.outbox.since(int(at))["decisions"]) == 3; agree(f / "results", r.got)
    # another folder: the numbers go on, so a program that knows version 4 of c2 takes the new one. What came in before stays where it is
    was, at, files = last("c2")["version"], app.outbox.since(0)["next"], sorted(str(p.relative_to(f)) for p in f.rglob("*.tif")); assert ask("/api/connect", {"folder": str(g), "object": "lamella"})[0] == 200 and app.outbox.since(int(at))["decisions"] == []
    post(q, upload(5), "c2", **good); until(lambda: last("c2")["version"] > was); assert [m["case"] for m in app.outbox.since(int(at))["decisions"]] == ["c2"] and last("c2")["files"] == lab.tag(app.store.cases["c2"]["files"]) and files == sorted(str(p.relative_to(f)) for p in f.rglob("*.tif")) and (g / "images/c2.tif").is_file()
    # disconnected: nobody gets in, nothing goes out, and all of it goes on later
    r.code = 500; say("c2", outcome="accept", mask=2); until(lambda: app.outbox.trouble); assert ask("/api/leave", {})[0] == 200 and not listens(q) and post(port, upload(1))[0] == 404 and ask("/api/lab")[1]["folder"] == str(g.resolve()) and app.state(0, None)["run"]["serves"] is False
    r.code = 200; n = last("c2")["version"]; app.go_on(); app.runner.thread.join(); assert ask("/api/connect", {"folder": str(g), "object": "lamella"})[0] == 200; until(settled); assert last("c2")["mask"] == "model_2" and last("c2")["version"] == n and ask("/cases", p=q, **good)[0] == 200
    app.leave(); app.serve(g, "lamella", notify=r.url); assert ask("/api/leave", {})[0] == ask("/api/connect", {"folder": str(f), "object": "lamella"})[0] == 400 and ask("/api/lab")[1]["fixed"]
    app.close(); server.shutdown(); server.server_close(); r.server.shutdown(); r.server.server_close(); web.FROM["network"] = "0.0.0.0"


def listens(port):
    with contextlib.suppress(OSError):
        socket.create_connection(("127.0.0.1", port), 1).close(); return True


def test_decisions_since():
    """For software that asks: every decision once or more, never none, and never one that is out of date."""
    app, port, f = lab_app("since", None, judge_file("and fine", "def judge(*a): return good(*a)\n")); box = app.outbox
    for i in range(3): post(port, upload(i))
    until(lambda: len(box.since(0)["decisions"]) == 3); x = box.since(0); assert (x["next"], x["more"]) == ("3", False) and box.since(3) == {"decisions": [], "next": "3", "more": False}
    say = lambda id, **d: app.store.say([{"kind": "decision", "case": id, "files": app.store.cases[id]["files"], "judge": app.store.cases[id]["judge"], **d}]); say("c0", outcome="reject", next_step="image again"); say("c0", outcome="accept", mask=2)
    x = box.since(3); assert [(m["case"], m["mask"]) for m in x["decisions"]] == [("c0", "model_2")]; assert len(box.since(0)["decisions"]) == 3 and box.since(10 ** 9) == box.since(0), "only the newest of each, and all of them if the numbers started again"
    # in pages, and none is lost between them
    seen, at, more = [], 0, True
    while more: y = box.since(at, 1); seen += [m["case"] for m in y["decisions"]]; at, more = int(y["next"]), y["more"]
    assert sorted(seen) == ["c0", "c1", "c2"] and at == int(x["next"])
    # new files are there, not judged yet: the old decision is not told, and the number waits before it, so it is not missed either if the files turn out to be the same
    old = dict(app.store.cases["c1"]); app.store.put({**old, "status": "moving", "was": "done"}); y = box.since(0); assert {m["case"] for m in y["decisions"]} == {"c0", "c2"} and not y["more"]; app.store.put(old); assert "c1" in {m["case"] for m in box.since(int(y["next"]))["decisions"]}
    n = int(box.since(0)["next"]); want = box.since(1); app.close(); app, port, _ = lab_app("since", None, app.spec); assert app.outbox.since(1) == want and app.outbox.since(n)["decisions"] == [], "the numbers hold after a restart"; app.close()


def command(*a, **env):
    return subprocess.run([sys.executable, str(HERE / "run.py"), *map(str, a)], capture_output=True, text=True, timeout=120, env={**os.environ, **env})


def test_command_line():
    """What a stranger types first, and what a program reads."""
    f, spec, s, say, way = approved_setup("typed"); judge = ("--judge", spec); never = folder("never judged", 1)
    assert command("--version").stdout.strip() == f"{NAME} {tomllib.loads((HERE / 'pyproject.toml').read_text())['project']['version']}"
    text = command("--help").stdout; assert 0 < text.index(f"{NAME} my-images") < text.index("commands:") < text.index("--object {") < text.index("--workers") < text.index("--judge") and "\n    open" not in text
    for args, want in ((("run", f, "--object", "lamela"), "Did you mean lamella?"), (("rnu", f), f"Did you mean {NAME} run?"), (("run", f, "--wacth"), "Did you mean --watch?"), (("--objet", "lamella"), "Did you mean --object?"), ((f, "--wait", "--timeout", "0"), f"All options: {NAME} --help"), (("spoon",), "no folder called spoon"),
                       (("run", never), "--object lamella"), ((never, "--wait"), "--object lamella --wait"), ((f, "--timeout", "5m"), "need --wait"), ((f, "--wait", "--timeout", "soon"), "90s, 30m or 2h")):
        out = command(*args); assert out.returncode == 2 and want in out.stderr and not out.stdout, (args, out)
    assert not (never / "results").exists() and command("run", never / "nothing", "--object", "lamella").returncode == 1
    # what to do now, in a command that works as printed. The same folder for all, and --object only once
    out = command("run", f, *judge); assert out.returncode == 0 and str(way.resolve()) in out.stdout and f"To check this image: {NAME} " in out.stdout, out
    for given in (f, f / "results"):
        out = command("run", given, "--json", "--exit-code", *judge); x = json.loads(out.stdout); assert out.returncode == 3 and "person" not in out.stdout and "1 needs a person" in out.stderr, out
        assert (x["status"], x["images"], x["accept"], x["review"], x["reject"], x["unjudged"], x["failed"], x["waiting"], x["sent_back"], x["accepted"], x["problems"]) == ("finished", 4, 2, 1, 1, 0, 0, ["c2"], [{"case": "c3", "next_step": None, "unchanged": True}], ["c0.tif", "c1.tif"], [])
        assert pathlib.Path(x["approved"]) == way.resolve() and x["open"].startswith(f"{NAME} ") and str(f.resolve()) in x["open"] and not (f / "results/results").exists()
    loud = judge_file("loud", "def judge(*a): print('the judge talks'); return good(*a)\n"); out = command("run", f, "--results", TMP / "loud", "--json", "--object", "lamella", "--judge", loud); assert json.loads(out.stdout)["accept"] == 4 and "the judge talks" in out.stderr
    save(f / "images/bad.tif", picture()[0]); out = command("run", f, "--json", *judge); x = json.loads(out.stdout); assert out.returncode == 3 and [p["case"] for p in x["problems"]] == ["bad"] and "no mask" in x["problems"][0]["why"]; (f / "images/bad.tif").unlink()
    # the page opens on the folder: with what is judged, or with the one question. And view takes either folder
    def first(*args, **env):
        p = subprocess.Popen([sys.executable, str(HERE / "run.py"), *map(str, args), "--no-browser", "--port", "0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env={**os.environ, **env})
        try:
            line = p.stdout.readline(); assert "http" in line, (line, p.poll() is not None and p.stderr.read()); return json.loads(urllib.request.urlopen(line.split()[-1] + "api/state").read()), p
        finally: p.terminate(); p.wait(30)
    x, _ = first(f, *judge); assert x["open"] and x["run"]["folder"] == str(f.resolve()) and x["run"]["wait"] is None
    x, _ = first(never); assert x["open"] is False and x["asks"] == str(never.resolve()) and not (never / "results").exists()
    for given in (f, f / "results"): assert first("view", given)[0]["run"]["total"] == 5
    out = command("view", never); assert out.returncode == 1 and f"{NAME} " in out.stderr
    x, p = first(f, *judge, SSH_CONNECTION="10.0.0.1 50000 10.0.0.2 22"); assert "ssh -L " in (said := p.stdout.read()) and "@10.0.0.2" in said and x["run"]["approved"]["open"] is False


def test_wait_for_the_person():
    """The circle with a coding agent: judge, the person decides on the page, the command ends by itself, new masks for what was sent back, and the same command again."""
    f, spec, s, say, way = approved_setup("agent"); shutil.rmtree(f / "results"); (TMP / "short.py").write_text(f"import sys\nsys.path.insert(0, {str(HERE)!r})\nif __name__ == '__main__':\n    from mask_inbox import cli, server\n    server.Wait.GRACE = 3\n    sys.exit(cli.main())\n")
    class Agent:
        def __init__(self, *more):
            self.p = subprocess.Popen([sys.executable, str(TMP / "short.py"), str(f), "--wait", "--no-browser", "--port", "0", "--judge", spec, *more], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True); self.said = []
            threading.Thread(target=lambda: [self.said.append(line) for line in self.p.stderr], daemon=True).start()
        def page(self):
            until(lambda: any("http" in x for x in self.said) or self.p.poll() is not None); self.at = next(x for x in self.said if "http" in x).split()[-1]; until(lambda: self.ask("state")["run"]["status"] != "running"); return self
        def ask(self, what, body=None):
            try: return json.loads(urllib.request.urlopen(urllib.request.Request(f"{self.at}api/{what}", body and json.dumps(body).encode(), {"Content-Type": "application/json"})).read())
            except urllib.error.HTTPError as e: return json.loads(e.read())
        def decide(self, id, **d):
            c = next(c for c in self.ask("state")["cases"] if c["id"] == id); return self.ask("say", {"lines": [{"kind": "decision", "case": id, "files": c["files"], "judge": c["judge"], **d}]})
        def left(self): return self.ask("state")["run"]["wait"]["left"]
        def end(self):  # never without a limit: a check that hangs holds the lock, and with it everybody else
            try: code = self.p.wait(90)
            except subprocess.TimeoutExpired: self.p.kill(); raise AssertionError(f"it did not end: {self.said}")
            return code, json.loads(self.p.stdout.read())
    a = Agent("--object", "lamella").page(); assert a.left() is None and "waits for your decisions" in a.ask("open", {"folder": str(f), "object": "lamella"})["error"]
    assert a.decide("c2", outcome="reject", next_step="segment again") == {"ok": True}; until(lambda: a.left() is not None); assert a.p.poll() is None
    a.decide("c2", outcome=None); time.sleep(4); assert a.p.poll() is None and a.left() is None, "they took it back, so it must go on waiting"
    a.decide("c2", outcome="reject", next_step="segment again"); until(lambda: a.left() is not None); a.ask("handback", {"now": False}); time.sleep(4); assert a.p.poll() is None and a.ask("state")["run"]["wait"]["stay"], "they said: not yet"
    a.decide("c2", outcome=None); a.decide("c2", outcome="reject", next_step="segment again"); code, x = a.end()
    assert code == 0 and x["status"] == "finished" and x["sent_back"] == [{"case": "c2", "next_step": "segment again"}, {"case": "c3", "next_step": None}] and x["accepted"] == ["c0.tif", "c1.tif"] and x["waiting"] == [] and x["open"] is None
    # the next round: new masks for both. Only these are judged, and one needs the person. Meanwhile the folder does not look complete
    for k in (1, 2, 3): save(f / f"masks/model_{k}/c2.tif", np.roll(picture()[1], 4 + k, 1))
    im = picture(9)[0]; im[0, 0] = 10; save(f / "images/c3.tif", im); [save(f / f"masks/model_{k}/c3.tif", np.roll(picture()[1], 8 + k, 1)) for k in (1, 2, 3)]
    a = Agent().page(); assert (way / "NOT-COMPLETE.txt").exists() and sorted(c["id"] for c in a.ask("state")["cases"] if c["said"].get("outcome") or c["verdict"]["balanced"] == "accept") == ["c0", "c1", "c3"]
    a.decide("c2", outcome="accept", mask=2); code, x = a.end(); assert code == 0 and (x["status"], x["accept"], x["sent_back"], x["accepted"]) == ("finished", 4, [], ["c0.tif", "c1.tif", "c2.tif", "c3.tif"]) and not (way / "NOT-COMPLETE.txt").exists()
    assert tifs(way)["c2.tif"] == (f / "masks/model_2/c2.tif").read_bytes() and tifs(way)["c3.tif"] == (f / "masks/model_1/c3.tif").read_bytes()
    # nothing waits: it ends at once, without a page
    a = Agent(); code, x = a.end(); assert code == 0 and x["status"] == "finished" and not any("http" in line for line in a.said)
    # handed back early, the time is up, and stopped from outside (not with Ctrl-C, which a job in the background ignores): each says what still waits
    save(f / "masks/model_1/c2.tif", np.roll(picture()[1], 9, 1))
    a = Agent().page(); a.ask("handback", {"now": True}); code, x = a.end(); assert code == 0 and (x["status"], x["waiting"]) == ("stopped", ["c2"]) and x["open"]
    a = Agent("--timeout", "4s", "--exit-code"); code, x = a.end(); assert code == 3 and (x["status"], x["waiting"]) == ("timeout", ["c2"])
    if os.name != "nt": a = Agent().page(); a.p.send_signal(signal.SIGTERM); code, x = a.end(); assert code == 130 and (x["status"], x["waiting"]) == ("stopped", ["c2"])


def test_the_look_comes_along():
    """The font and the pictures of the first page come from the tool itself, so the page looks the same without a network. The browser may keep them."""
    web = HERE / "mask_inbox/web"; style = (web / "style.css").read_text(encoding="utf-8"); app = App(); server = serve(app, 0); threading.Thread(target=server.serve_forever, daemon=True).start()
    files = re.findall(r'(?:src|href)="([\w-]+\.\w+)"', (web / "index.html").read_text(encoding="utf-8")) + re.findall(r"url\((.+?)\)", style) + re.findall(r'src="([\w-]+\.webp)"', (web / "start.js").read_text(encoding="utf-8"))
    assert {"inter.woff2", "start-image.webp", "start-mask.webp"} <= set(files) and "SIL OPEN FONT LICENSE" in (web / "inter-LICENSE.txt").read_text(encoding="utf-8")
    for f in set(files):
        for at in ("", "sample/"):
            with urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}/{at}{f}") as r:
                assert r.read() == (web / f).read_bytes(), f
                assert ("max-age" in r.headers["Cache-Control"], r.headers["Content-Type"]) == (True, {"woff2": "font/woff2", "webp": "image/webp", "svg": "image/svg+xml"}[f.split(".")[-1]]) if f.endswith(("woff2", "webp", "svg")) else "no-store" in r.headers["Cache-Control"], f
    assert (web / "inter.woff2").stat().st_size < 60_000, "the font grew"
    f = lambda sure: {"by": [2, 2, 0], "sure": sure}; names = ("Background", "Platinum", "Lamella", "Crack", "Vacuum")
    assert (judging.question([f(False)], names, False), judging.question([f(False)] * 4, names, False), judging.question([f(True)], names, False)) == ("No clear mistake. Check 1 place.", "No clear mistake. Check 4 places.", "Is it lamella or background?")
    server.shutdown(); server.server_close(); app.close()


def test_pipelines():
    """What a pipeline holds on to: how the command ends, and the table. The examples themselves were run by hand (examples/README.md)."""
    run = lambda f, *more: subprocess.run([sys.executable, HERE / "run.py", "run", f, "--object", "lamella", *more], capture_output=True, text=True).returncode
    f = folder("pipe", 2); table = f / "results/decisions.csv"; assert run(f) == 0 and (f / "results/approved/approved.csv").is_file()
    (f / "images/c1.tif").write_bytes(b"II*\0damaged"); assert run(f) == 3 and {r["case"]: r["outcome"] for r in csv.DictReader(open(table))}["c1"] == "review"
    assert run(TMP / "not there") == 1 and run(f, "--nonsense") == 2
    page = (DOCS / "pipelines.md").read_text(); assert re.findall(r"^\| (\d+) \|", page, re.M) == ["0", "3", "1", "2", "130"]
    columns = next(csv.reader(open(f / "results/approved/approved.csv")))  # the columns that the examples read are there
    for x in ("snakemake/Snakefile", "nextflow/main.nf"):
        text = (HERE / "examples" / x).read_text(); used = set(re.findall(r"""row(?:\.|\[['"])(\w+)""", text)); assert used == {"case", "file"} <= set(columns), (x, used)
        assert "-eq 3 ]" in text and "results/approved/approved.csv" in text


def test_a_copy_of_the_folder():
    """Somebody opens a copy of a folder with decisions, for example a backup. All decisions are there, and from then on the two are apart."""
    f, spec, s, say, way = approved_setup("first"); say("c2", outcome="accept", mask=2); s.approved.settle(); copy = TMP / "backup"; shutil.copytree(f, copy); judge = ("--judge", spec)
    for given in (copy, copy / "results"):
        out = command("run", given, "--json", *judge); x = json.loads(out.stdout); assert out.returncode == 0 and x["accepted"] == ["c0.tif", "c1.tif", "c2.tif"] and "4 of 4 images were judged before" in out.stderr and x["results"] == str((copy / "results").resolve()), out
    out = command("run", copy, "--results", f / "results", *judge); assert "another folder" in out.stderr and "Add --results" in out.stderr, "this is no copy"
    theirs = Store(copy / "results"); c = theirs.cases["c2"]; theirs.say([{"kind": "decision", "case": "c2", "files": c["files"], "judge": c["judge"], "outcome": None, "mask": None}]); theirs.approved.stop()
    assert "outcome" not in theirs.said()["c2"] and Store(f / "results").said()["c2"]["outcome"] == "accept"


def test_the_last_folder():
    """What the tool knows about the folders of before: which was the last, where its results are, and the same for the folder around it. Also after a start at another port, so it is not for the browser to know."""
    from mask_inbox import server
    spec = judge_file("last", "def judge(*a): return good(*a, v='review')\njudge.placeholder = False\n"); f, g = folder("last one", 2).resolve(), folder("last around/set", 1).resolve(); app = App(spec); done = lambda: app.runner.thread.join()
    app.open(f, "lamella", TMP / "far away"); done(); c = app.store.cases["c0"]; say = lambda **d: app.store.say([{"case": "c0", "files": c["files"], "judge": c["judge"], "kind": "decision", "mask": None, **d}]); say(outcome="accept", mask=2)
    app.open(g.parent, "lamella"); done(); assert app.store.path == g / "results", "the folder around it is the same folder"
    new = App(spec); assert new.recent[:2] == [str(g), str(f)] == new.state(0, None)["recent"][:2] and new.sample.recent == [], "the sample is not remembered, and not offered a folder"
    assert pathlib.Path(new.look(str(f))["results"]) == (TMP / "far away").resolve() and new.look(str(f))["before"]["object"] == "lamella"
    new.open(f, ""); new.runner.thread.join(); assert new.store.said()["c0"]["outcome"] == "accept" and new.store.path == (TMP / "far away").resolve() and new.recent[0] == str(f); fails(lambda: new.open(folder("last, new", 1), ""), "Say what is in the images")
    # a place that came with the command is taken by the first folder. The next one goes into its own
    one = App(spec, results=TMP / "one place"); h = folder("last h", 1).resolve(); one.open(h, "lamella"); one.runner.thread.join(); k = folder("last k", 1).resolve(); assert pathlib.Path(one.look(str(k))["results"]) == k / "results"; one.open(k, "lamella"); one.runner.thread.join(); assert pathlib.Path(one.look(str(h))["results"]) == (TMP / "one place").resolve()
    # another object: decided again, and the page knows that it was not the files. Back again, it holds again. A command does not do this by accident
    fails(lambda: app.open(f, "other:Nucleus"), "your decisions about lamella"); app.open(f, "other:Nucleus", change=True); done(); s = app.store.said()["c0"]; assert (s["held"], s["earlier"]) == ("kind", "accept") and not list((app.store.path / "approved").glob("*.tif")), s
    app.open(f, "lamella", change=True); done(); app.store.approved.settle(); assert app.store.said()["c0"]["outcome"] == "accept" and [x.name for x in (app.store.path / "approved").glob("*.tif")] == ["c0.tif"]
    # a place that cannot be used does not stop what is at work
    runner = app.runner; fails(lambda: app.open(h, "lamella", g / "masks"), "Choose another place"); assert app.runner is runner and not runner.stopping.is_set()
    # what people paste
    if os.name != "nt":
        for x in (f"“{f}”", str(f).replace(" ", "\\ "), f"{f}/", str(f)[1:]):
            assert app.look(x)["folder"] == str(f), x
        assert app.folders("~nobody-has-this-name")["names"] == []; fails(lambda: app.look("~nobody-has-this-name/x"), "whole path")
    # what is found, what is missing
    e = TMP / "half"; e.mkdir(); fails(lambda: app.look(str(e)), "is empty", "images, and masks"); save(e / "a.tif", picture()[0]); fails(lambda: app.look(str(e)), "in this folder itself", "images, and masks"); (e / "images").mkdir(); fails(lambda: app.look(str(e)), "has images, and no folder masks"); (e / "masks/m").mkdir(parents=True); (e / "images/a.jpg").write_bytes(b"x"); fails(lambda: app.look(str(e)), "no images to check", "not TIFF, MRC or PNG: images/a.jpg")
    save(e / "images/b.tif", picture()[0]); save(e / "masks/m/b_mask.tif", picture()[1]); assert "A mask needs the name of its image." in app.look(str(e))["notes"][0]
    # the tool was started already, by this user: the usual port says so. Another program there, or another user, is not it
    was, whose = server.USUAL, server.whose; s = serve(app, 0); server.USUAL = s.server_address[1]; threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        assert server.running() == f"http://127.0.0.1:{server.USUAL}/"; real = whose(); server.whose = lambda n=iter(("somebody", real)): next(n); assert server.running() is None
    finally:
        server.USUAL, server.whose = was, whose; s.shutdown(); s.server_close(); [a.close() for a in (app, new, one)]


def test_the_terminal_says_when_the_lab_is_away():
    """Nobody may look at the page of a server. One line when decisions stop going out, one when they go out again, and none for each try."""
    said = []; real = print
    import builtins
    builtins.print = lambda *a, **k: said.append(" ".join(map(str, a))) if k.get("file") is sys.stderr else real(*a, **k)
    try:
        r = Receiver(); app, port, f = lab_app("terminal", r.url, judge_file("yes5", "def judge(*a): return good(*a)\n"))  # down from the start
        post(port, upload(1)); post(port, upload(2)); until(lambda: app.outbox.down[1] >= 4 or len(said) > 1); assert len(said) == 1 and f"http://127.0.0.1:{r.port}: it " in said[0] and "HIDDEN" not in said[0], said
        r.up(); until(lambda: len(said) == 2 and not app.outbox.waiting); assert said[1].endswith("takes decisions again."), said  # all of them, or the next line refuses three and not two
        r.code = 401; post(port, upload(3)); post(port, upload(4)); until(lambda: len(app.outbox.later) == 2 and all(x[1] >= 4 for x in app.outbox.later.values())); assert len(said) == 3 and "answers with error 401" in said[2], said
        r.code = 200; until(lambda: not app.outbox.waiting); until(lambda: len(said) > 3); time.sleep(1); assert len(said) == 4 and "again" in said[3], said
        app.close(); r.server.shutdown(); r.server.server_close()
    finally:
        builtins.print = real


def test_counts_are_the_files():
    """What is said to be approved is never more than what is in the folder. What is held back is said apart, with the reason."""
    f, spec, s, say, way = approved_setup("counts"); from mask_inbox import cli
    import argparse
    def told(store, **args):
        out = io.StringIO(); cli.tell(out, store, "finished", argparse.Namespace(**{"judge": "built-in", "before": {}, "maps": {}, "exit_code": False, **args})); return json.loads(out.getvalue())
    say("c2", outcome="accept", mask=2); s.approved.settle(); x = told(s); assert (x["accept"], x["held_back"], x["problems"], x["mode"], x["open"]) == (3, 0, [], "balanced", None) and x["accept"] == len(x["accepted"]) == len(tifs(way))
    save(f / "masks/model_2/c2.tif", np.roll(picture()[1], 6, 1)); save(way / "mine.tif", picture()[1])  # they changed the mask after they accepted it, and put one of their own there
    app = App(); app.show(f / "results"); app.store.approved.settle(); run = app.state(0, None)["run"]["approved"]; assert (run["ready"], run["left"]) == (2, 1) and "changed" in run["why"]
    x = told(app.store); assert (x["accept"], x["held_back"], x["accepted"]) == (2, 1, ["c0.tif", "c1.tif"]) and [p.get("case") or p["file"] for p in x["problems"]] == ["c2", "mine.tif"] and x["accept"] + x["held_back"] + x["review"] + x["reject"] + x["unjudged"] == x["images"] and x["open"]
    assert cli.ends(argparse.Namespace(exit_code=False), app.store, "finished") == 3
    # somebody overwrites a file while the page is open: the page finds it by itself
    (way / "c0.tif").write_bytes(b"x"); app.store.approved.looked = 0; app.state(0, None); app.store.approved.settle(); assert tifs(way)["c0.tif"] == (f / "masks/model_1/c0.tif").read_bytes()
    # sent back, and the same files again: that was no new try
    out = command("run", f, "--json", "--judge", spec); x = json.loads(out.stdout); assert x["sent_back"] == [{"case": "c3", "next_step": None, "unchanged": True}] and out.returncode == 0 and x["waiting"] == ["c2"]
    save(f / "masks/model_1/c3.tif", np.roll(picture()[1], 6, 1)); assert json.loads(command("run", f, "--json", "--judge", spec).stdout)["sent_back"] == [{"case": "c3", "next_step": None}]
    app.close()


def test_flat_images_and_volumes():
    """Our judge knows vesicles and placenta as volumes, and lamellae as flat images. For the others it has no limits, so it must not accept them, and no error from inside it reaches a person."""
    from mask_inbox import look
    im, m = picture(shape=(64, 64)); m = np.zeros((64, 64), np.uint8); m[10:50, 10:50] = 1
    for name, (a, b) in {"flat": (im, m), "deep": (np.stack([im] * 12), np.stack([m * 0] * 3 + [m] * 9))}.items():
        save(TMP / name / "images/a.tif", a); [save(TMP / name / f"masks/m{k}/a.tif", b) for k in range(3)]
    for name, object, words in (("flat", "vesicle", "needs volumes, and these images are flat"), ("flat", "placenta", "needs volumes, and these images are flat"), ("deep", "lamella", "needs flat images, and these images are volumes")):
        s = go(TMP / name, TMP / f"r-{name}-{object}", object); c = s.cases["a"]; assert words in s.run["notes"][0] and c["status"] == "failed" and set(c["verdict"].values()) == {"review"} and "right object?" in c["why"] and "Error" not in json.dumps(c), c
        said = []; assert not look.check(TMP / name, object, say=said.append) and any(words in x for x in said) and "can read them all" not in said[-1], said
    for name, object in (("flat", "lamella"), ("deep", "vesicle"), ("flat", "other:Thing"), ("deep", "other:Thing")):
        s = go(TMP / name, TMP / f"r-{name}-ok-{object[:5]}", object); assert s.cases["a"]["status"] == "done" and not any("right object" in n for n in s.run["notes"]), s.cases["a"]
        said = []; assert look.check(TMP / name, object, say=said.append) and any("Add --picture" in x for x in said)
    # colours are not slices: such a picture is neither flat nor a volume, and is refused for its colours only
    rgb = np.stack([im] * 3, -1); save(TMP / "mixed kinds/images/a.tif", im); save(TMP / "mixed kinds/images/rgb.tif", rgb); Image.fromarray(rgb).save(TMP / "mixed kinds/images/rgb2.png"); tifffile.imwrite(TMP / "mixed kinds/images/channels.tif", np.stack([im] * 3), imagej=True, metadata={"axes": "CYX"})
    for n in ("a", "rgb", "rgb2", "channels"): save(TMP / f"mixed kinds/masks/m/{n}.tif", m)
    s = go(TMP / "mixed kinds", TMP / "r-mixed"); assert not any("right object" in n for n in s.run["notes"]) and [s.cases[n]["status"] for n in ("a", "rgb", "rgb2", "channels")] == ["done"] + ["failed"] * 3 and all("in colour" in s.cases[n]["why"] for n in ("rgb", "rgb2", "channels")), s.run["notes"]
    both = judge_file("both", "def judge(*a): return good(*a)\n"); assert go(TMP / "flat", TMP / "r-own", "vesicle", spec=both).cases["a"]["status"] == "done", "a judge of their own may take both"


def test_scripts_fit_together():
    """The page loads several scripts that share their names. The same name twice, and the page stays empty."""
    if not shutil.which("node"):
        return print("    skipped: needs node")
    web = HERE / "mask_inbox/web"; names = re.findall(r'<script src="(.+?)">', (web / "index.html").read_text(encoding="utf-8")); assert len(names) > 1
    from mask_inbox.server import WEB
    page = (web / "index.html").read_text(encoding="utf-8"); assert {f"/{x}" for x in re.findall(r'(?:src|href)="([\w-]+\.\w+)"', page)} <= set(WEB), "the page asks for a file that the server does not hand out"
    (TMP / "all.js").write_text("\n".join((web / n).read_text(encoding="utf-8") for n in names), encoding="utf-8")
    out = subprocess.run(["node", "--check", str(TMP / "all.js")], capture_output=True, text=True); assert out.returncode == 0, out.stderr[:400]


def test_error_maps_as_files():
    """The same map as the page shows, in the size of the image, and it follows what the person said."""
    from mask_inbox import errormaps, server as web
    f, im = TMP / "maps", picture(shape=(1000, 1600)); pic, good = im; good = good * 0; good[300:700, 400:1101] = 2; bad = good.copy(); bad[500:560, 601:701] = 0; worse = bad.copy(); worse[350:400, 500:600] = 0
    for k, n in enumerate(("a", "A b", "=c")): save(f / f"images/{n}.tif", pic); save(f / f"masks/m1/{n}.tif", bad); save(f / f"masks/m2/{n}.tif", good); save(f / f"masks/m3/{n}.tif", good if k else worse)
    s = go(f, spec=judge_file("maps", "def judge(image, masks, *a):\n    r = good(image, masks, None, v='review')\n    for x, m in zip(r['masks'], masks): x['map'] = np.mean([m != o for o in masks], 0) * 1.5\n    return r\n")); c = s.cases["a"]; step = c["step"][0]; assert step == 3
    out, n = errormaps.write(s); rows = list(csv.DictReader(open(out / "error-maps.csv"))); assert n == 3 and {r["case"]: (r["file"], r["mask"], r["source"], r["rank"]) for r in rows}["a"] == ("a.tif", "1", "m1", "1") and sorted(p.name for p in out.iterdir()) == sorted(["=c.tif", "A b.tif", "a.tif", "=c.csv.gz", "A b.csv.gz", "a.csv.gz", "error-maps.csv", "places.csv"])
    page = lambda j=0: np.frombuffer(gzip.decompress((f / f"results/cases/{c['file']}.masks.gz").read_bytes()), "<u2").reshape(3, *c["size"][::-1])[j] >> 10
    there = lambda name="a.tif": tifffile.imread(out / name); m = there(); assert m.shape == pic.shape and m.dtype == np.uint8 and ((m[::step, ::step] > 0) == (page() > 0)).all() and set(np.unique(m)) - {0} and set(np.unique(m)) - {0} == {round(255 * (.5 + v / 126)) for v in np.unique(page()) if v}
    assert m[530, 650] >= 130 and not m[200, 200] and not m[320, 420], "it must lie where the masks differ"
    say = lambda **d: s.say([{"case": "a", "files": c["files"], "judge": c["judge"], **d}]); again = lambda which="best": errormaps.write(s, which)
    # the same as a table: each pixel in doubt with its position and value, and each place
    pixels = lambda name="a", d=None: list(csv.DictReader(io.StringIO(gzip.decompress(((d or out) / f"{name}.csv.gz").read_bytes()).decode()))); spots = lambda d=None: list(csv.DictReader(open((d or out) / "places.csv"))); l = pixels()
    drawn = np.zeros(m.shape); [drawn.__setitem__((int(p["y"]), int(p["x"])), float(p["value"])) for p in l]; assert len(l) == (m > 0).sum() == int(next(r for r in rows if r["case"] == "a")["lines"]) and (abs(drawn - m / 255) < .006).all() and {(p["case"], p["source"], p["slice"]) for p in l} == {("a", "m1", "1")}
    assert pixels("=c")[0]["case"] == "'=c", "a name must not run in a spreadsheet"; q = next(p for p in spots() if p["case"] == "A b"); assert (q["place"], q["mask_says"], q["others_say"]) == ("1", "Background", "Lamella") and int(q["x0"]) <= 601 and int(q["y1"]) >= 560 and .5 <= float(q["value"]) <= 1 and abs(int(q["size"]) - 6000) < 400, q
    assert [len(x["flags"]) for x in c["masks"]] == [1, 1, 2] or c["masks"][0]["flags"], c["masks"]
    say(kind="answer", mask=1, place=1, says="mask"); again(); assert (there() > 0).sum() < (m > 0).sum() and there()[530, 650] == 0 and not any(p["case"] == "a" and p["place"] == "1" for p in spots()), "they looked there, so it is not in doubt any more"
    say(kind="answer", mask=1, place=1, says=None); box = [[600, 480], [720, 480], [720, 580], [600, 580]]; again(); assert (there() == m).all(); say(kind="spot", spot=None, path=box, says=3); again(); assert there()[530, 650] == 0, "they drew around it and said what it is"
    # of the mask that was accepted, so that it belongs to the file in approved
    s.say([{"kind": "decision", "case": "a", "files": c["files"], "judge": c["judge"], "outcome": "accept", "mask": 3}]); again(); assert next(r for r in csv.DictReader(open(out / "error-maps.csv")) if r["case"] == "a")["source"] == "m3"
    again("all"); rows = list(csv.DictReader(open(out / "error-maps.csv"))); assert len(rows) == 12 and (out / "m2/A b.tif").is_file() and all((out / r["file"].removeprefix("'")).is_file() for r in rows)
    (out / "mine.txt").write_text("my own"); again(); assert not (out / "m2/A b.tif").exists() and (out / "=c.tif").is_file() and (out / "mine.txt").read_text() == "my own"
    (out / "error-maps.csv").unlink(); fails(lambda: again(), "did not come from this tool")
    # a volume
    g = TMP / "maps-deep"; v = np.zeros((70, 300, 260), np.uint8); v[10:50, 50:200, 50:200] = 1; w = v.copy(); w[20:30, 60:120, 60:120] = 0
    save(g / "images/v.tif", np.random.default_rng(0).integers(0, 255, v.shape, np.uint8)); [save(g / f"masks/m{k}/v.tif", x) for k, x in enumerate((w, v, v))]
    s2 = go(g, object="vesicle", spec=judge_file("maps2", "def judge(image, masks, *a):\n    r = good(image, masks, None)\n    for x, m in zip(r['masks'], masks): x['map'] = (m != masks[1]).astype(float)\n    return r\n")); e = s2.cases["v"]; out2, _ = errormaps.write(s2, "all")
    m = tifffile.imread(out2 / "m0/v.tif"); wrong = w != v; assert e["step"] == [2, 2] and m.shape == v.shape and ((m > 0) == wrong).mean() > .999 and m[25, 90, 90] == 255, (m.shape, e["step"])
    l = pixels("v", out2 / "m0"); assert len(l) == (np.frombuffer(gzip.decompress((g / f"results/cases/{e['file']}.masks.gz").read_bytes()), "<u2").reshape(3, 35, 150, 130)[0] >> 10 > 0).sum() and all(wrong[int(p["slice"]) - 1, int(p["y"]), int(p["x"])] for p in l) and {int(p["y"]) % 2 for p in l} == {0}, "one line for each block"
    assert [(p["mask"], p["slice"]) for p in spots(out2)] == [("1", p["slice"]) for p in spots(out2)]
    # pictures to look at: in colour, three slices of a volume, and the colours of the page
    from mask_inbox import look; seen, _ = errormaps.write(s, what="pictures"); im = np.asarray(Image.open(seen / "a.png")); near = lambda rgb, a=im: (abs(a.astype(int) - rgb).sum(-1) < 12).sum(); assert near(look.palette()["classes"][1]) > 300 and im.shape[1] > 1000 and near(look.palette()["doubt"][-1]) > 50 and near(look.palette()["one"]) == 0
    deep = np.asarray(Image.open(errormaps.write(s2, what="pictures")[0] / "v.png")); assert deep.shape[0] > 3 * 600 and near(look.palette()["one"], deep) > 300, (deep.shape, near(look.palette()["one"], deep))
    # from the page and from the command line
    app = App(); app.show(g / "results"); server = serve(app, 0); port = server.server_address[1]; threading.Thread(target=server.serve_forever, daemon=True).start(); opened, real = [], web.show_folder
    post = lambda path, **d: json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/api/{path}", json.dumps(d).encode(), {"Content-Type": "application/json"})).read())
    got = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/export?what=error-maps&since=all").read()); assert got["images"] == 1 and got["files"]["error-maps"] == 1 and got["size"] > 0 and got["last"] is None and not got["why"], got
    try:
        web.show_folder = opened.append; x = post("export", what="error-maps", since="all"); post("show", id=x["id"]); from mask_inbox import exports; assert opened == [exports.find(app.store, x["id"])] and opened[0].parent == (g / "results/exports").resolve()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/results/exports/{x['id']}.zip") as a, zipfile.ZipFile(io.BytesIO(a.read())) as z: assert z.testzip() is None and {n.partition("/")[2] for n in z.namelist()} == {"README.txt", "export.json", "error-maps/error-maps.csv", "error-maps/places.csv", "error-maps/v.tif", "error-maps/v.csv.gz"}
        for bad in ({"what": "../masks"}, {"what": "masks", "since": "x"}, {"what": ""}):
            try: post("export", **bad); raise AssertionError(bad)
            except urllib.error.HTTPError as e: assert e.code == 400 and json.loads(e.read())["error"]
        try: post("show", id="0" * 16); raise AssertionError("shown")
        except urllib.error.HTTPError as e: assert "not there" in json.loads(e.read())["error"]
    finally: web.show_folder = real
    server.shutdown(); server.server_close(); app.close()
    shutil.rmtree(out2); got = command("run", g, "--error-maps", "all", "--json", "--judge", TMP / "judges/maps2/j.py:judge"); x = json.loads(got.stdout); assert x["error_maps"] == str(out2) and x["pictures"] is None and len(list(out2.rglob("*.tif"))) == 4, got
    assert "under Export" in command(g, "--error-maps", "best").stderr


def test_what_comes_next():
    """The order and the reason, as plain numbers."""
    from mask_inbox import upnext
    def case(id, score=.5, at=0, masks=1, source="m", places=(), quality=.5, **more):
        flags = [{"size": s, "sure": sure} for s, sure in places]
        return {"id": id, "status": "done", "at": at, "size": [10, 10], "slices": 1, "order": list(range(masks)), "masks": [{"source": source, "rank_score": score, "quality": quality, "flags": flags}] * masks, "object": "x", "classes": [], "judge": "j", **more}
    some = [case("a", .5, 3), case("b", .2, 4), case("c", .9, 1), case("d", .3, 2)]; say = lambda turn=0, ours=True, alike=0, w=some: upnext.choose(w, turn, ours, alike)
    assert say() == (["b", "d", "a", "c"], "Lowest score") and say(4) == (["c", "b", "d", "a"], "Waited longest") and say(9)[0][0] == "c" and say(5)[1] == "Lowest score"
    assert say(w=[{**c, "masks": [{**c["masks"][0], "quality": None}]} for c in some])[1] == "Looks worst", "no number on the page, so no word about a score"
    assert say(alike=lambda c: 3 if c["id"] == "b" else 0)[1] == "Lowest score. 3 more like it" and say(4, alike=lambda c: 3 if c["id"] == "b" else 0)[1] == "Waited longest"
    # only what is true: one image alone, or all with the same score, is not the lowest, and waits no longer than another
    assert say(w=some[:1]) == (["a"], "") and say(4, w=some[:1]) == (["a"], "") and say(w=[case("x", .5, 1), case("y", .5, 2)]) == (["x", "y"], "") and say(w=[]) == ([], "")
    # three masks, or a judge of one's own: no score to compare, so the largest sure area, then the largest area, and what could not be judged comes last
    three = [case("none", masks=3), case("small", masks=3, places=[(5, True)]), case("big", masks=3, places=[(9, True), (80, False)]), case("unsure", masks=3, places=[(70, False)]), {"id": "bad", "status": "failed", "order": [], "masks": [], "at": 9}]
    assert say(w=three) == (["big", "small", "unsure", "none", "bad"], "Biggest doubts") and say(ours=False)[1] == "" and say(w=three[:1])[1] == ""
    # two kinds take turns, each by its own order
    mixed = say(w=[*some, *(case(f"n{k}", .01 * k, source="other") for k in range(4))])[0]; assert mixed == ["b", "n0", "d", "n1", "a", "n2", "c", "n3"], mixed
    assert say(w=[*some, *three])[0][-1] == "bad" and say(w=[*some, *three])[1] == "" and say(w=[*some, three[-1]])[1] == "Lowest score"
    # nothing waits for ever: the best one comes up although a worse one arrives each time
    wait, turn = [case("good", .99, 0)], 0
    while any(c["id"] == "good" for c in wait):
        wait.append(case(f"new{turn}", .1, turn + 1)); first = upnext.choose(wait, turn, True)[0][0]; wait = [c for c in wait if c["id"] != first]; turn += 1
    assert turn == 5


def test_next_on_the_page():
    """The page gets the order and the reason from the tool, also while images still arrive. Images of one scene are counted, if they are still free."""
    f = TMP / "next"; scene = {"a": 1, "b": 1, "c": 1, "d": 2, "e": 3}
    for k, (id, n) in enumerate(scene.items()):
        im, m = picture(n); im = np.roll(im, 40 * n, 0); rng = np.random.default_rng(k); m[::9, :][::2, 5:5 + 4 * k] = 2
        save(f / f"images/{id}.tif", (np.kron(im, np.ones((2, 2))) * .9 + rng.normal(0, 3, (240, 320))).clip(0, 255).astype(np.uint8)); save(f / f"masks/m/{id}.tif", np.kron(m, np.ones((2, 2), np.uint8)))
    s = go(f); app = App(); app.show(s.path); run = lambda: app.state(0, None)["run"]; r = run()
    scores = {c["id"]: c["masks"][0]["rank_score"] for c in s.cases.values()}; assert r["queue"] == sorted(scores, key=scores.get) and r["why"].startswith("Looks worst") and all(c["at"] > 1e9 for c in s.cases.values())
    for _ in range(20): run()
    for word in ("waiting", "running", "moving"):  # while a run goes on, some have no result, and no judge either
        app.store.put({"id": "soon", "object": "lamella", "status": word, "files": "x"}); assert "soon" not in run()["queue"]
    del app.store.cases["soon"], app.store.revs["soon"]
    like = lambda id: set(app.store.scenes.like(app.store.cases[id], list(app.store.cases.values()))); assert like("a") == {"b", "c"} and like("d") == set(), [like(i) for i in scene]
    say = lambda id, **d: app.store.say([{"kind": "decision", "case": id, "files": s.cases[id]["files"], "judge": s.cases[id]["judge"], **d}])
    for _ in range(4): say("d", outcome="accept", mask=1); say("d", outcome=None)
    assert run()["why"].startswith("Waited longest") and app.store.turn() == 4
    app.store.approved.stop()


def scenes(name, scene, masks=("m",), **more):
    """A folder in which images with the same number show the same scene, each with a little noise of its own."""
    f = TMP / name
    for k, (id, n) in enumerate(scene.items()):
        im, m = picture(n); im = np.roll(im, 40 * n, 0); rng = np.random.default_rng(k)
        save(f / f"images/{id}.tif", (np.kron(im, np.ones((2, 2))) * .9 + rng.normal(0, 3, (240, 320))).clip(0, 255).astype(np.uint8))
        for j, x in enumerate(masks): save(f / f"masks/{x}/{id}.tif", np.roll(np.kron(m, np.ones((2, 2), np.uint8)), 3 * j + k, 1))
    app = App(); app.show(go(f, **more).path); return f, app


def test_images_that_look_the_same():
    """After an Accept the images of the same scene come together. Only what a person left ticked is accepted, and nothing spreads from a bad answer."""
    f, app = scenes("same", {"a": 1, "b": 1, "c": 1, "d": 1, "e": 1, "other": 2, "more": 3}); s = app.store; s.scenes.look(s.judged(), 60)
    line = lambda id, outcome="accept", s=None, **d: {"kind": "decision", "case": id, "files": (s or app.store).cases[id]["files"], "judge": (s or app.store).cases[id]["judge"], "outcome": outcome, **({"mask": 1} if outcome == "accept" else {}), **d}
    now = lambda: (r := app.state(0, None)["run"]["series"]) and (r["case"], set(r["like"])); went = lambda: {r["case"]: (r["outcome"], r["decided_by"], r["looks_like"]) for r in csv.DictReader(open(s.path / "decisions.csv"))}
    refused = lambda *lines: fails(lambda: s.say(list(lines)), "changed since you opened them")
    assert now() is None; refused(line("b", like="a")); s.say([line("other")]); assert now() is None, "nothing looks like it"
    # an accept offers them. Any other answer does not, and an image that somebody began with is not among them
    s.say([line("a")]); assert now() == ("a", {"b", "c", "d", "e"}) and {k for k, v in went().items() if v[0] == "accept"} == {"a", "other"}, "offered is not accepted"
    for step in ("segment again", "image again"): s.say([line("a", "reject", next_step=step)]); assert now() is None; refused(line("b", like="a"))
    s.say([line("a", None)]); assert now() is None; s.say([line("a")]); s.say([line("e", "reject", next_step="segment again")]); assert now() is None; s.say([line("e", None)]); s.say([line("a")]); assert now() == ("a", {"b", "c", "d"}), "e was begun"
    # all or nothing, and nothing that does not belong there
    for bad in (line("e", like="a"), line("other", like="a"), line("more", like="a"), line("b", like="more"), line("b", like="nobody"), line("a", like="a"), line("b", "reject", next_step="segment again", like="a"), line("b", like=""), line("b", like=3), line("b", like=["a"])):
        refused(line("c", like="a"), bad)
    fails(lambda: s.say([line("c", like="a"), {**line("b", like="a"), "files": "old"}])); fails(lambda: s.say([line("c", like="a"), line("b", like="a", mask=2)])); assert now() == ("a", {"b", "c", "d"}) and went()["c"][0] == "review"
    # two ticked, one not. They are a person's decisions, with the image that led to them, and no turn of their own
    turn = s.turn(); s.say([line("b", like="a", saw=None), line("c", like="a", saw=None), line("d", None, like="a", saw=None)]); s.approved.settle()
    assert went()["b"] == went()["c"] == ("accept", "person", "a") and went()["d"] == ("review", "", "") and s.turn() == turn and now() is None and {x.stem for x in (s.path / "approved").glob("*.tif")} == {"a", "b", "c", "other"}
    m = lab.message(s, s.cases["b"], s.said()["b"], "balanced"); assert (m["outcome"], m["decided_by"]) == ("accept", "person")
    # each goes back by itself, and the one that led to them does not drag them along
    s.say([line("b", None, saw="accept")]); assert went()["b"][0] == "review" and went()["c"][0] == "accept"; s.say([line("a", "reject", next_step="segment again")]); assert went()["c"] == ("accept", "person", "a") and now() is None
    again = Store(s.path); assert again.said()["c"]["like"] == "a" and not again.said()["d"].get("outcome"); s.approved.stop()
    # a correction, or a mask the tool did not put first: it was wrong about this scene
    from mask_inbox import upnext
    c = s.cases["a"]; yes = {"outcome": "accept", "mask": 0}; assert upnext.leads(c, yes) and not any(upnext.leads(c, {**yes, **x}) for x in ({"corrected": {"file": "x"}}, {"mask": 1}, {"like": "b"}, {"outcome": "reject"}, {"outcome": None}))


def test_same_scene_while_files_change():
    """What was on the screen is what is accepted: not another mask, not another image, and not beside an image that is not accepted any more."""
    f, app = scenes("same-files", {"a": 1, "b": 1, "c": 1, "d": 1}, masks=("m", "n", "o"), spec=(spec := judge_file("same", "def judge(*a): return good(*a, v='review')\njudge.placeholder = False\n"))); s = app.store; s.scenes.look(s.judged(), 60)
    line = lambda id, outcome="accept", **d: {"kind": "decision", "case": id, "files": s.cases[id]["files"], "judge": s.cases[id]["judge"], "outcome": outcome, **({"mask": s.cases[id]["order"][0] + 1} if outcome == "accept" else {}), **d}
    s.say([line("a")]); assert set(app.state(0, None)["run"]["series"]["like"]) == {"b", "c", "d"}, "also with three masks"
    old = line("b", like="a"); second = {**line("c", like="a"), "mask": s.cases["c"]["order"][1] + 1}; fails(lambda: s.say([second]), "changed since you opened them")
    save(f / "masks/m/b.tif", np.roll(np.kron(picture(1)[1], np.ones((2, 2), np.uint8)), 50, 1)); (f / "masks/n/c.tif").write_bytes(b"broken")
    go(f, spec=spec); app = App(); app.show(f / "results"); s = app.store; s.scenes.look(s.judged(), 60); fails(lambda: s.say([old])); assert set(app.state(0, None)["run"]["series"]["like"]) == {"b", "d"}, "c has a mask that cannot be read"
    other = picture(7)[0]; save(f / "images/d.tif", np.kron(np.roll(other, 60, 0), np.ones((2, 2), np.uint8))); go(f, spec=spec); app = App(); app.show(f / "results"); s = app.store; s.scenes.look(s.judged(), 60)
    assert set(app.state(0, None)["run"]["series"]["like"]) == {"b"}, "d shows something else now"; s.say([line("b", like="a")])
    save(f / "images/a.tif", np.kron(np.roll(other, 30, 1), np.ones((2, 2), np.uint8))); go(f, spec=spec); s = Store(f / "results"); assert s.said()["a"]["held"] == "changed" and s.said()["b"]["outcome"] == "accept"


def test_files_made_elsewhere():
    """Sent back, made again in another program, and back on the page that stayed open: judged by itself. The same files once more: said so."""
    f = folder("elsewhere", 4); app = App(judge_file("elsewhere", "def judge(*a): return good(*a, v='review')\n")); app.open(f, "lamella"); app.runner.thread.join(); s = app.store
    look = lambda: {c["id"]: c["said"] for c in app.state(0, None)["cases"]}
    def until(what, secs=20):
        end = time.time() + secs
        while not what():
            assert time.time() < end, look()
            time.sleep(.2)
    back = lambda id: s.say([{"kind": "decision", "case": id, "files": s.cases[id]["files"], "judge": s.cases[id]["judge"], "outcome": "reject", "mask": None, "next_step": "segment again"}])
    back("c0"); back("c1"); look(); was = app.runner
    for k in (1, 2, 3):
        save(f / f"masks/model_{k}/c0.tif", np.roll(picture()[1], k, 1)); g = f / f"masks/model_{k}/c1.tif"; g.write_bytes(g.read_bytes())
    look(); assert app.runner is was, "it did not wait until the files were complete"
    until(lambda: "outcome" not in look()["c0"]); until(lambda: app.store.run["status"] == "finished"); x = look()
    assert x["c1"]["outcome"] == "reject" and x["c1"].get("again") and "again" not in x["c0"], x
    run = app.runner; time.sleep(5); look(); assert app.runner is run, "it judged again without a reason"
    s.say([{**{k: s.cases["c1"][k] for k in ("files", "judge")}, "kind": "decision", "case": "c1", "outcome": None}]); back("c1"); assert "again" not in look()["c1"]
    s.say([{"kind": "later", "cases": ["c2", "c3"]}]); assert Store(f / "results").later(["c3"]) and not s.later(["c0"]); fails(lambda: s.say([{"kind": "later", "cases": ["nobody"]}])); app.close()


def test_quality_drops():
    """The same alarm as the one that was tested (adaptive-triage/test_drift.py), told once for each drop, and only where scores can be compared."""
    from mask_inbox import upnext
    def case(n, score, source="m", masks=1): return {"id": f"{n:03}", "status": "done", "at": 100 + n, "size": [10, 10], "slices": 1, "order": [0], "masks": [{"source": source, "rank_score": score, "quality": None, "flags": []}] * masks, "object": "x", "classes": [], "judge": "j"}
    def tested(s):  # eval_rank_cusum() there, word for word, but it says where it is at the end
        C, rang, first = 0.0, False, None
        for t in range(10, len(s)):
            p = (np.sum(s[:t] < s[t]) + 0.5 * np.sum(s[:t] == s[t])) / t
            was, C = C, max(0.0, round(C + (0.5 - p) - .15, 9))
            first = t if C and not was else first if C else None; rang = bool(C) and (rang or C >= 1.5)
        return first if rang else None
    rng = np.random.default_rng(0); hits = 0
    for k in range(300):
        s = np.round(rng.random(40) + np.where(np.arange(40) > rng.integers(12, 40), -.5, 0), rng.integers(1, 4)); a, b = tested(s), upnext.drop([case(n, float(x)) for n, x in enumerate(s)], True); hits += a is not None
        assert (b and int(b[0])) == a, (k, a, b)
    assert 50 < hits < 250, hits
    steady = [case(n, .8 + .1 * (n % 2)) for n in range(30)]; bad = [case(30 + n, .3) for n in range(6)]
    assert upnext.drop(steady, True) is None and upnext.drop(steady + bad, True) == ("030", 130) and upnext.drop(steady + bad[:3], True) is None and upnext.drop(steady[:9] + bad, True) is None
    assert upnext.drop(steady + bad, False) is None and upnext.drop([{**c, "masks": c["masks"] * 2} for c in steady + bad], True) is None and upnext.drop(steady + [{**c, "masks": [{**c["masks"][0], "source": "n"}]} for c in bad], True) is None, "only one mask, our judge, the same model"
    assert upnext.drop(steady + bad + [case(40 + n, .9) for n in range(8)], True) is None, "it is over"
    # in a folder that is watched: shown until it is put away, also after a restart, and again for the next drop. It leads to the first one that still waits
    s = Store(TMP / "r-drop", create=True); kinds_ = {"files": "p1-a.b", "judge": "j", "placeholder_scores": False, "verdict": dict.fromkeys(judging.MODES, "review"), "classes": ["a", "b"], "file": "x", "why": "", "raw": [10, 10, 1], "step": [1, 1]}
    put = lambda some: [s.put({**c, **kinds_, "classes": []}) for c in some]; put(steady); wait = lambda: list(s.cases.values()); assert s.drop(wait(), True) is None
    put(bad); assert s.drop(wait(), True) == "030" and s.drop([c for c in wait() if c["id"] != "030"], True) == "031" and s.drop([], True) is None
    s.say([{"kind": "drop", "at": 10 ** 9}]); assert s.drop(wait(), True) is None and s.lines[-1]["at"] == 135, "the tool says itself when it was"
    put([case(36 + n, .3) for n in range(5)]); assert s.drop(wait(), True) is None, "the same drop"
    put([case(50 + n, .95 + n / 1000) for n in range(20)]); put([case(80 + n, .1) for n in range(6)]); assert s.drop(wait(), True) == "080", s.drop(wait(), True)
    again = Store(s.path, create=True); again.cases = s.cases; assert again.drop(wait(), True) == "080"; s.say([{"kind": "drop"}]); assert s.drop(wait(), True) is None
    s.approved.stop(); again.approved.stop()


def test_one_or_two_masks():
    """There is too little to compare, so a person decides. No error map of ours is worth showing (judging.py), and the tool says so. It never says that nothing is wrong."""
    from mask_inbox import errormaps
    for n, words in ((1, "With one mask"), (2, "With two masks")):
        f = folder(f"only{n}", 2, [f"model_{k}" for k in range(1, n + 1)]); s = go(f); c = s.cases["c0"]
        assert set(c["verdict"].values()) == {"review"} and c["why"].startswith(words) and "Look for yourself" in c["why"] and all(m["blind"] and not m["flags"] for m in c["masks"]), c
        assert not (np.frombuffer(gzip.decompress((f / f"results/cases/{c['file']}.masks.gz").read_bytes()), "<u2") >> 4).any() and {r["places_to_check"] for r in csv.DictReader(open(f / "results/scores.csv"))} == {""}
        fails(lambda: errormaps.write(s), "no error map to save"); assert errormaps.write(s, what="pictures")[1] == 2
        say = lambda **d: s.say([{"case": "c0", "files": c["files"], "judge": c["judge"], **d}]); say(kind="spot", spot=None, path=[[60, 50], [90, 50], [90, 70], [60, 70]], says=3); say(kind="decision", outcome="accept", mask=1, corrected=correct.fixes(c, s.said("c0")["c0"], 0)[1]); assert s.said("c0")["c0"]["corrected"]["places"] == 1, "they can still mark what they see"
    # a volume: no mask comes first, no image is called the worst, and it says what helps
    ball = sum((a - 20) ** 2 for a in np.ogrid[:40, :40, :40]) < 90; rng = np.random.default_rng(0)
    for object in ("vesicle", "placenta"):
        f_ = TMP / f"few-{object}"
        for id, n in (("one", 1), ("one-more", 1), ("two", 2)):
            save(f_ / f"images/{id}.tif", (rng.normal(90, 9, ball.shape) + 40 * ball).astype(np.uint8)); [save(f_ / f"masks/m{k}/{id}.tif", np.roll(ball, 2 * k, 1).astype(np.uint8)) for k in range(n)]
        v = go(f_, object=object); assert all(set(c_["verdict"].values()) == {"review"} and "three or more" in c_["why"] and len({m["rank_score"] for m in c_["masks"]}) == 1 and all(m["blind"] and m["quality"] is None for m in c_["masks"]) for c_ in v.cases.values()), v.cases
        app = App(); app.show(v.path); assert app.state(0, None)["run"]["why"] == ""
    # three masks of which two are the same count as two. And with three, red is only where another mask says something else
    f_ = folder("twins", 1); shutil.copy(f_ / "masks/model_1/c0.tif", f_ / "masks/model_2/c0.tif"); c_ = go(f_).cases["c0"]; assert set(c_["verdict"].values()) == {"review"} and all(m["blind"] for m in c_["masks"]) and c_["why"].startswith("Only 2 of the 3 masks are different."), c_
    # two masks of a volume: no order, also not in the file, and it opens on the slice with the most of the mask, as the middle one may hold nothing of it
    g = TMP / "off the middle"; z_, y_, x_ = np.ogrid[:70, :300, :260]; top_ = (z_ - 12) ** 2 + (y_ - 150) ** 2 + (x_ - 100) ** 2 < 90; save(g / "images/v.tif", (rng.normal(0, 1, top_.shape) - top_).astype(np.float32)); [save(g / f"masks/m{k}/v.tif", np.roll(top_, k, 2).astype(np.uint8)) for k in (0, 1)]
    s_ = go(g, object="vesicle"); c_ = s_.cases["v"]; assert c_["start"] == 6 and c_["slices"] == 35 and c_["limit"] == "With two masks, the tool cannot say where they are wrong. With three or more it can compare. Look for yourself.", c_
    assert [r["rank"] for r in csv.DictReader(open(g / "results/scores.csv"))] == ["1", "1"]
    a = np.frombuffer(gzip.decompress((go(folder("three red", 1)).path / "cases/c0.masks.gz").read_bytes()), "<u2").reshape(3, -1); assert ((a >> 10).any()) and all(len(set(f__["by"])) > 1 for m in go(TMP / "three red").cases["c0"]["masks"] for f__ in m["flags"])
    # a judge of their own, and three masks, are not touched by this
    all_red = judge_file("red", "def judge(image, masks, *a):\n    r = good(image, masks, None, v='review')\n    for x in r['masks']: x['map'] = np.ones(image.shape)\n    return r\n"); assert go(f, TMP / "own-red", spec=all_red).cases["c0"]["masks"][0]["flags"]
    assert not any("blind" in m for m in go(folder("three", 1)).cases["c0"]["masks"])


def taken(exports_):
    """What somebody holds who takes over one export after the other, by what stands in "change": {case: (outcome, who, the mask)}."""
    have = {}
    for x in exports_:
        d = pathlib.Path(x["path"]); rows = list(csv.DictReader(open(d / "decisions.csv", encoding="utf-8"))); assert len({r["case"] for r in rows}) == len(rows) == x["images"], "one state for each image"
        assert {r["file"] for r in rows if r["file"]} == {f"masks/approved/{f.name}" for f in (d / "masks/approved").glob("*")}, "the table and the masks are of one moment"
        for r in rows:
            assert (r["change"] in ("taken back", "changed")) == (r["case"] in have) and r["change"] in ("new", "changed", "taken back"), (r, have.get(r["case"]))
            assert r["change"] != "taken back" or have[r["case"]][0] == "accept" and not r["file"]
            have[r["case"]] = r["outcome"], r["decided_by"], (d / r["file"]).read_bytes() if r["file"] else None
    return {k: v for k, v in have.items() if v[0] != "review"}


def holds(s):
    """The same from the results folder: what is decided now."""
    s.approved.settle(look=True); way = tifs(s.path / "approved"); rows = csv.DictReader(io.StringIO(s.table("decisions")))
    return {r["case"]: (r["outcome"], r["decided_by"], way[f"{r['case']}.tif"] if r["outcome"] == "accept" else None) for r in rows if r["outcome"] in ("accept", "reject")}


def test_exports():
    """One after the other they hold what changed in between, each thing once. An old one never changes, and says what it is."""
    from mask_inbox import exports
    f, spec, s, say, way = approved_setup("exports"); both = ("masks", "decisions"); out = []
    make = lambda what=both, **k: exports.make(s, what, **k); take = lambda **k: out.append(make(**k)) or pathlib.Path(out[-1]["path"])
    a = take(); assert out[0]["window"] == "all" and out[0]["images"] == 3 and sorted(x.name for x in a.iterdir()) == ["README.txt", "decisions.csv", "export.json", "masks"] and taken(out) == holds(s)
    assert "1 image still needs a person" in (a / "README.txt").read_text() and "judge" in json.loads((a / "export.json").read_text()) and json.loads((a / "export.json").read_text())["decisions_after"] is None
    assert "Nothing changed since the last export" in fails(make, "1 image still needs a person"), "and nothing is written"; assert len(list((s.path / "exports").iterdir())) == 1
    was = {p: p.read_bytes() for p in a.rglob("*") if p.is_file()}; changed = lambda n=-1: exports.listed(s, exports.Cut(s, both))[n]["changed"]
    # decided, changed and taken back
    say("c2", outcome="accept", mask=2); assert changed() == 0, "c2 was not in it"; say("c0", outcome="accept", mask=3); say("c1", outcome="reject", next_step="segment again"); assert changed() == 2
    b = take(); assert {r["case"]: r["change"] for r in csv.DictReader(open(b / "decisions.csv"))} == {"c0": "changed", "c1": "taken back", "c2": "new"} and taken(out) == holds(s) and 'marked "taken back"' in (b / "README.txt").read_text()
    say("c0", outcome="reject", next_step="image again"); say("c0", outcome=None); say("c2", outcome=None); now = exports.Cut(s, both); assert {r["case"]["id"]: r["change"] for r in now.rows} == {"c0": "changed", "c2": "taken back"}; take(); assert taken(out) == holds(s)
    say("c2", outcome="accept", mask=1); take(); assert taken(out) == holds(s) and {p: p.read_bytes() for p in a.rglob("*") if p.is_file()} == was
    # who took pictures only has no masks yet. All, and a person's own, and days
    make(["pictures"]); assert exports.Cut(s, ["pictures"]).nothing() and exports.Cut(s, both).nothing() and exports.Cut(s, ["masks", "images"]).window == "all"
    every = exports.Cut(s, both, "all"); assert len(every.rows) == len(holds(s)) and {r["change"] for r in every.rows} == {""}
    assert [r["case"]["id"] for r in exports.Cut(s, both, "all", checked=True).rows] == [k for k, v in holds(s).items() if v[1] == "person"]
    day = time.strftime("%Y-%m-%d"); assert len(exports.Cut(s, both, day, day).rows) == len(every.rows) and "in these days" in exports.Cut(s, both, "2020-01-01", "2020-01-02").nothing() and len(exports.Cut(s, both, "last", day).rows) == len(every.rows); fails(lambda: exports.Cut(s, both, "yesterday"), "is no date"); fails(lambda: exports.Cut(s, ["mask"]), "Choose what")
    # deleting one breaks nothing, and what was given stays given. A folder of their own
    shutil.rmtree(a); assert exports.Cut(s, both).nothing() and len(exports.listed(s, exports.Cut(s, both))) == 4
    own = TMP / "handed on"; x = make(since="all", to=own); assert pathlib.Path(x["path"]) == own.resolve() and (own / "README.txt").is_file(); fails(lambda: make(since="all", to=own), "there already"); assert not list(TMP.glob(".*making"))
    # all six, and this tool opens it
    x = pathlib.Path(make(list(exports.PARTS), since="all", to=TMP / "to open")["path"]); t = go(x, spec=spec); n = len(tifs(way)); assert len(t.cases) == n == len(list((x / "images").iterdir())) and all(len(c["masks"]) == 1 for c in t.cases.values())
    assert [(x / "images" / k).read_bytes() for k in tifs(way)] == [(f / "images" / k).read_bytes() for k in tifs(way)] and len(list((x / "pictures").glob("*.png"))) == len(holds(s)) == len(list((x / "error-maps").glob("*.tif")))
    rank = (x / "ranking.csv").read_text().splitlines(); assert rank == ["file", *(f"{c['masks'][j]['source']}/{c['id']}.tif" for c in s.judged() for j in c["order"])] and len(rank) == 13, "each image, also the one that waits"
    pred = TMP / "volumes"; im, m = picture(); save(pred / "image/v.tif", im); [save(pred / f"segmentations/v_pred_{k}.tif", m) for k in range(3)]; v = go(pred, spec=spec); x = exports.make(v, ["ranking"]); assert sorted(pathlib.Path(x["path"], "ranking.csv").read_text().splitlines()) == ["file", "v_pred_0.tif", "v_pred_1.tif", "v_pred_2.tif"]
    # the lab took its files away. The copies we made are still there
    s.approved.settle(); shutil.move(f / "images", f / "gone"); y = make(since="all"); assert len(list(pathlib.Path(y["path"], "masks/approved").iterdir())) == len(tifs(way)); fails(lambda: make(["masks", "images"], since="all"), "cannot be found"); shutil.move(f / "gone", f / "images")
    with contextlib.closing(results.Lock(s.path / ".exports.lock")): fails(lambda: make(since="all"), "is being made")
    # the folder is copied or renamed: what was exported into it came along, and each one is still there. Another window hears of a new one
    shutil.copytree(f, TMP / "exports-copied", ignore=shutil.ignore_patterns("*.lock")); t = Store(TMP / "exports-copied/results"); there = [x["path"] for x in exports.listed(t, exports.Cut(t, both))]; here = [x["path"] for x in exports.listed(s, exports.Cut(s, both))]
    assert len(there) == len(here) == len(set(here)) and [pathlib.Path(x).name for x in there] == [pathlib.Path(x).name for x in here] and sum(str(t.path) in x for x in there) > 2 and not any(str(s.path) in x for x in there), there
    t.listen(); n = t.rev; make(since="all"); t.listen(); assert t.rev == n; exports.make(Store(t.path), both, since="all"); t.listen(); assert t.rev > n


def test_exports_while_it_goes_on():
    """Images come in, people decide and change their minds, and exports are made all the time. Nobody who takes them over loses or doubles anything."""
    from mask_inbox import exports
    f = folder("exports-stream", 4); spec = judge_file("stream", "def judge(image, masks, *a): return good(image, masks, None, v=('accept', 'review', 'reject')[int(image.sum()) % 3])\n"); s = Store(f / "results", create=True); s.approved.kick()
    run = Runner(s, f, "lamella", spec, watch=True).start(); out, over, wrong = [], threading.Event(), []

    def person():
        rng, w = np.random.default_rng(0), Store(f / "results")
        while not over.is_set():
            time.sleep(.01); w.refresh(); c = [c for c in w.cases.values() if c["status"] == "done"]
            if c:
                c = c[rng.integers(len(c))]; say = {"kind": "decision", "case": c["id"], "files": c["files"], "judge": c["judge"]}; k = int(rng.integers(5))
                try: w.say([{**say, **({"outcome": "accept", "mask": k} if 0 < k < 4 else {"outcome": "reject", "next_step": "image again"} if k else {"outcome": None})}])
                except Problem: pass  # its files changed a moment ago
                except Exception as e: wrong.append(e); return

    def lab_():
        for i in range(4, 30):
            im, m = picture(i); [save(f / f"masks/model_{k}/c{i}.tif", m) for k in (1, 2, 3)]; save(f / f"images/c{i}.tif", im); time.sleep(.1)
            if i % 5 == 0: save(f / f"images/c{i - 4}.tif", picture(i + 100)[0])  # an image is made again
    people = [threading.Thread(target=t) for t in (person, lab_)]; [t.start() for t in people]; until = time.time() + 90
    while people[1].is_alive() or len(out) < 12:
        assert time.time() < until; mine = Store(f / "results")  # as from the command line, beside the page
        try: out.append(exports.make(mine, ["masks", "decisions", *(["error-maps"] if len(out) < 4 else [])]))
        except Problem as e: assert "Nothing" in str(e), e
    over.set(); [t.join(60) for t in people]; assert not wrong, wrong
    while len(s.judged()) < 30 or s.run["status"] != "watching": assert time.time() < until + 60; time.sleep(.2)
    run.stop(); s.refresh()
    try: out.append(exports.make(s, ["masks", "decisions"]))
    except Problem as e: assert "Nothing changed" in str(e), e
    assert taken(out) == holds(s) and len(out) > 8, len(out)
    assert not list((f / "results/exports").glob(".*"))


def test_exports_killed():
    """Killed while it writes, or a full disk: there is no half export, and what was not given comes with the next one."""
    from mask_inbox import exports
    f, spec, s, say, way = approved_setup("exports-killed"); say("c2", outcome="accept", mask=2); home = s.path / "exports"; both = ["masks", "decisions", "error-maps"]
    whole = lambda: [d for d in home.iterdir() if not d.name.startswith(".")] if home.is_dir() else []
    real = {(x, k): getattr(x, k) for x, k in ((os, "rename"), (os, "replace"), (os, "fsync"), (shutil, "copyfile"), (shutil, "copyfileobj"), (results, "add_lines"))}
    for stop in range(80):  # the disk is full at each step
        left = [stop]

        def full(act):
            def do(*a, **k):
                left[0] -= 1
                if left[0] < 0: raise OSError(28, "No space left on device")
                return act(*a, **k)
            return do
        for k, act in real.items(): setattr(*k, full(act))
        try: x = exports.make(s, both)
        except Problem as e: assert "Nothing was exported. The disk is full." == str(e); x = None
        finally:
            for k, act in real.items(): setattr(*k, act)
        assert x or len(whole()) == 0 and not list(home.glob(".*")), (stop, whole())
        if x: break
    assert 5 < stop < 79 and len(whole()) == 1 and taken([x]) == holds(s); shutil.rmtree(home); (s.path / exports.LIST).unlink()
    # really killed, at any moment. What is there is whole, and is known
    code = f"import sys; sys.path.insert(0, {str(HERE)!r}); from mask_inbox import exports; from mask_inbox.results import Store; s = Store({str(s.path)!r}); print('go', flush=True); [exports.make(s, {both!r}, 'all') for _ in range(1000)]"
    for n in range(12):
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE); p.stdout.readline(); time.sleep(.03 + .037 * n); p.kill(); p.wait(30); p.stdout.close()
        known = {x["path"] for x in exports.history(Store(s.path))}; assert {str(d) for d in whole()} == known, (n, known)
        for d in whole(): assert all((d / k).exists() for k in ("README.txt", "export.json", "decisions.csv", "error-maps/places.csv")) and len(list((d / "masks/approved").iterdir())) == 3
    def again():  # Windows gives back the lock of a killed program a moment after its end. Until then the tool says so, and one tries again
        try: return exports.make(s, both, "all")
        except Problem as e: assert "Another export" in str(e), e
    assert known; n = len(known); until(again, 60); assert len(whole()) == n + 1 and not list(home.glob(".*")), "the next one clears up"
    # killed between the last two steps: in its place, and not written down as done
    f_ = s.path / exports.LIST; lines = f_.read_text().splitlines(True); f_.write_text("".join(lines[:-1])); assert len(exports.history(s)) == n + 1 and exports.Cut(s, both).nothing() and f_.read_text().count('"done"') == n + 1
    lines = [json.loads(x) for x in lines if '"export"' in x][-1]; add_lines(f_, [{**lines, "id": "never", "path": str(home / "never")}]); assert len(exports.history(s)) == n + 1, "noted, and never put in its place"
    usage = shutil.disk_usage
    try: shutil.disk_usage = lambda p: type("U", (), {"free": 10}); fails(lambda: exports.make(s, both, "all"), "Nothing was exported", "left")
    finally: shutil.disk_usage = usage


if __name__ == "__main__":
    if os.name == "nt" and not sys.flags.utf8_mode:  # for the files that these checks read themselves
        sys.exit(subprocess.run([sys.executable, "-X", "utf8", *sys.argv]).returncode)
    bad = []
    try:
        for name, test in list(globals().items()):
            if name.startswith("test_") and (len(sys.argv) < 2 or sys.argv[1] in name):
                began = time.time()
                try:
                    test()
                except Exception:
                    traceback.print_exc(); bad.append(name)
                print(f"{'BAD' if name in bad else 'ok '} {name[5:].replace('_', ' ')} ({time.time() - began:.1f} s)", flush=True)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(f"Failed: {', '.join(bad)}" if bad else 0)
