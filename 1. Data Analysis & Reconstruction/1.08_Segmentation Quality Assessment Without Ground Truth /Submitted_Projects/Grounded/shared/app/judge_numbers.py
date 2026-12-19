# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["numpy", "tifffile", "imagecodecs", "mrcfile>=1.5", "pillow", "scipy", "scikit-image"]
# ///
"""Brings a new judge into the app, and measures the ones that are there.

  uv run shared/app/judge_numbers.py take PATH.py:FUNCTION v8    copies it into mask_inbox/judge/v8, checks it, measures it, and shows it beside the default
  uv run shared/app/judge_numbers.py measure v7 [lamella]        fills in its card again, all of it or one object
  uv run shared/app/judge_numbers.py compare v5 v7               the table, from the cards

To use it from then on, change the line DEFAULT in mask_inbox/judge/__init__.py. Whoever does that decides: this only shows the numbers. Measuring
takes about 10 minutes and needs the data (evidence/README.md): the 132 dev images of lamellae, never the holdout, and all volumes. Nothing is tuned.
The mask that a person corrected is used here to count, and never by the app."""
import argparse, concurrent.futures, csv, datetime, json, pathlib, re, shutil, subprocess, sys, time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO, JUDGES = HERE.parents[1], HERE / "mask_inbox/judge"
VOLUMES = {"vesicle": ("data/cryoet/CryoET_Synaptic_Vesicle", .797), "placenta": ("data/placenta/Hackathon", .835)}  # a mask is bad below this overlap
sys.path.insert(0, str(HERE))


def lamella(name, id, rows):
    """One dev image: the three masks of the models, the same at half the size, and all four with the corrected one, in an order by chance."""
    import tifffile
    from mask_inbox import judge as judges
    judge, (row, key) = judges.load(name), rows
    read = lambda f: tifffile.imread(REPO / "data/fibsem" / f); image = read(row["image"])
    masks = sorted((key[s], read(row[f"label_{s}"]).astype(np.uint8)) for s in "ABCD"); right = dict(masks).pop("proofread"); given = [m for who, m in masks if who != "proofread"]
    began = time.time(); a = judge(image, [m.copy() for m in given], "lamella"); took = time.time() - began
    top = lambda r: int(np.argmax([m["rank_score"] for m in r["masks"]]))
    half = judge(image[::2, ::2], [m[::2, ::2].copy() for m in given], "lamella")
    mixed = np.random.default_rng(int(id[4:])).permutation(4); four = judge(image, [([*given, right])[k].copy() for k in mixed], "lamella")
    return {"bits": image.dtype.itemsize * 8, "right": [float((m == right).mean()) for m in given], "top": top(a), "verdict": a["verdict"]["balanced"], "took": took,
            "half": [half["verdict"]["balanced"] != a["verdict"]["balanced"], top(half) != top(a)], "first": int(mixed[top(four)]) == 3}


def flat(name):
    rows = {f: {r["image_id"]: r for r in csv.DictReader(open(REPO / f"data/fibsem/{f}.csv", encoding="utf-8"))} for f in ("data", "key")}
    ids = json.loads((HERE.parent / "splits/lamella_split.json").read_text())["dev"]
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        D = list(pool.map(lamella, [name] * len(ids), ids, [(rows["data"][i], rows["key"][i]) for i in ids]))
    line = np.quantile([x for d in D for x in d["right"]], .25); best = lambda d: d["right"][d["top"]]; yes = [d for d in D if d["verdict"] == "accept"]; deep16 = [d for d in D if d["bits"] == 16]
    return {"images": len(D), "masks": 3, "line": round(100 * (1 - line), 1), "accepted": len(yes), "bad": sum(best(d) < line for d in yes), "far": sum(best(d) < .99 for d in yes), "back": sum(d["verdict"] == "reject" for d in D),
            "first": sum(d["first"] for d in D), "first_16": [sum(d["first"] for d in deep16), len(deep16)], "half": [sum(d["half"][0] for d in D), sum(d["half"][1] for d in D)], "seconds": round(float(np.median([d["took"] for d in D])), 1)}


def deep(name, object):
    import tifffile
    from scipy.stats import spearmanr
    from mask_inbox import judge as judges
    judge, (where, line), D = judges.load(name), VOLUMES[object], []
    for f in sorted((REPO / where / "image").iterdir()):
        masks = [tifffile.imread(m).astype(np.uint8) for m in sorted((REPO / where / "segmentations").glob(f"{f.stem}_pred_*"))]; right = [*(REPO / where / "sample_groundtruth").glob(f"{f.stem}_gt*")]
        began = time.time(); a = judge(tifffile.imread(f), [m.copy() for m in masks], object); d = {"verdict": a["verdict"]["balanced"], "n": len(masks), "took": time.time() - began}
        if right:
            gt = tifffile.imread(right[0]) > 0; score = [m["rank_score"] for m in a["masks"]]; over = [2 * ((m > 0) & gt).sum() / ((m > 0).sum() + gt.sum()) for m in masks]
            d.update(order=float(spearmanr(score, over)[0]), best=float(over[int(np.argmax(score))]))
        D.append(d); print(f"  {f.stem}: {d['verdict']}", flush=True)
    known = [d for d in D if "order" in d]; yes = [d for d in known if d["verdict"] == "accept"]
    return {"images": len(known), "masks": known[0]["n"], "line": line, "accepted": len(yes), "bad": sum(d["best"] < line for d in yes), "back": sum(d["verdict"] == "reject" for d in known), "order": round(float(np.mean([d["order"] for d in known])), 3),
            "given": [sum(d["verdict"] == "accept" for d in D), len(D)], "seconds": round(float(np.median([d["took"] for d in D])), 1)}


def measure(name, only=None):
    """Into its card, all objects or only one. What we do not have the data for is left out, and the docs say "Not measured"."""
    from mask_inbox import judge as judges
    f = judges.folder(name) / "card.json"; card = json.loads(f.read_text(encoding="utf-8")); card.setdefault("measured", {})
    for object, work in (("lamella", lambda: flat(name)), ("vesicle", lambda: deep(name, "vesicle")), ("placenta", lambda: deep(name, "placenta"))):
        if only not in (None, object): continue
        if not (REPO / VOLUMES.get(object, ("data/fibsem",))[0]).is_dir():
            print(f"{object}: not measured, as its data is not here"); continue
        print(f"{name}, {object} ...", flush=True); card["measured"][object] = work(); f.write_text(json.dumps(card, indent=1, ensure_ascii=False, default=lambda x: x.item()) + "\n", encoding="utf-8")


def compare(*names):
    """What the cards say, side by side."""
    from mask_inbox import judge as judges
    words = {"accepted": "accepted without a person", "bad": "bad among them", "back": "sent back", "first": "corrected mask first of 4", "first_16": "the same, 16 bits", "half": "at half size: settled differently, another first", "order": "order of the masks (1 is perfect)", "given": "accepted of all volumes we have", "seconds": "seconds for one"}
    cards = [judges.card(n).get("measured", {}) for n in names]; rows = [["", *names]]
    for object in ("lamella", *VOLUMES):
        rows.append([f"{object}, {next((c[object]['images'] for c in cards if object in c), 'no')} images", *[""] * len(names)])
        rows += [[f"  {say}", *(str(c.get(object, {}).get(k, "-")) for c in cards)] for k, say in words.items() if any(k in c.get(object, {}) for c in cards)]
    wide = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    print("\n" + "\n".join("  ".join(x.ljust(w) for x, w in zip(r, wide)).rstrip() for r in rows))


# What the copy needs: run once in a process of its own, it prints each file of this repository that the judge has opened or imported.
TRACE = r"""
import json, os, pathlib, re, sys
repo, path, name = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]; seen = set()
sys.addaudithook(lambda event, args: seen.add(str(args[0])) if event == "open" and isinstance(args[0], (str, os.PathLike)) else None)
sys.path[:0] = [str(repo / "shared/app"), str(path.parent)]
import importlib.util, numpy as np, test_app
spec = importlib.util.spec_from_file_location("plugged_in_judge", path); m = importlib.util.module_from_spec(spec); sys.modules["plugged_in_judge"] = m; spec.loader.exec_module(m)
said = set()
for object, image, masks in test_app.judge_cases():
    r = getattr(m, name)(image, masks, object); said |= {r["why"], *(p["reason"] for x in r["masks"] for p in x["pillars"].values() if p)}
seen |= {getattr(x, "__file__", None) or "" for x in list(sys.modules.values())}
real = {pathlib.Path(os.path.realpath(f)) for f in seen if f and not f.endswith(".pyc")}
print(json.dumps([sorted(str(f.relative_to(repo)) for f in real if f.is_file() and f.is_relative_to(repo)), sorted({re.sub(r"[0-9.]*[0-9]", "#", x): x for x in said}.values())]))  # one sentence of each kind
"""


def take(spec, name):
    path, _, function = spec.rpartition(":"); path = pathlib.Path(path).resolve()
    from mask_inbox import judge as judges
    to = judges.folder(name); assert to.name.isidentifier() and not to.exists(), f"{name}: choose a new name, such as v8. The judges that are here: {', '.join(judges.names())}"
    assert path.is_file() and path.is_relative_to(REPO), f"{path} is not a file in this repository"
    r = subprocess.run([sys.executable, "-c", TRACE, REPO, path, function], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-2000:]
    files, said = json.loads(r.stdout.splitlines()[-1]); files = [f for f in files if not f.startswith(("shared/app/", "shared/interface/"))]  # those the app has itself
    big = [f for f in files if f.startswith("data/") or (REPO / f).stat().st_size > 3e6]; assert not big, f"The judge reads {big}. The app does not carry files like that, and fetches none"
    for f in files:  # at the same places below copy/, so that it finds what it looks for beside itself
        (to / "copy" / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy(REPO / f, to / "copy" / f)
    (to / "__init__.py").write_text(f'''"""A copy of {path.relative_to(REPO)}, made by shared/app/judge_numbers.py. Do not change it here: change that file, and take it again under a new name."""
import importlib.util, pathlib, sys
from .. import plain

path = pathlib.Path(__file__).resolve().parent / "copy/{path.relative_to(REPO).as_posix()}"
sys.path.insert(0, str(path.parent))
where = importlib.util.spec_from_file_location("{to.name}_copy", path); module = sys.modules["{to.name}_copy"] = importlib.util.module_from_spec(where); where.loader.exec_module(module)
judge = plain.judge(module.{function})
''', encoding="utf-8")
    (to / "card.json").write_text(json.dumps({"name": name, "date": str(datetime.date.today()), "from": f"{path.relative_to(REPO).as_posix()}:{function}", "commit": subprocess.run(["git", "log", "-1", "--format=%h", "--", path], cwd=REPO, capture_output=True, text=True).stdout.strip(), "how": "", "before": judges.DEFAULT, "holds": []}, indent=1) + "\n", encoding="utf-8")
    said = sorted({judges.plain.say(x) for x in said}); odd = [x for x in said if re.search(judges.plain.ODD, x, re.I)]
    print(f"Copied {len(files)} files. These are the sentences that people will read:", *said, sep="\n  ")
    print(*(["\nThese are not in plain words yet. Add them to mask_inbox/judge/plain.py:", *odd] if odd else []), sep="\n  ")
    for object in ("lamella", "vesicle", "placenta"):
        r = subprocess.run([sys.executable, HERE / "run.py", "check-judge", name, "--object", object]); assert r.returncode == 0, f"It does not fit the app. Delete {to} and try again when it is repaired"
    measure(name); compare(judges.DEFAULT, name)
    print(f'\nWrite into {(to / "card.json").relative_to(REPO)} how it decides, in a sentence for users ("how"), and what they should know about the numbers ("note").')
    print(f'To use it: DEFAULT = "{name}" in {(JUDGES / "__init__.py").relative_to(REPO)}. Then: uv run shared/app/test_app.py')


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); do = p.add_subparsers(dest="do", required=True)
    q = do.add_parser("take"); q.add_argument("judge"); q.add_argument("name")
    m = do.add_parser("measure"); m.add_argument("name"); m.add_argument("object", nargs="?", choices=["lamella", *VOLUMES]); do.add_parser("compare").add_argument("names", nargs="+")
    a = p.parse_args()
    take(a.judge, a.name) if a.do == "take" else measure(a.name, a.object) if a.do == "measure" else compare(*a.names)
