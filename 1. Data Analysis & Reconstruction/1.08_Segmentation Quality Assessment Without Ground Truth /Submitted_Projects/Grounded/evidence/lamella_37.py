# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "tifffile", "imagecodecs"]
# ///
"""The 37 lamella images that we kept back: how often does the judge put the mask first that a person corrected?

    uv run evidence/lamella_37.py        about 30 seconds. Needs data/fibsem (evidence/README.md, "Run it again")

lamella_37.json holds the one run that counts, of 17 Dec 2026. This does the same again and says whether every number is the same.
The four masks of an image are shuffled first, and the judge never learns which is which. key.csv is used here to count, after the judge has spoken."""
import collections, csv, json, pathlib, sys
import numpy as np
import tifffile

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / "data/fibsem"
sys.path[:0] = [str(HERE), str(HERE.parent / "shared/app")]
import guards  # noqa: E402
from mask_inbox.judge.v7 import judge  # noqa: E402

table = lambda name: {r["image_id"]: r for r in csv.DictReader(open(DATA / name, encoding="utf-8-sig"))}
rows, key, series = table("data.csv"), table("key.csv"), guards.lamella_seq_map()
first, verdicts = collections.defaultdict(list), {m: collections.Counter() for m in ("cautious", "balanced", "lenient")}
best = lambda out: int(np.argmax([m["rank_score"] for m in out["masks"]]))

for id in sorted(guards.lamella_holdout_ids()):
    image = tifffile.imread(DATA / rows[id]["image"])
    order = np.random.default_rng(int(id[4:]) * 7919 + 13).permutation(4)
    who = [key[id]["ABCD"[i]] for i in order]
    masks = [tifffile.imread(DATA / rows[id][f"label_{'ABCD'[i]}"]) for i in order]
    right = masks[who.index("proofread")]
    first[series[id]].append(who[best(judge(image, masks, "lamella"))] == "proofread")  # all four masks: is the corrected one first?
    models = [m for m, w in zip(masks, who) if w != "proofread"]                        # only those of the three models, as in a lab
    out = judge(image, models, "lamella")
    bad = (models[best(out)] != right).mean() >= .004                                   # more than 0.4% of the pixels wrong
    for mode, v in out["verdict"].items():
        verdicts[mode][v] += 1
        verdicts[mode][f"{v}, bad"] += bool(bad)

right, n = sum(map(sum, first.values())), sum(map(len, first.values()))
mean = guards.cluster_bootstrap_ci({s: float(np.mean(v)) for s, v in first.items()})
print(f"Corrected mask first: {right} of {n} images ({100 * right / n:.0f}%). Luck: 25%.")
print(f"Each of the {len(first)} milling series counted once: {100 * mean['mean']:.0f}%, 95% range {100 * mean['ci_lo']:.0f} to {100 * mean['ci_hi']:.0f}%.")
for mode, v in verdicts.items():
    print(f"{mode:9} accepts {v['accept']} ({v['accept, bad']} bad), asks about {v['review']}, sends back {v['reject']}")

then = json.loads((HERE / "lamella_37.json").read_text())["results"]["v7_app"]
now = {"corrected_first_count": [right, n], "corrected_first_per_sequence": mean,
       "verdicts_3m": {m: {"accept": v["accept"], "accept_bad_04": v["accept, bad"], "reject": v["reject"], "review": v["review"]} for m, v in verdicts.items()}}
same = (now["corrected_first_count"] == then["corrected_first_count"] and all(np.isclose(then["corrected_first_per_sequence"][k], v) for k, v in mean.items())
        and all(then["verdicts_3m"][m][k] == v for m, d in now["verdicts_3m"].items() for k, v in d.items()))
print("The same as lamella_37.json." if same else "NOT the same as lamella_37.json.")
sys.exit(not same)
