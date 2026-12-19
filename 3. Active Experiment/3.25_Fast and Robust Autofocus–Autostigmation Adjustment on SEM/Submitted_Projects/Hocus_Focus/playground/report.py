"""Turn the saved per-start results (benchmark.py, timing.py) into reports/: results.json for the page, splits.md/json and fairness.md.

    python report.py [--data FOLDER]
"""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np

REP = Path(__file__).resolve().parent / "reports"
DAYS = {"03-29": range(1, 8), "04-03": range(8, 14), "08-24": (14, 15), "08-27": (16, 17), "10-08": range(18, 25), "10-29": range(25, 32), "10-31": range(32, 41)}
CHOOSING = [v for d in ("03-29", "08-24", "10-08", "10-31") for v in DAYS[d]]      # night/SCORING.md
SCORING = [v for d in ("04-03", "08-27", "10-29") for v in DAYS[d]]
ALL = list(range(1, 41))
DESIGN = [2, 6, 10, 15, 19, 22, 26, 30, 34, 38]                                    # combined/: the 10 design samples
TUNE = [1, 3, 10, 11, 13, 16, 17, 19, 20, 21, 23, 24, 25, 26, 27, 30, 31, 32, 38, 39]  # bayes_search/source/config/sets.json, "tune"
rest = lambda used: [v for v in ALL if v not in used]

# key: (trained on, settings chosen on, why read the score this way, samples used for choosing settings)
SPLITS = {
    "beacon": ("Fits a Gaussian process to each run's normalized variance scores. No prior training.",
               "Fixed SEM-FASTGym grid settings, radius 2, five random probes, 15 decisions, UCB weight 2, noise 0.01, seed 11.",
               "The search stays within two steps of the start on each axis. More distant optima are unreachable.", []),
    "bayes_fair": ("Nothing. It starts from zero on every sample.", "Stop rule and search neighbourhood picked from 12 combinations on 10 samples (2, 6, 10, 15, 19, 22, 26, 30, 34, 38).",
                   "The other 30 samples had no part in choosing settings, though they were looked at lightly during development.", DESIGN),
    "v4": ("Recordings from the other 6 days. Each sample is scored by a model that saw nothing from its day. I trained these 7 models with jclmb7's code.", "Thresholds chosen on the 25 Training samples.",
           "Testing is the cleaner number. Earlier versions of the thresholds were looked at on all 40 samples, so no sample is fully untouched.", CHOOSING),
    "v4_all40": ("All 40 samples, including the one being scored.", "Same thresholds as v4.", "Not a fair test: it has seen every sample. It shows how much training on the test sample flatters the score.", ALL),
    "rl": ("All 40 samples, including the one being scored. 3.5 million practice steps.", "By the benchmark's authors. They don't say on which samples.", "Not a fair test: it has practised on these same images. Use the held-out row to judge the method.", ALL),
    "rl_heldout": ("32 samples. The other 8 are scored, over 5 folds and 3 repeats each. Same-day samples are on both sides.", "By the benchmark's authors. They don't say on which samples.",
                   "The benchmark's own test. The saved results have scores only, so the page can't replay these runs.", []),
    "dfd2": ("Nothing. It calculates the answer from physics.", "17 settings, over 30 combinations tried, all on the 25 Training samples.",
             "Testing is the cleaner number, with one catch: the noise fix was worked out by studying samples 25 to 31, which are Testing samples. Without those 7 samples, 8 remain.", CHOOSING),
    "dfd2_notie": ("Nothing.", "As Fourier Focus, with the last contrast check turned off.", "Shows what the score is without any help from brightness drift.", CHOOSING),
    "dfd": ("Nothing.", "Set by hand. The samples used aren't recorded.", "Replaced by version 2.", []),
    "bayes80_fair": ("Sharpness maps of 32 samples. The other 8 are scored, over 5 folds. Same-day samples are on both sides.", "11 settings chosen on 20 samples, then frozen (bayes_search/source/config/sets.json).",
                     "The other 20 samples had no part in choosing settings, but all 40 have been looked at since.", TUNE),
    "kms": ("Maps of every sample recorded on another day (its own day is always left out): the learned search is fitted to them afresh for each scored day.",
            "Signals, climb score and stopping rule chosen on the 25 Training samples, then frozen (koandgo/full-workspace, outputs/model_search/PLAN.md).",
            "Testing is the clean test. Training samples were used to pick settings, so scores there lean optimistic; its maps always leave out the scored sample's own day.", CHOOSING),
}
SPLITS["kms_nb"] = SPLITS["kms"]
SPLITS["bofocus"] = ("Nothing. It starts from zero on every sample.", "Search neighbourhood chosen on 10 samples (2, 6, 10, 15, 19, 22, 26, 30, 34, 38), as for the uncalibrated search; then the stop rule (5%) and step size (half a step) calibrated on the 40 DeepFocus training fields, a different SEM.",
                     "The other 30 samples had no part in choosing settings, though they were looked at lightly during development.", DESIGN)
SPLITS["bayes_nb"], SPLITS["bayes80_nb"], SPLITS["rl_nb"], SPLITS["bofocus_nb"] = SPLITS["bayes_fair"], SPLITS["bayes80_fair"], SPLITS["rl"], SPLITS["bofocus"]
NAMES = {"bofocus": "Hocus Focus", "bofocus_nb": "Hocus Focus, brightness divided out", "bayes_fair": "Bayesian search, uncalibrated", "bayes_nb": "Bayesian search, uncalibrated, brightness divided out", "rl_heldout": "RL agent, held out", "rl": "RL agent, as published", "v4": "Probe-jump v4, day held out", "v4_all40": "Probe-jump v4, trained on all 40", "dfd": "Fourier Focus v1 (old)",
         "bayes": "Bayesian search, requests refused", "bayes80": "Bayesian search with maps, as released", "dfd2_edge": "Fourier Focus, edge copies"}
MAIN = ["v4", "bofocus", "dfd2", "bayes_fair", "bayes80_fair", "kms", "rl_heldout", "rl"]
OTHER = ["beacon", "dfd2_notie", "dfd", "v4_all40", "bofocus_nb", "bayes_nb", "rl_nb", "kms_nb"]   # bayes80_nb left out: it needs a brightness-level shift only the GPU version has (bayes_search/REPRODUCE.md)
ONCE = {"beacon": "None", "kms": "Maps built per held-out day, about 3 s each on the GPU (RTX 4080 Laptop)", "kms_nb": "As above", "bofocus": "None", "bofocus_nb": "None", "v4": "About 6.5 minutes of training per held-out day, 45 minutes for all 7 (6 threads)", "v4_all40": "One training run", "bayes_fair": "None", "bayes_nb": "None", "dfd2": "None", "dfd2_notie": "None", "dfd": "None",
        "bayes80_fair": "Sharpness maps from about 20,000 images, roughly half a minute", "bayes80_nb": "As above", "rl": "Trained by the benchmark's authors, time not published", "rl_heldout": "15 agents trained by the benchmark's authors, time not published", "rl_nb": "As above"}

# method, what it knows about the grid, verdict, what was done, before key, after key
FAIR = [
    ("Bayesian search", "Asking for a setting that was never recorded was refused, which told it where the grid ends.", "Was unfair, now fixed", "It now gets the benchmark's simulated image, like every other method, and fails if it goes more than 2 steps out.", "bayes", "bayes_fair"),
    ("Bayesian search with maps", "It avoided settings likely to be off the grid, judged by how big the other samples' grids were.", "Was unfair, now fixed", "That rule is switched off. It still expects the best setting within about 6 steps of the start, learned from the other samples.", "bayes80", "bayes80_fair"),
    ("Probe-jump v4", "Doesn't know the edges, the centre, the brightness level, the magnification or the knob step size. Its jump model learned typical distances from other days. Its direction models are not trained order-blind; jclmb7 tested this (night-survey a5fa741): models trained only on raster-recorded samples score the same (-0.03 points).", "Fair", "No change needed.", None, "v4"),
    ("RL agent", "Sees only how far it has moved. But it was trained on these grids with a penalty for leaving them, so it may have picked up their size. The published version also trained on the samples it is scored on.", "Published version unfair as a score, held-out version fair", "Judge it by the held-out row. The benchmark's authors warn that a trained agent may also learn to spot simulated images.", "rl", "rl_heldout"),
    ("Fourier Focus", "Isn't told the edges. It expects the best setting near the start: usually within 3 focus steps and 2 stigmator steps.", "Fair", "Its own benchmark repeated the edge image outside the grid. It now gets the same simulated images as everyone else.", "dfd2_edge", "dfd2"),
    ("Fourier Focus v1 (old)", "Never asks for a setting outside the grid, because it is told where the grid ends.", "Unfair, not fixed", "Replaced by version 2. Kept only on the baseline page.", None, "dfd"),
]
# Recorded images only (Kohen's head-to-head rule 2, koandgo/untrained-search 3a85fc5): a never-recorded setting is refused,
# costs one image and returns nothing. (name, key with simulated images, key recorded only, what the method does on a refusal)
RECORDED = [
    ("Hocus Focus", "bofocus", "bofocus_ro", "As the Bayesian search."),
    ("Hocus Focus, brightness divided out", "bofocus_nb", "bofocus_nb_ro", "As the Bayesian search."),
    ("Bayesian search", "bayes_fair", "bayes_ro", "Kohen's own handling: the setting is marked as refused and never asked for or chosen again."),
    ("Bayesian search with maps", "bayes80_fair", "bayes80_ro", "The refusal is not scored, and the refused setting is given zero probability of being the answer."),
    ("Probe-jump v4", "v4", "v4_ro", "Kohen's recorded-only controller: if a probe is refused the jump is skipped and the finish starts from the sharpest image; a refused neighbour is crossed off. Models retrained per held-out day on recorded images only, as Kohen did (train_v4_recorded.py)."),
    ("RL agent, as published", "rl", "rl_ro", "The agent stays where it was; that move is masked at that setting and the policy's next most likely action is taken."),
    ("Fourier Focus", "dfd2", "dfd2_ro", "The refused setting is left out of the fit. If the final setting was refused, the nearest recorded setting acquired is the answer."),
    ("Bayesian search, brightness divided out", "bayes_nb", "bayes_nb_ro", "As the Bayesian search."),
    ("RL agent, brightness divided out", "rl_nb", "rl_nb_ro", "As the RL agent."),
    ("Fourier Focus, no tie-break", "dfd2_notie", "dfd2_notie_ro", "As Fourier Focus."),
    ("Trained search, then climb", "kms", "kms_ro", "Kohen's own rule: the refusal is recorded, that setting is never chosen, the run goes on."),
    ("Trained search, then climb, brightness divided out", "kms_nb", "kms_nb_ro", "As above."),
]
RO = [r[2] for r in RECORDED]
SPLITS.update({ro: SPLITS[base] for _, base, ro, _ in RECORDED})
ONCE.update({ro: ONCE[base] for _, base, ro, _ in RECORDED})
NAMES.update({ro: name + ", recorded only" for name, _, ro, _ in RECORDED})
# Kohen's convention (koandgo/full-workspace, workspace/local/edge_score.py): at most 25 images, mean +- SD of the per-sample
# averages over the 30 samples outside the 10 they chose settings on. Computed from the same saved runs, no re-runs.
KOHEN_DEV = {2, 6, 10, 15, 19, 22, 26, 30, 34, 38}


def kohen_view(r):
    """Exact within 25 images and images capped at 25, averaged per sample over Kohen's 30 test samples."""
    v = r["id"][:, 0]
    test = [i for i in ALL if i not in KOHEN_DEV and (v == i).any()]
    ok = np.array([r["ok25"][v == i].mean() for i in test])
    n = np.array([np.minimum(r["n"][v == i], 25).mean() for i in test])
    return {"exact": round(100 * float(ok.mean()), 1), "sd": round(100 * float(ok.std()), 1), "images": round(float(n.mean()), 1), "samples": len(test)}


BRIGHT = [("Trained search, then climb", "kms", "kms_nb"), ("Hocus Focus", "bofocus", "bofocus_nb"), ("Bayesian search", "bayes_fair", "bayes_nb"), ("RL agent, as published", "rl", "rl_nb"), ("Fourier Focus, last contrast check off", "dfd2", "dfd2_notie")]


def main():
    from serve import find_data
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data")
    os.environ["SEM_DATA"] = str(find_data(ap.parse_args().data))
    import methods as M
    from benchmark import OUT

    h = M.rl_heldout()

    def load(folder):
        res = {}
        for f in sorted(folder.glob("*.npz")):
            a = np.load(f)["rows"].astype(int)
            hit = (a[:, 7] == 0) & (a[:, 4:7] == 0).all(1)
            res[f.stem] = dict(id=a[:, :4], ok=hit * 1.0, ok25=(hit & (a[:, 8] <= 25)) * 1.0, n=a[:, 8], left=(a[:, 7] == 1) * 1.0, out=(a[:, 9] > 0) * 1.0)
        if res:
            ref = next(iter(res.values()))["id"]
            H = [h[f"vol_{r[0]:02d}", r[1], r[2], r[3]] for r in ref.tolist()]
            res["rl_heldout"] = dict(id=ref, ok=np.array([np.mean([a for a, _ in x]) for x in H]), ok25=np.array([np.mean([a and b <= 25 for a, b in x]) for x in H]),
                                     n=np.array([np.mean([b for _, b in x]) for x in H]), left=None, out=None)
            for k, r in res.items():
                assert (r["id"] == ref).all(), k
        return res

    full, samp = load(OUT), load(OUT / "sample")
    res = {k: full.get(k) or samp.get(k) for k in {*full, *samp}}
    rng = np.random.default_rng(0)
    boots = rng.integers(0, 40, (2000, 40))

    def stat(k, vols=None, src=None):
        r = (src or res).get(k)
        if r is None:
            return None
        v = r["id"][:, 0]
        sel = np.isin(v, vols if vols is not None else ALL)
        return {"exact": round(100 * float(r["ok"][sel].mean()), 1), "images": round(float(r["n"][sel].mean()), 1), "n": int(sel.sum())} if sel.any() else None

    timing = json.loads((OUT / "timing.json").read_text())
    tkey = {"kms_nb": "kms", **{ro: base for _, base, ro, _ in RECORDED}, "rl_heldout": "rl", "rl_nb": "rl", "v4_all40": "v4", "bayes_nb": "bayes_fair", "bayes80_nb": "bayes80_fair", "bofocus_nb": "bofocus"}
    out = []
    for k in MAIN + OTHER + RO:
        if k not in res:
            continue
        r = res[k]
        v = r["id"][:, 0]
        by = np.array([[r["ok"][v == i].sum(), (v == i).sum()] for i in ALL])
        b = by[boots].sum(1)
        ci = np.percentile(100 * b[:, 0] / b[:, 1], [2.5, 97.5])

        def ci_on(vols):                       # the same bootstrap, over the samples of one group of days
            idx = np.array([i - 1 for i in vols])
            bb = by[idx][rng.integers(0, len(idx), (2000, len(idx)))].sum(1)
            return [round(float(x), 1) for x in np.percentile(100 * bb[:, 0] / np.maximum(bb[:, 1], 1), [2.5, 97.5])]
        t = timing["methods"].get(tkey.get(tkey.get(k, k), tkey.get(k, k)), {})
        used = SPLITS[k][3]
        out.append({"key": k, "name": NAMES.get(k) or M.FAIR[k]["name"], "by": "SEM-FASTGym" if k.startswith("rl") else {**M.METHODS, **M.FAIR, **M.CHECKS, **M.RECORDED}[k]["by"], "main": k in MAIN, "n": len(v), "sample": k not in full, **stat(k), "ci": [round(x, 1) for x in ci],
                    "exact25": round(100 * float(r["ok25"].mean()), 1), "kohen": kohen_view(r), "left": None if r["left"] is None else round(100 * float(r["left"].mean()), 1), "outside": None if r["out"] is None else round(100 * float(r["out"].mean()), 1),
                    "by_sample": round(100 * float(np.mean(by[:, 0] / by[:, 1])), 1), "ms": t.get("episode_ms"), "cpu_ms": t.get("cpu_episode_ms"), "image_ms": t.get("image_ms"), "decide_ms": t.get("decide_ms"), "step_ms": t.get("per_image_ms"), "once": ONCE[k],
                    "trained": SPLITS[k][0], "chosen": SPLITS[k][1], "read": SPLITS[k][2], "n_used": len(used), "tuned_on": stat(k, used) if used else None, "not_tuned_on": stat(k, rest(used)) if 0 < len(used) < 40 else None,
                    "choosing": stat(k, CHOOSING), "scoring": stat(k, SCORING), "ci_choosing": ci_on(CHOOSING), "ci_scoring": ci_on(SCORING), "scoring_clean": stat(k, [8, 9, 10, 11, 12, 13, 16, 17]), "same": stat(k, src=samp),
                    "per_vol": {f"vol_{i:02d}": [round(100 * float(r["ok"][v == i].mean()), 1), round(float(r["n"][v == i].mean()), 1), int((v == i).sum())] for i in ALL}})
    ids = next(iter(samp.values()))["id"] if samp else None
    for k, r in full.items():                  # a method with only the full run: its rows for the sample's starts
        if k not in samp and ids is not None:
            at = {tuple(x): i for i, x in enumerate(r["id"].tolist())}
            pick = np.array([at[tuple(x)] for x in ids.tolist()])
            samp[k] = {q: None if a is None else a[pick] for q, a in r.items()}
    same = lambda k: stat(k, src=samp) if k in samp else None   # before and after on identical starts
    fair = [{"name": a, "knows": b, "verdict": c, "done": d, "before": same(e), "before_name": NAMES.get(e), "after": same(f)} for a, b, c, d, e, f in FAIR]
    recorded = [{"name": a, "how": d, "with": same(b), "without": same(c), "refused": None if c not in samp or samp[c]["out"] is None else round(100 * float(samp[c]["out"].mean()), 1)} for a, b, c, d in RECORDED if c in samp]
    bright = [{"name": a, "with": stat(b), "without": stat(c)} for a, b, c in BRIGHT if c in res]
    sens = json.loads((OUT / "sensitivity.json").read_text()) if (OUT / "sensitivity.json").exists() else []
    js = {"sample_n": len(next(iter(samp.values()))["id"]) if samp else 0, "full_n": 25346, "cpu": timing["cpu"], "load_png_ms": round(timing["load_png_ms"], 2), "episodes_timed": timing["episodes"], "methods": out, "fairness": fair, "recorded": recorded, "brightness": bright, "sensitivity": sens}
    REP.mkdir(exist_ok=True)
    (REP / "results.json").write_text(json.dumps(js, indent=1, ensure_ascii=False))
    (REP / "splits.json").write_text(json.dumps([{k: m[k] for k in ("key", "name", "trained", "chosen", "read", "exact", "images", "tuned_on", "not_tuned_on", "choosing", "scoring", "scoring_clean", "same")} for m in out], indent=1, ensure_ascii=False))

    c = lambda s: "n/a" if s is None else f"{s['exact']}% / {s['images']}"
    note = [f"**{', '.join(m['name'] for m in out if m['sample'])}: scored on a random sample of {js['sample_n']:,} starts.**", ""] if any(m["sample"] for m in out) else []
    L = ["# What each method was trained and tested on", "", *note, "Each cell is the share of runs that stop exactly at the expert's setting / images per run. All methods follow the same rules (see fairness.md).", "",
         "**Training** (25 samples: 1 to 7, 14, 15, 18 to 24, 32 to 40; recording days 03-29, 08-24, 10-08, 10-31) is where the team may tune. **Testing** (15 samples: 8 to 13, 16, 17, 25 to 31; days 04-03, 08-27, 10-29) is for the final check; samples 25 to 31 were used to diagnose Fourier Focus's noise problem. v4 and the trained search also train without the scored sample's own day, so their Training scores are still held out by day. **All data** is every sample.", "",
         "| Method | All data (25,346 starts) | Samples its settings were chosen on | Samples they weren't | Training | Testing | Testing without 25 to 31 | Same 2,000 starts |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {m['name']} | {c(m)} | {c(m['tuned_on'])} | {c(m['not_tuned_on'])} | {c(m['choosing'])} | {c(m['scoring'])} | {c(m['scoring_clean'])} | {c(m['same'])} |" for m in out]
    L += ["", "| Method | Trained on | Settings chosen on | How to read the score |", "|---|---|---|---|"] + [f"| {m['name']} | {m['trained']} | {m['chosen']} | {m['read']} |" for m in out]
    (REP / "splits.md").write_text("\n".join(L) + "\n")
    L = ["# What each method knows about the grid", "", "The team's rule (night/SCORING.md): a method may use the images it has taken, the moves it has made, and models trained on other samples. It may not know where the recorded settings end or that the best one is at their centre. "
         "Settings up to 2 steps outside give an image simulated by the benchmark. Going further ends the run as a failure.", "", "Before and Now are on the same random sample of starts.", "", "| Method | What it knows | Verdict | What was done | Before | Now |", "|---|---|---|---|---|---|"]
    L += [f"| {f['name']} | {f['knows']} | {f['verdict']} | {f['done']} | {c(f['before'])} | {c(f['after'])} |" for f in fair]
    L += ["", "## On Kohen's convention", "",
          "Kohen's reports (koandgo/full-workspace, workspace/outputs/edge/results.txt) stop every run at 25 images and give the mean and SD of per-sample averages over 30 test samples (all but samples 2, 6, 10, 15, 19, 22, 26, 30, 34, 38). "
          "The same saved runs, read that way: a run counts as exact only if it stopped right within 25 images, and image counts are capped at 25. Our own numbers allow 50 images (night/SCORING.md) and average over all starts. "
          "The start sets differ too: Kohen's all-starts table uses 4,000 fixed starts, ours every start or the 2,000-start sample.", "",
          "| Method | Ours: exact / images | Kohen's convention: exact (SD) / images |", "|---|---|---|"]
    L += [f"| {m['name']} | {m['exact']}% / {m['images']} | {m['kohen']['exact']}% (± {m['kohen']['sd']}) / {m['kohen']['images']} |" for m in out if m["main"] or m["key"] in RO]
    L += ["", "## Simulated images point toward the answer", "",
          "Kohen found (koandgo/untrained-search d3f7885, results/h2h/sim_results.txt) that the benchmark's simulated images outside the grid are blurred by a beam model centred on the expert's setting, so they carry information about where it is. "
          "Every method here gets them under the team's rule. How much they help differs a lot: in Kohen's runs, Kohen's own search gained 0.3 points from them, while v4 went from 74.7% (recorded images only, days held out) to 88.7% (simulated images, official folds; two changes at once). "
          "Share of runs that used at least one simulated image here: " + ", ".join(f"{m['name']} {m['outside']}%" for m in out if m["outside"] is not None and m["main"]) + "."
          "",
          f"### Recorded images only ({len(next(iter(samp.values()))['id'])} starts, identical for every method)", "",
          "Rule (Kohen's head-to-head, koandgo/untrained-search 3a85fc5, results/h2h/RULES.md, rule 2): a setting that was never recorded is refused. It costs one image and returns nothing, and the run goes on. "
          "Going back to the answer costs an image unless it is the last recorded image. night/SCORING.md does not cover refusals, so its counting is used for everything else.", "",
          "| Method | With simulated images | Recorded only | Runs with a refusal | On a refusal |", "|---|---|---|---|---|"]
    L += [f"| {r['name']} | {c(r['with'])} | {c(r['without'])} | {r['refused']}% | {r['how']} |" for r in recorded]
    L += ["",
          "", "## Brightness", "", "Brightness isn't allowed as a clue either, because the sample can darken or brighten during recording and the expert's setting was recorded first on samples 14 to 40. "
          "These scores all use images without correcting for that. Dividing the brightness out shows how much each one may depend on it. The maps search is left out: its corrected version needs a brightness-level adjustment that only its GPU version has. The RL agent wasn't trained on corrected images, so part of its drop is just that.", "",
          "| Method | As used | Corrected |", "|---|---|---|"] + [f"| {b['name']} | {c(b['with'])} | {c(b['without'])} |" for b in bright]
    if sens:
        L += ["", "## How much the expected distance matters", "", "Same 400 starts each.", "", "| Method | As used | Changed to | Result |", "|---|---|---|---|"] + [f"| {s['name']} | {c(s['before'])} | {s['change']} | {c(s['after'])} |" for s in sens]
    L += ["", "## Runs that used at least one simulated image", "", "| Method | Runs | Runs that left the area |", "|---|---|---|"] + [f"| {m['name']} | {m['outside']}% | {m['left']}% |" for m in out if m["outside"] is not None]
    (REP / "fairness.md").write_text("\n".join(L) + "\n")
    for m in out:
        print(f"{m['name']:52s} {c(m):16s} ci {m['ci']} scoring {c(m['scoring'])} ms {m['ms']}")


if __name__ == "__main__":
    main()
