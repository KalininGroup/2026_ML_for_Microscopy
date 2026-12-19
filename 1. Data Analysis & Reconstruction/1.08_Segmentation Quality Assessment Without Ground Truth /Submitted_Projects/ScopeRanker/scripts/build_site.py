"""Build the MicroScan AI website (static, opens by double-click) from real pipeline outputs.
  python scripts/build_site.py --scores outputs/fibsem/scores_detailed.csv --data-root data/fibsem --out site
Optional evaluation display (labelled set only): --key data/fibsem/key.csv --evaluation reports/fibsem_real/evaluation.csv
The key is used only to show the answer next to the ranking; it never changes a score.
"""
import argparse, json, shutil, sys, datetime
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import tifffile
from PIL import Image

CLASSES = {1: ("GIS (platinum layer)", (51, 140, 237)), 2: ("Lamella", (231, 102, 36)),
           3: ("Cracks and holes", (0, 168, 136)), 4: ("Vacuum", (210, 142, 5))}


def why(g):
    """Plain-language reasons from within-image comparisons of interpretable features."""
    out = {v: [] for v in g.variant}
    def extreme(col, hi_text, lo_text, min_spread=1e-9):
        if col not in g or g[col].nunique() < 2 or g[col].max() - g[col].min() < min_spread:
            return
        s = g.set_index("variant")[col]
        srt = s.sort_values()
        if lo_text and srt.iloc[0] < srt.iloc[1]:
            out[srt.index[0]].append([lo_text[0], lo_text[1]])
        if hi_text and srt.iloc[-1] > srt.iloc[-2]:
            out[srt.index[-1]].append([hi_text[0], hi_text[1]])
    extreme("edge_contrast", ("Boundaries sit best on image edges", "good"), ("Boundaries least aligned with image edges", "bad"), 0.01)
    extreme("band_r2", ("Classes best match image brightness near boundaries", "good"), None, 0.005)
    extreme("n_small_components", ("Most small stray fragments", "bad"), None, 1)
    extreme("jagged7", ("Most ragged outlines", "bad"), ("Smoothest outlines", "info"), 0.01)
    extreme("mean_disagree", ("Differs most from the other candidates", "info"), ("Closest to the other candidates", "info"), 0.0005)
    for r in g.itertuples():
        if getattr(r, "sole_dissent_px", 0) > 0.0005:
            ds = getattr(r, "dissent_support", 0.5)
            if ds > 0.62:
                out[r.variant].append(["Where it stands alone, the image tends to back it", "good"])
            elif ds < 0.38:
                out[r.variant].append(["Where it stands alone, the image tends to back the others", "bad"])
    return out


def export_assets(base, rec, labels, out, scale=2):
    img = tifffile.imread(base / rec["image"]).astype(np.float32)
    lo, hi = np.percentile(img[::4, ::4], [1, 99])
    g = (np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)[::scale, ::scale]
    Image.fromarray(g).save(out / "img" / f"{rec['image_id']}.jpg", quality=82)
    stack = []
    for v, p in labels.items():
        lab = tifffile.imread(base / p)[::scale, ::scale]
        stack.append(lab)
        rgba = np.zeros(lab.shape + (4,), np.uint8)
        for c, (_, col) in CLASSES.items():
            rgba[lab == c] = (*col, 255)
        Image.fromarray(rgba).save(out / "lab" / f"{rec['image_id']}_{v}.png", optimize=True)
    L = np.stack(stack)
    dis = ~(L == L[0]).all(0)
    rgba = np.zeros(dis.shape + (4,), np.uint8)
    rgba[dis] = (255, 64, 96, 255)
    Image.fromarray(rgba).save(out / "dis" / f"{rec['image_id']}.png", optimize=True)
    return [g.shape[1], g.shape[0]]


SETS = {"all": "All measurements", "intrinsic only": "Label shape only", "image only": "Image support only",
        "relational": "Candidate comparison only", "image + relational": "Image support + comparison",
        "agreement only": "Agreement only"}


def pretty(method):
    if method.startswith("random"):
        return "Random pick"
    kind = "boosted trees" if method.startswith("boosting") else "logistic"
    name = method.split("'")[1]
    return f"{SETS.get(name, name)} ({kind})"


ap = argparse.ArgumentParser()
ap.add_argument("--scores", default="outputs/fibsem/scores_detailed.csv")
ap.add_argument("--data-root", default="data/fibsem")
ap.add_argument("--key")
ap.add_argument("--evaluation")
ap.add_argument("--truth", help="exploration_vs_proofread.csv (true Dice vs proofread, evaluation display only)")
ap.add_argument("--out", default="site")
ap.add_argument("--title", default="FIB-SEM lamella segmentations (labelled set, 169 images)")
ap.add_argument("--skip-assets", action="store_true")
ap.add_argument("--cryoet", help="outputs/cryoet folder (adds the 3D ranking to the site)")
ap.add_argument("--cryoet-eval", help="reports/cryoet_real/evaluation.csv")
a = ap.parse_args()

root, out = Path(a.data_root), Path(a.out)
base = root if (root / "data" / "hackathon").exists() or not (root / "data").exists() else root / "data"
for d in ("img", "lab", "dis", "downloads"):
    (out / d).mkdir(parents=True, exist_ok=True)
S = pd.read_csv(a.scores)
data = pd.read_csv(root / "data.csv").set_index("image_id")
key = pd.read_csv(a.key).set_index("image_id") if a.key else None
truth = pd.read_csv(a.truth).set_index(["image_id", "letter"]) if a.truth else None

images, size = [], None
for n, (iid, g) in enumerate(S.groupby("image_id", sort=True)):
    g = g.sort_values("rank")
    rec = {"image_id": iid, **data.loc[iid].to_dict()}
    labels = {v: rec[f"label_{v}"] for v in sorted(g.variant)}
    if not a.skip_assets:
        size = export_assets(base, rec, labels, out)
        print(f"\rassets {n + 1}/{S.image_id.nunique()}", end="", flush=True)
    reasons = why(g)
    cands = []
    for r in g.itertuples():
        c = {"v": r.variant, "file": r.file, "rank": int(r.rank), "conf": round(float(r.confidence), 4), "why": reasons[r.variant]}
        c["m"] = {"edge": round(float(getattr(r, "edge_contrast", np.nan)), 3), "fit": round(float(getattr(r, "band_r2", np.nan)), 3),
                  "frag": int(getattr(r, "n_small_components", 0)), "jag": round(float(getattr(r, "jagged7", np.nan)), 3),
                  "dis": round(100 * float(getattr(r, "mean_disagree", np.nan)), 2)}
        if key is not None:
            c["src"] = key.loc[iid, r.variant]
        if truth is not None:
            c["dice"] = round(float(truth.loc[(iid, r.variant), "mdice"]), 4)
        cands.append(c)
    f = g.iloc[0]
    images.append({"id": iid, "batch": str(f.batch), "priority": float(f.review_priority), "margin": round(float(f.margin), 4),
                   "disagree": round(float(f.image_disagreement) * 100, 3), "cands": cands})
print()

meta = {"title": a.title, "n_images": len(images), "n_labels": int(len(S)), "has_key": key is not None,
        "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "score_type": str(S.score_type.iloc[0]),
        "size": size or [768, 512], "classes": [{"id": c, "name": n, "rgb": col} for c, (n, col) in CLASSES.items()]}
methods = []
if a.evaluation:
    ev = pd.read_csv(a.evaluation)
    ev = ev[ev.method.str.contains("leave-one-batch-out|random")]
    for r in ev.itertuples():
        methods.append({"name": pretty(r.method),
                        "top1": round(float(r.top1_proofread), 4), "dice": round(float(r.mean_true_dice_of_top1), 4),
                        "rho": round(float(r.spearman_vs_true_dice), 3)})
if key is not None:
    ok = np.array([im["cands"][0]["src"] == "proofread" for im in images])
    pr = np.array([im["priority"] for im in images])
    order = np.argsort(-pr)
    q = max(1, len(images) // 4)
    meta.update(top1=float(ok.mean()), n_correct=int(ok.sum()),
                err_flagged=float(1 - ok[order[:q]].mean()), err_rest=float(1 - ok[order[q:]].mean()),
                n_flagged=int(q), errors_caught=int((~ok[order[:q]]).sum()), errors_total=int((~ok).sum()))
    if truth is not None:
        meta["dice_top1"] = float(np.mean([im["cands"][0]["dice"] for im in images]))
        meta["dice_random"] = float(np.mean([np.mean([c["dice"] for c in im["cands"]]) for im in images]))

for f in ("ranking.csv", "scores_detailed.csv", "review_priority.csv"):
    p = Path(a.scores).parent / f
    if p.exists():
        shutil.copy(p, out / "downloads" / f)
if a.cryoet and (Path(a.cryoet) / "ranking.csv").exists():
    cs = pd.read_csv(Path(a.cryoet) / "scores_detailed.csv")
    for f in ("ranking.csv", "scores_detailed.csv", "review_priority.csv"):
        shutil.copy(Path(a.cryoet) / f, out / "downloads" / f"cryoet_{f}")
    c = {"n_tomograms": int(cs.tomogram.nunique()), "n_predictions": int(len(cs)),
         "n_gt": int(cs[cs.calibration_tomogram].tomogram.nunique())}
    if a.cryoet_eval:
        ce = pd.read_csv(a.cryoet_eval).set_index("method")
        c["rho_ridge"] = float(ce.loc["ridge on 8 features (leave-one-tomogram-out)", "mean_spearman"])
        c["rho_consensus"] = float(ce.loc["fixed combination: consensus", "mean_spearman"])
        c["rho_random"] = float(ce.loc["random (200 seeds, mean)", "mean_spearman"])
        c["regret"] = float(ce.loc["ridge on 8 features (leave-one-tomogram-out)", "mean_regret_dice"])
    meta["cryoet"] = c
deck = Path("presentation/ScopeRanker.pptx")
if deck.exists():
    shutil.copy(deck, out / "downloads" / deck.name)
    meta["has_deck"] = True
html = Path("web/template.html").read_text(encoding="utf-8")
payload = json.dumps({"meta": meta, "methods": methods, "images": images}, separators=(",", ":"))
(out / "index.html").write_text(html.replace("/*__DATA__*/null", payload), encoding="utf-8")
print(f"site written to {out}/index.html  ({len(images)} images)")
