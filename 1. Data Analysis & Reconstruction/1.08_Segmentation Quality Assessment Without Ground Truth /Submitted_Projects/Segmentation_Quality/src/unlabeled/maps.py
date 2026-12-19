"""Spatial maps of likely errors, and a test of them on the ground truth.

    python main.py maps            all datasets  -> results/maps/
    python main.py maps --only vesicles

Each map is made from ONE candidate (plus its image for the lamellae); candidates
are never compared, overlaid or voted on. The 3D maps mark the voxels behind the
shape measures of features.py:
  vesicles  membrane pieces that do not close into a ring in their slice,
            tiny fragments, thick blobs (a membrane is thin)
  placenta  rough surface (changes when smoothed), narrow gaps, tiny fragments,
            flat axis-aligned cut faces
They are summed into regions (columns of 32 x 32 voxels for the vesicles, cubes
of 64 voxels for the placenta); the regions with the most flagged voxels are listed
first. Tested on the vesicle ground truth: the top 5 regions hold 25% of the errors,
about as many as the 5 regions with the most label (24%), random 8%.
The lamella map marks label borders that do not lie on a visible edge in the SEM
image.

Where ground truth exists, the maps are tested: are flagged voxels wrong more
often than the other voxels near the candidate, and do regions with many flags
have more errors? Results: results/maps/maps_report.txt.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from .config import DATASETS  # noqa: E402
from .features import box_mean, closing, opening  # noqa: E402
from .files import find_volumes  # noqa: E402
from .look import slice_of, stretch  # noqa: E402
from .metrics import spearman  # noqa: E402
from .preprocessing.masks import read_mask  # noqa: E402
from .readmes import FOLDERS  # noqa: E402

KINDS = {"CryoET": ["open membrane", "tiny fragment", "thick blob"],
         "WL": ["rough surface", "narrow gap", "tiny fragment", "flat cut"]}
COLORS = ["#E8A33D", "#D9534F", "#3BA3D9", "#9B59B6"]
TILE = {"CryoET": (None, 32, 32), "WL": (32, 32, 32)}  # in measured voxels (placenta: step 2)
MIN_TILE_VOXELS = 50
TOP_REGIONS = 5
LAMELLA_WEAK_EDGE = 0.3  # border pixels with edge strength below this are marked


# --------------------------------------------------------------------------
# 3D defect maps (same operations as features.py, kept per voxel)
# --------------------------------------------------------------------------
def tiny_fragments(mask):
    labels, _ = ndi.label(mask)
    sizes = np.bincount(labels.ravel())
    small = sizes < 30
    small[0] = False
    return small[labels]


def open_membrane(mask):
    """Voxels of in-slice pieces that do not surround a lumen (see ring_cues)."""
    n4 = ndi.generate_binary_structure(3, 1)
    n8 = np.ones((3, 3, 3), bool)
    n4[0] = n4[2] = n8[0] = n8[2] = False
    holes, n = ndi.label(~mask, n4)
    sizes = np.bincount(holes.ravel(), minlength=n + 1)
    lumen = sizes >= 12
    lumen[0] = False
    for edge in (holes[:, 0], holes[:, -1], holes[:, :, 0], holes[:, :, -1]):
        lumen[np.unique(edge)] = False
    around = ndi.binary_dilation(lumen[holes], n8) & mask
    arcs, n = ndi.label(mask, n8)
    closed = np.zeros(n + 1, bool)
    closed[np.unique(arcs[around])] = True
    closed[0] = False
    return mask & ~closed[arcs]


def flat_faces(mask):
    """Mask voxels on flat, axis-aligned faces (block cuts)."""
    out = np.zeros(mask.shape, bool)
    for axis in range(3):
        step = np.diff(mask.astype(np.int8), axis=axis)
        size = [5, 5, 5]
        size[axis] = 1
        for side in (1, -1):
            face = step == side
            full = box_mean(ndi, face, size) > 0.98
            flat = (box_mean(ndi, full, size) > 0.01) & face
            before = [(0, 0)] * 3
            after = [(0, 0)] * 3
            before[axis], after[axis] = (1, 0), (0, 1)
            out |= np.pad(flat, before) | np.pad(flat, after)
    return out & mask


def defect_layers(mask, prefix):
    """One boolean layer per kind of defect (KINDS[prefix] order)."""
    if prefix == "CryoET":
        return [open_membrane(mask), tiny_fragments(mask), opening(ndi, mask, 7)]
    smooth = box_mean(ndi, mask, 5) > 0.5
    return [mask ^ smooth, closing(ndi, mask, 3) & ~mask, tiny_fragments(mask), flat_faces(mask)]


def load_mask(path, prefix):
    step = DATASETS[prefix]["step"]
    return read_mask(path)[::step, ::step, ::step].copy()


def tiles(shape, prefix):
    """Region boxes covering the volume."""
    size = [s if t is None else t for s, t in zip(shape, TILE[prefix])]
    return [tuple(slice(a, min(a + n, s)) for a, n, s in zip((z, y, x), size, shape))
            for z in range(0, shape[0], size[0])
            for y in range(0, shape[1], size[1])
            for x in range(0, shape[2], size[2])]


def region_table(mask, layers, prefix, error=None):
    """Defect share per region; with `error`, also the true error share."""
    flagged = np.logical_or.reduce(layers)
    rows = []
    for box in tiles(mask.shape, prefix):
        n = int(mask[box].sum())
        if n < MIN_TILE_VOXELS:
            continue
        counts = [int(layer[box].sum()) for layer in layers]
        row = {"box": box, "labelled": n, "flagged": int(flagged[box].sum()),
               "defect_share": int(flagged[box].sum()) / n,
               "main_defect": KINDS[prefix][int(np.argmax(counts))]}
        if error is not None:
            row["error_share"] = int(error[box].sum()) / n
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Test on ground truth
# --------------------------------------------------------------------------
def test_candidate(mask, truth, layers, prefix):
    """Lift: error rate on flagged voxels / error rate on the other voxels near
    the candidate. Region Spearman: defect share vs true error share."""
    error = mask ^ truth
    zone = ndi.binary_dilation(mask, iterations=2)
    flagged = ndi.binary_dilation(np.logical_or.reduce(layers)) & zone
    rest = zone & ~flagged
    lift = error[flagged].mean() / max(error[rest].mean(), 1e-9) if flagged.any() else np.nan
    caught = error[flagged].sum() / max(error[zone].sum(), 1)
    regions = region_table(mask, layers, prefix, error)
    rho = spearman(regions["defect_share"], regions["error_share"]) if len(regions) > 2 else np.nan
    kinds = {}
    for name, layer in zip(KINDS[prefix], layers):
        f = ndi.binary_dilation(layer) & zone
        kinds[name] = error[f].mean() / max(error[zone & ~f].mean(), 1e-9) if f.sum() > 20 else np.nan
    return {"lift": lift, "errors_caught": caught, "flagged_share": flagged.sum() / zone.sum(),
            "region_spearman": rho, **{f"lift: {k}": v for k, v in kinds.items()}}


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def draw_volume(v, d, f, prefix, layers, mask, regions, path, truth=None):
    step = DATASETS[prefix]["step"]
    flagged = np.logical_or.reduce(layers)
    z = int(np.argmax(flagged.sum(axis=(1, 2)))) if flagged.any() else mask.shape[0] // 2
    image = stretch(slice_of(d["image"], z * step))[::step, ::step] if d["image"] else None
    kind = np.zeros(mask.shape[1:], np.uint8)
    for i, layer in enumerate(layers):
        kind[(kind == 0) & layer[z]] = i + 1
    panels = 3 if truth is not None else 2
    fig, axes = plt.subplots(1, panels, figsize=(4.2 * panels, 4.6))
    ax = axes[0]
    if image is not None:
        ax.imshow(image, cmap="gray")
    ax.contour(mask[z], [0.5], colors="white", linewidths=0.4)
    ax.imshow(np.ma.masked_equal(kind, 0), cmap=ListedColormap(COLORS[:len(layers)]),
              vmin=1, vmax=len(layers), interpolation="nearest")
    ax.set_title(f"{f}\nslice {z * step}: flagged voxels (white = candidate)")
    handles = [plt.Line2D([], [], color=c, lw=6) for c in COLORS[:len(layers)]]
    ax.legend(handles, KINDS[prefix], loc="lower left", fontsize=7, framealpha=0.8)
    heat = np.zeros(mask.shape[1:])
    for _, r in regions.iterrows():  # flagged voxels, summed over depth (as the boxes are ranked)
        b = r["box"]
        heat[b[1], b[2]] += r["flagged"]
    heat = np.where(heat > 0, heat, np.nan)
    ax = axes[1]
    if image is not None:
        ax.imshow(image, cmap="gray")
    im = ax.imshow(heat, cmap="magma", alpha=0.75, vmin=0)
    for rank, (_, r) in enumerate(regions.nlargest(TOP_REGIONS, "flagged").iterrows(), 1):
        b = r["box"]
        ax.add_patch(plt.Rectangle((b[2].start, b[1].start), b[2].stop - b[2].start,
                                   b[1].stop - b[1].start, fill=False, ec="#3BA3D9", lw=1.5))
        ax.text(b[2].start + 2, b[1].start + 2, str(rank), color="#3BA3D9", fontsize=8, va="top")
    fig.colorbar(im, ax=ax, fraction=0.046, label="flagged voxels in region (all depths)")
    ax.set_title("Regions to check first (numbered boxes)")
    if truth is not None:
        ax = axes[2]
        if image is not None:
            ax.imshow(image, cmap="gray")
        err = np.zeros(mask.shape[1:], np.uint8)
        err[mask[z] & ~truth[z]] = 1
        err[truth[z] & ~mask[z]] = 2
        ax.imshow(np.ma.masked_equal(err, 0), cmap=ListedColormap(["#D9534F", "#3BA3D9"]),
                  vmin=1, vmax=2, interpolation="nearest")
        ax.legend([plt.Line2D([], [], color=c, lw=6) for c in ("#D9534F", "#3BA3D9")],
                  ["labelled, not in truth", "in truth, missed"], loc="lower left", fontsize=7)
        ax.set_title("True errors (ground truth): for comparison")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{v}: likely errors in the top-ranked candidate, from its own shape only")
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
# One 3D dataset
# --------------------------------------------------------------------------
def maps_3d(folder, out, prefix):
    volumes = find_volumes(folder, prefix)
    scores = out / FOLDERS[prefix] / f"scores_{prefix}.csv"
    if not volumes or not scores.exists():
        return None
    step = DATASETS[prefix]["step"]
    top = pd.read_csv(scores).query("rank == 1").set_index("volume_id")["file"]
    folder_out = out / "maps" / FOLDERS[prefix]
    folder_out.mkdir(parents=True, exist_ok=True)
    region_rows, tests = [], []
    saved = folder_out / f"map_test_{prefix}.csv"
    reuse = saved.exists()  # the test is slow; delete the file to redo it
    print(f"\nMaps for {DATASETS[prefix]['name']}: {len(volumes)} volumes"
          + (" (ground-truth test reused from the map_test file)" if reuse else ""))
    for v, d in volumes.items():
        files = {f.name: f for f in d["candidates"]}
        if v not in top or top[v] not in files:
            continue
        mask = load_mask(files[top[v]], prefix)
        layers = defect_layers(mask, prefix)
        truth = load_mask(d["gt"], prefix) if d["gt"] else None
        regions = region_table(mask, layers, prefix)
        if len(regions):
            for rank, (_, r) in enumerate(regions.nlargest(TOP_REGIONS, "flagged").iterrows(), 1):
                b = r["box"]
                region_rows.append({"volume_id": v, "file": top[v], "region_rank": rank,
                                    "z": f"{b[0].start * step}-{b[0].stop * step - 1}",
                                    "y": f"{b[1].start * step}-{b[1].stop * step - 1}",
                                    "x": f"{b[2].start * step}-{b[2].stop * step - 1}",
                                    "flagged_voxels": int(r["flagged"]),
                                    "defect_share": round(r["defect_share"], 3),
                                    "main_defect": r["main_defect"]})
        draw_volume(v, d, top[v], prefix, layers, mask, regions, folder_out / f"{v}.png", truth)
        if truth is not None and not reuse:  # test the maps on every candidate with ground truth
            for f in d["candidates"]:
                m = load_mask(f, prefix)
                tests.append({"volume_id": v, "file": f.name,
                              **test_candidate(m, truth, defect_layers(m, prefix), prefix)})
        print(f"  {v}", end="", flush=True)
    print()
    pd.DataFrame(region_rows).to_csv(folder_out / f"regions_{prefix}.csv", index=False)
    if reuse:
        return pd.read_csv(saved)
    tests = pd.DataFrame(tests)
    if len(tests):
        tests.round(3).to_csv(saved, index=False)
    return tests


def report_3d(prefix, tests):
    name = DATASETS[prefix]["name"].upper()
    lines = ["", name, "=" * len(name)]
    if tests is None or not len(tests):
        return lines + ["No volumes with ground truth: map not tested."]
    lift = tests["lift"]
    lines += [f"Tested on {len(tests)} candidates of {tests['volume_id'].nunique()} volumes with ground truth.",
              f"  Flagged voxels are wrong {lift.mean():.1f} times as often as the other voxels near the",
              f"  candidate (median {lift.median():.1f}; above 1 in {(lift > 1).sum()} of {len(tests)} candidates).",
              f"  They cover {tests['flagged_share'].mean():.0%} of the voxels near the candidate and "
              f"{tests['errors_caught'].mean():.0%} of its errors there.",
              f"  Regions: Spearman of flagged share with true error share, mean "
              f"{tests['region_spearman'].mean():.2f} (positive in {(tests['region_spearman'] > 0).sum()} "
              f"of {tests['region_spearman'].notna().sum()} candidates).",
              "  Lift per kind of flag (1 = no better than chance):"]
    for k in KINDS[prefix]:
        col = tests[f"lift: {k}"]
        lines.append(f"    {k:15s} {col.mean():.1f}" if col.notna().any() else f"    {k:15s} (too few)")
    lines.append("  Not covered: errors far from the candidate, such as whole missed objects.")
    return lines


# --------------------------------------------------------------------------
# Lamellae: borders that do not follow the image
# --------------------------------------------------------------------------
def lamella_maps(folder, out):
    from .lamellae import unlabeled_qc as mq
    if mq.find_csv(folder, "data.csv") is None:
        return ["", "LAMELLAE", "========", "No lamella data found."]
    data = mq.Dataset(folder)
    review = out / "lamellae" / "review_list_lamellae.csv"
    key = data.key() if mq.find_csv(folder, "key.csv") else None
    proof = (key[key["origin"] == mq.REFERENCE].set_index("image_id")["slot"]
             if key is not None else None)
    folder_out = out / "maps" / "lamellae"
    folder_out.mkdir(parents=True, exist_ok=True)
    print("\nMaps for lamellae")
    lifts = []
    if proof is not None:  # test on all model labels
        origin = key.set_index(["image_id", "slot"])["origin"]
        for image_id in data.table.index:
            img, labels = data.image(image_id), data.labels(image_id)
            _, edges = mq.edge_map(img)
            truth = labels[proof[image_id]]
            for s, lab in labels.items():
                if origin[(image_id, s)] == mq.REFERENCE:
                    continue
                border = weak_border(lab, edges, None)
                weak = ndi.binary_dilation(border & (edges < LAMELLA_WEAK_EDGE), iterations=3)
                strong = ndi.binary_dilation(border & (edges >= LAMELLA_WEAK_EDGE), iterations=3) & ~weak
                err = lab != truth
                if weak.sum() > 20 and strong.sum() > 20:
                    lifts.append(err[weak].mean() / max(err[strong].mean(), 1e-9))
    shown = []
    if review.exists():
        shown = pd.read_csv(review).head(6)[["image_id", "slot", "estimated_dice"]].values.tolist()
    for image_id, slot, est in shown:
        img, lab = data.image(image_id), data.labels(image_id)[slot]
        smooth, edges = mq.edge_map(img)
        border = weak_border(lab, edges, None)
        weak = border & (edges < LAMELLA_WEAK_EDGE)
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
        low, high = np.percentile(img, [1, 99])
        for ax in axes:
            ax.imshow(img, cmap="gray", vmin=low, vmax=high)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[0].imshow(np.ma.masked_equal(lab, 0), cmap=ListedColormap(mq.COLORS), vmin=0,
                       vmax=4, alpha=0.45, interpolation="nearest")
        axes[0].set_title(f"{image_id} label {slot} (estimated Dice {est:.2f})")
        axes[1].imshow(np.ma.masked_equal(ndi.binary_dilation(weak, iterations=4), 0),
                       cmap=ListedColormap(["#ff2d2d"]), interpolation="nearest")
        axes[1].set_title("Red: label borders with no visible edge in the image")
        fig.savefig(folder_out / f"{image_id}_{slot}.png")
        plt.close(fig)
    lines = ["", "LAMELLAE", "========",
             f"Maps drawn for the top {len(shown)} labels of the review list."]
    if lifts:
        lifts = np.array(lifts)
        lines += [f"Tested on {len(lifts)} model labels (with a proofread label to compare):",
                  f"  pixels near a border WITHOUT an image edge are wrong {np.mean(lifts):.1f} times as often",
                  f"  as pixels near a border WITH an edge (median {np.median(lifts):.1f}; above 1 in "
                  f"{(lifts > 1).sum()} of {len(lifts)} labels)."]
    return lines


def weak_border(label, edges, _):
    border = np.zeros(label.shape, bool)
    border[:, 1:] |= label[:, 1:] != label[:, :-1]
    border[1:, :] |= label[1:, :] != label[:-1, :]
    return border


# --------------------------------------------------------------------------
# Review strategy: one priority list over all datasets
# --------------------------------------------------------------------------
LOW_CONFIDENCE = 0.5


def review_priority(out):
    """results/review_priority.csv: what an expert should check, in order.
    Tier 1: nothing usable. Tier 2: the top pick is doubtful. Tier 3: where to
    look inside the top picks, then flagged labels that are not the top pick."""
    rows = []

    def add(tier, dataset, roi, item, where, reason, severity):
        rows.append({"tier": tier, "dataset": dataset, "roi": roi, "candidate": item,
                     "where": where, "reason": reason, "_sev": severity})

    lam = out / "lamellae"
    if (lam / "quality_alarm.csv").exists() and (lam / "proofread_answers.csv").exists():
        alarm = pd.read_csv(lam / "quality_alarm.csv")
        answers = pd.read_csv(lam / "proofread_answers.csv").set_index("image_id")
        none_ok = alarm.groupby("image_id")["ask_expert"].all()
        for image_id in none_ok.index[none_ok]:
            add(1, "lamellae", image_id, "all labels", "whole image",
                "no label passes the quality alarm", 0)
        flagged = alarm.set_index(["image_id", "slot"])
        for image_id, r in answers.iterrows():
            if none_ok.get(image_id, False):
                continue
            est = flagged.loc[(image_id, r["answer"]), "estimated_dice"]
            why = []
            if flagged.loc[(image_id, r["answer"]), "ask_expert"]:
                why.append(f"chosen label flagged (estimated Dice {est:.2f})")
            if r.get("odd_patch", False):
                why.append("chosen label has a region no other label has")
            if r["confidence"] < LOW_CONFIDENCE:
                why.append(f"low confidence {r['confidence']:.2f}")
            if why:
                add(2, "lamellae", image_id, f"label {r['answer']}", "whole image",
                    "; ".join(why), est)
        for _, r in alarm[alarm["ask_expert"]].iterrows():
            if none_ok.get(r["image_id"], False) or answers.at[r["image_id"], "answer"] == r["slot"]:
                continue
            add(3, "lamellae", r["image_id"], f"label {r['slot']}", "whole image",
                f"not the top pick, but flagged (estimated Dice {r['estimated_dice']:.2f})",
                1 + r["estimated_dice"])
    for prefix in ("CryoET", "WL"):
        name = FOLDERS[prefix]
        scores = out / name / f"scores_{prefix}.csv"
        if not scores.exists():
            continue
        s = pd.read_csv(scores)
        if "misplaced" in s:
            for _, r in s[s["misplaced"].fillna(False).astype(bool) & (s["rank"] == 1)].iterrows():
                add(1, name, r["volume_id"], r["file"], "whole volume",
                    "top pick does not sit on the dark membranes (placement check)", 0)
        if "pca_score" in s:
            for v, g in s.dropna(subset=["score"]).groupby("volume_id"):
                rho = spearman(g["pca_score"], g["score"]) if len(g) > 2 else 1
                if rho < 0:
                    best = g.loc[g["rank"] == 1, "file"].iloc[0]
                    add(2, name, v, best, "whole volume",
                        f"label-free PCA cross-check disagrees with our order (Spearman {rho:.2f})", rho)
        regions = out / "maps" / name / f"regions_{prefix}.csv"
        if regions.exists():
            for _, r in pd.read_csv(regions).iterrows():
                add(3, name, r["volume_id"], r["file"], f"z {r['z']}, y {r['y']}, x {r['x']}",
                    f"region {r['region_rank']} of the top pick: {r['flagged_voxels']} voxels flagged ({r['defect_share']:.0%}), "
                    f"mostly {r['main_defect']}", -r["flagged_voxels"])
    table = pd.DataFrame(rows)
    if not len(table):
        return None
    table = table.sort_values(["tier", "_sev"]).drop(columns="_sev")
    table.insert(0, "priority", range(1, len(table) + 1))
    table.to_csv(out / "review_priority.csv", index=False)
    return table


# --------------------------------------------------------------------------
def maps(folder, out, only=None):
    lines = ["UNLABELED - SPATIAL MAPS OF LIKELY ERRORS",
             "Each map comes from one candidate alone (plus the image for the lamellae).",
             "Lift = how many times more often flagged voxels are wrong than the others near",
             "the candidate (1 = no better than chance)."]
    for name, prefix in (("vesicles", "CryoET"), ("placenta", "WL")):
        if only in (None, name):
            lines += report_3d(prefix, maps_3d(folder, out, prefix))
    if only in (None, "lamellae"):
        lines += lamella_maps(folder, out)
    review = review_priority(out)
    if review is not None:
        counts = review["tier"].value_counts().sort_index()
        lines += ["", "REVIEW PRIORITY (results/review_priority.csv)",
                  "  tier 1, nothing usable:     " + str(counts.get(1, 0)),
                  "  tier 2, top pick doubtful:  " + str(counts.get(2, 0)),
                  "  tier 3, where to look:      " + str(counts.get(3, 0))]
    text = "\n".join(lines)
    print("\n" + text)
    (out / "maps").mkdir(parents=True, exist_ok=True)
    (out / "maps" / "maps_report.txt").write_text(text, encoding="utf-8")
