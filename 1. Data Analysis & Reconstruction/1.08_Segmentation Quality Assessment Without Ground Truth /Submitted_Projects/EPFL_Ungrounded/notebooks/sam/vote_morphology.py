"""Shared helpers for the 0*_threshold_morphology_* notebooks (2D and 3D masks).

A "vote map" holds, for each voxel, how many predictions call it foreground.
One step = one voxel: the mask grows (or shrinks) across voxel faces. Repeated steps therefore give
a diamond in 2D and an octahedron in 3D.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OPS = ["erosion", "dilation", "opening", "closing"]


def otsu_cut(counts: np.ndarray) -> int:
    """Otsu threshold on a vote histogram; returns k so that the mask is `votes >= k`.

    counts[v] = number of voxels with v votes. Uses the votes only, never the ground truth.
    """
    c = np.asarray(counts, dtype=float)
    v = np.arange(len(c))
    best_k, best_var = 1, -1.0
    for k in range(1, len(c)):
        w0, w1 = c[:k].sum(), c[k:].sum()
        if w0 == 0 or w1 == 0:
            continue
        var = w0 * w1 * ((c[:k] * v[:k]).sum() / w0 - (c[k:] * v[k:]).sum() / w1) ** 2
        if var > best_var:
            best_k, best_var = k, var
    return best_k


def dilate(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    """Grow the mask by `steps` voxels across faces."""
    for _ in range(steps):
        out = mask.copy()
        for ax in range(mask.ndim):
            lo = tuple(slice(None, -1) if a == ax else slice(None) for a in range(mask.ndim))
            hi = tuple(slice(1, None) if a == ax else slice(None) for a in range(mask.ndim))
            out[hi] |= mask[lo]
            out[lo] |= mask[hi]
        mask = out
    return mask


def erode(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    """Shrink the mask by `steps` voxels. The edge of the image does not eat into the mask."""
    return ~dilate(~mask, steps)


def apply_op(mask: np.ndarray, op: str, step: int) -> np.ndarray:
    """opening = erosion then dilation (removes specks); closing = dilation then erosion (fills gaps)."""
    if op == "none" or step == 0:
        return mask
    if op == "erosion":
        return erode(mask, step)
    if op == "dilation":
        return dilate(mask, step)
    if op == "opening":
        return dilate(erode(mask, step), step)
    if op == "closing":
        return erode(dilate(mask, step), step)
    raise ValueError(f"unknown operation: {op}")


def confusion(mask: np.ndarray, gt: np.ndarray) -> dict:
    """Voxel counts of a mask against the ground truth."""
    tp = int(np.count_nonzero(mask & gt))
    n_mask, n_gt = int(np.count_nonzero(mask)), int(np.count_nonzero(gt))
    return {"tp": tp, "fp": n_mask - tp, "fn": n_gt - tp, "tn": mask.size - n_mask - n_gt + tp}


def add_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Dice on the foreground and on the background, from tp/fp/fn/tn."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return df.assign(**{
            "Dice": 2 * df.tp / (2 * df.tp + df.fp + df.fn),
            "Dice bg": 2 * df.tn / (2 * df.tn + df.fp + df.fn),
            "extra voxels": df.fp, "missed voxels": df.fn})


def sweep(votes: np.ndarray, gt: np.ndarray, cut: int, steps, workers: int = 1) -> pd.DataFrame:
    """Compare `votes >= k`, followed by morphology, with the ground truth.

    All four operations are run at the chosen `cut`; the other cuts only get erosion and dilation.
    """
    def one(job):
        k, op, step = job
        return {"cut": k, "op": op, "step": step, **confusion(apply_op(votes >= k, op, step), gt)}

    cuts = range(1, int(votes.max()) + 1)
    jobs = [(k, "none", 0) for k in cuts]
    jobs += [(k, op, s) for k in cuts for op in (OPS if k == cut else OPS[:2]) for s in steps]
    if workers == 1:
        return pd.DataFrame([one(j) for j in jobs])
    with ThreadPoolExecutor(workers) as ex:
        return pd.DataFrame(list(ex.map(one, jobs)))


def signed(df: pd.DataFrame) -> pd.DataFrame:
    """Put each pair of operations on one axis: erosion/opening are negative steps, dilation/closing positive.

    The untouched mask (step 0) is repeated in both families.
    """
    ero, ope = FAMILY_COLOR
    fam = {"erosion": ero, "dilation": ero, "opening": ope, "closing": ope}
    base, rest = df[df.op == "none"], df[df.op != "none"]
    out = [base.assign(family=f, signed=0) for f in (ero, ope)]
    out.append(rest.assign(family=rest.op.map(fam),
                           signed=np.where(rest.op.isin(["erosion", "opening"]), -rest.step, rest.step)))
    return pd.concat(out, ignore_index=True).sort_values(["family", "signed"])


# --- figures -----------------------------------------------------------------------------------------

C_EXTRA, C_MISS = "#257de0", "#f47230"      # blue: extra voxels; orange: missed voxels (as in max's placenta notebook)
FAMILY_COLOR = {"erosion (-) / dilation (+)": "#257de0", "opening (-) / closing (+)": "#f47230"}


def grey01(image: np.ndarray) -> np.ndarray:
    """Image stretched to 0-1 between its 0.5 and 99.5 percentiles."""
    image = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(image, [0.5, 99.5])
    return np.clip((image - lo) / max(hi - lo, 1e-9), 0, 1)


def error_rgb(image01: np.ndarray, mask: np.ndarray, gt: np.ndarray, alpha: float = 0.65,
              correct: float = 0.35) -> np.ndarray:
    """Grey image; correct foreground is tinted white, extra voxels blue, missed voxels orange."""
    rgb = np.repeat(image01[..., None], 3, axis=2)
    for m, hexcol, a in ((mask & gt, "#ffffff", correct), (mask & ~gt, C_EXTRA, alpha), (gt & ~mask, C_MISS, alpha)):
        rgb[m] = (1 - a) * rgb[m] + a * np.array([int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return rgb


def clean(ax) -> None:
    """Image panel: no ticks, no frame."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)


def plot_votes(ax, counts: np.ndarray, cut: int, title: str) -> None:
    """Histogram of the vote map (log scale) with the chosen cut."""
    ax.bar(range(len(counts)), 100 * np.asarray(counts) / np.sum(counts), color="#9aa5b1", width=0.8)
    ax.axvline(cut - 0.5, color="black", linewidth=2)
    ax.set_yscale("log")
    ax.set_xticks(range(len(counts)))
    ax.set_title(f"{title}: cut at {cut} votes or more", fontsize=10)
    ax.set_xlabel("number of votes")
    ax.spines[["top", "right"]].set_visible(False)


def plot_curves(ax, df: pd.DataFrame, metric: str, title: str, thin: str | None = None) -> None:
    """Score against signed step, one line per family. `thin` = column whose groups are also drawn one by one."""
    for fam, t in signed(df).groupby("family"):
        if thin:
            for _, u in t.groupby(thin):
                ax.plot(u.signed, u[metric], color=FAMILY_COLOR[fam], linewidth=0.8, alpha=0.35)
            t = t.groupby("signed", as_index=False)[metric].mean()
        ax.plot(t.signed, t[metric], color=FAMILY_COLOR[fam], linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", label=fam)
    ax.axvline(0, color="#bbbbbb", linewidth=1, zorder=0)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("step (0 = threshold only)")
    ax.set_title(title, fontsize=10)


def plot_heat(ax, df: pd.DataFrame, metric: str, cut: int | None, title: str) -> None:
    """Score for every cut (rows) and erosion/dilation step (columns). Black frame = the cut chosen without GT."""
    d = signed(df[df.op.isin(["none", "erosion", "dilation"])])
    t = d[d.family.str.startswith("erosion")].pivot(index="cut", columns="signed", values=metric)
    ax.imshow(t, cmap="Blues", aspect="auto")
    mid = (t.min().min() + t.max().max()) / 2
    for (i, j), v in np.ndenumerate(t.to_numpy()):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > mid else "black")
    if cut is not None:
        ax.add_patch(plt.Rectangle((-0.5, list(t.index).index(cut) - 0.5), t.shape[1], 1,
                                   fill=False, edgecolor="black", linewidth=2, clip_on=False))
    ax.set_xticks(range(t.shape[1]), [f"{c:+d}" if c else "0" for c in t.columns])
    ax.set_yticks(range(t.shape[0]), t.index)
    ax.set_xlabel("erosion (-) / dilation (+) step")
    ax.set_ylabel("at least this many votes")
    ax.set_title(title, fontsize=10)
