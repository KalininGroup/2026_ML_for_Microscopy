"""Many images at once: one row of numbers per image, pooled windows for pattern discovery, and a table
that compares organs. Images without a usable mask are listed as skipped, never guessed at."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .analysis import FLAG_KINDS, analyse
from .config import Params
from .detect import clean_detection
from .discover import window_features
from .io import list_stack, load_image

KEEP = ["traced_length_um", "measured_fraction_pct", "thickness_median_nm", "thickness_median_ci_low_nm",
        "thickness_median_ci_high_nm", "thickness_p10_nm", "thickness_p90_nm", "thickness_harmonic_mean_nm",
        "rara_nm_median", "densa_nm_median", "continuity_pct", "continuity_lower_bound_pct", "gaps_per_10um",
        "n_gaps", "n_possible_gaps", "tortuosity_median", "appearance"]


@dataclass
class Dataset:
    rows: pd.DataFrame = field(default_factory=pd.DataFrame)
    windows: pd.DataFrame = field(default_factory=pd.DataFrame)
    skipped: list = field(default_factory=list)

    def add(self, other: "Dataset"):
        if len(self.rows) and len(other.rows):
            self.rows = self.rows[~self.rows["path"].isin(other.rows["path"])]
            self.windows = self.windows[~self.windows["image"].isin(other.rows["image"])] if len(self.windows) else self.windows
        self.rows = pd.concat([self.rows, other.rows], ignore_index=True)
        self.windows = pd.concat([self.windows, other.windows], ignore_index=True)
        self.skipped = self.skipped + other.skipped


def analyse_folder(folder: str, p: Params | None = None, organ: str = "", sample: str = "", detector=None,
                   progress=None, files: list[str] | None = None) -> Dataset:
    p = p or Params()
    say = progress or (lambda *_: None)
    files = files or list_stack(folder)
    rows, wins, skipped = [], [], []
    for k, f in enumerate(files):
        say(f"{os.path.basename(f)} ({k + 1} of {len(files)})", k / max(len(files), 1))
        try:
            im = load_image(f)
        except Exception as e:
            skipped.append((os.path.basename(f), f"could not be read: {e}"))
            continue
        if not im.px_nm:
            skipped.append((im.name, "no pixel size in the file"))
            continue
        mask, source, prob = im.mask, "annotation in file", None
        if mask is None and detector is not None:
            prob = detector.predict(im.data, im.px_nm)
            mask, source = clean_detection(prob, im.px_nm), "automatic detection"
        if mask is None or not mask.any():
            skipped.append((im.name, "no annotation" + ("" if detector else " and no detector installed")))
            continue
        res = analyse(im.data, mask, im.px_nm, p, name=im.name, organ=organ, sample=sample, source=source, prob=prob)
        if not res.trace.paths:
            skipped.append((im.name, "nothing traceable in the mask"))
            continue
        row = {"image": im.name, "path": f, "organ": organ, "sample": sample, "px_nm": im.px_nm, "mask_source": source}
        row.update({key: res.summary.get(key) for key in KEEP})
        row.update({f"n_{kind}": res.summary.get(f"n_{kind}", 0) for kind in FLAG_KINDS})
        rows.append(row)
        w = window_features([res], p)
        if len(w):
            w["organ"] = organ
            wins.append(w)
    say("done", 1.0)
    return Dataset(pd.DataFrame(rows), pd.concat(wins, ignore_index=True) if wins else pd.DataFrame(), skipped)


def organ_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One line per organ. Thickness is the median of the image medians (each image counts once)."""
    if not len(rows):
        return pd.DataFrame()
    out = []
    for organ, g in rows.groupby("organ", dropna=False):
        t = g["thickness_median_nm"].astype(float)
        out.append({"organ": organ or "not given", "images": len(g), "samples": g["sample"].nunique(),
                    "membrane_um": float(g["traced_length_um"].sum()),
                    "thickness_median_nm": float(t.median()), "thickness_min_nm": float(t.min()),
                    "thickness_max_nm": float(t.max()),
                    "continuity_pct": float(g["continuity_pct"].astype(float).median()),
                    "continuity_lower_pct": float(g["continuity_lower_bound_pct"].astype(float).median()),
                    "gaps_per_10um": float(g["gaps_per_10um"].astype(float).median()),
                    "px_nm_min": float(g["px_nm"].min()), "px_nm_max": float(g["px_nm"].max())})
    return pd.DataFrame(out)


def organ_text(rows: pd.DataFrame) -> str:
    t = organ_table(rows)
    if not len(t):
        return "No images analysed yet."
    lines = [f"{'organ':<22}{'images':>7}{'membrane':>10}{'thickness (image medians)':>28}{'continuity':>12}{'gaps/10 µm':>12}"]
    for _, r in t.iterrows():
        lines.append(f"{str(r['organ'])[:21]:<22}{r['images']:>7}{r['membrane_um']:>7.0f} µm"
                     f"{r['thickness_median_nm']:>10.0f} nm ({r['thickness_min_nm']:.0f}-{r['thickness_max_nm']:.0f})"
                     f"{'':>4}{r['continuity_lower_pct']:>5.0f}-{r['continuity_pct']:.0f} %{r['gaps_per_10um']:>10.2f}")
    notes = []
    if len(t) == 1:
        notes.append("Only one organ so far. Analyse a folder from another organ (set 'Organ' first) to compare.")
    if (t["samples"] <= 1).any():
        notes.append("An organ represented by one sample cannot be told apart from that one sample.")
    if rows["px_nm"].max() > 2 * rows["px_nm"].min():
        notes.append("Pixel sizes differ by more than 2x between images; coarse images give coarser thickness.")
    return "\n".join(lines + [""] + notes)


def export_dataset(ds: Dataset, folder: str) -> dict:
    os.makedirs(folder, exist_ok=True)
    out = {"images": os.path.join(folder, "dataset_images.csv"), "organs": os.path.join(folder, "dataset_organs.csv")}
    ds.rows.to_csv(out["images"], index=False)
    organ_table(ds.rows).to_csv(out["organs"], index=False)
    if len(ds.windows):
        out["windows"] = os.path.join(folder, "dataset_pattern_windows.csv")
        ds.windows.to_csv(out["windows"], index=False)
    if ds.skipped:
        out["skipped"] = os.path.join(folder, "dataset_skipped.csv")
        pd.DataFrame(ds.skipped, columns=["image", "reason"]).to_csv(out["skipped"], index=False)
    return out
