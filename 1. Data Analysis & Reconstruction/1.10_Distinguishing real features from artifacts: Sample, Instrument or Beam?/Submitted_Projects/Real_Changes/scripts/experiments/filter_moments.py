"""Read each fitted 11 x 11 filter as contrast, shift, blur and stretch, and test whether that separates a focus step
from an astigmatism step (synthetic recordings, where the kind and start frame are known).

Per filter w (weights over offsets r = (x, y), centre 0):
    contrast = sum of the weights
    shift    = sum(w r) / sum(w)                          (centre of the weights, px)
    size     = sum(w |r|^2) / sum(w)                      (spread; smaller than the others' = sharper)
    stretch  = (l1 - l2) / (|l1| + |l2|), l1 >= l2 the eigenvalues of sum(w r r^T) / sum(w)
               (0 = round, 1 = a line), with the direction of l1

For a step that starts at frame `onset` the change of each number is the mean after minus the mean before.
Run: uv run python -m scripts.experiments.filter_moments   -> reports/earlier-method/filter_moments.csv and .png

EARLIER METHOD: this reads the free 11 x 11 filter of the earlier method ([filters] compare = "restored",
origin/restore.py). The current method ([filters] compare = "parametric") fits no such filter, so the outputs are
kept in reports/earlier-method/ (see its README.md) and are not part of the current results.
"""
import tomllib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from origin.data import RESULTS, ROOT, synthetic  # noqa: E402
from origin.frames import load  # noqa: E402
from origin.restore import fitted_filters  # noqa: E402

OUT = RESULTS / "earlier-method"

CONFIG = tomllib.loads((ROOT / "config" / "config.toml").read_text())
DATA = synthetic()
KINDS = ("focus", "astigmatism")


def moments(w: np.ndarray) -> dict:
    """Contrast, shift, size and stretch of one filter."""
    reach = w.shape[0] // 2
    y, x = np.mgrid[-reach:reach + 1, -reach:reach + 1].astype(float)
    total = w.sum()
    cx, cy = (w * x).sum() / total, (w * y).sum() / total
    dx, dy = x - cx, y - cy
    cov = np.array([[(w * dx * dx).sum(), (w * dx * dy).sum()], [(w * dx * dy).sum(), (w * dy * dy).sum()]]) / total
    low, high = np.linalg.eigvalsh(cov)
    return dict(contrast=total, shift=float(np.hypot(cx, cy)), size=float(np.trace(cov)),
                stretch=float((high - low) / (abs(high) + abs(low) + 1e-12)))


def response(w: np.ndarray, n: int = 32, rings: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """The filter's response per spatial frequency, split into its round part (mean over each ring of frequencies)
    and the rest (what depends on direction): a focus change should move the round part, astigmatism the rest."""
    reach = w.shape[0] // 2
    padded = np.roll(np.pad(w, ((0, n - w.shape[0]), (0, n - w.shape[1]))), (-reach, -reach), (0, 1))
    gain = np.abs(np.fft.fft2(padded))
    f = np.fft.fftfreq(n)
    ring = np.clip(np.digitize(np.hypot(*np.meshgrid(f, f)), np.linspace(0, 0.5, rings + 1)) - 1, 0, rings - 1)
    radial = np.array([gain[ring == r].mean() for r in range(rings)])
    return radial[ring], gain - radial[ring]


def one(case: str) -> dict:
    label = DATA.labels[case]
    filters = fitted_filters(load(DATA.folder, DATA.cases[case]), CONFIG["stage"], CONFIG["filters"])
    per_frame = pd.DataFrame([moments(w) for w in filters])
    onset = int(label["onset"])
    change = per_frame.iloc[onset:].mean() - per_frame.iloc[:onset].mean()
    parts = [response(w) for w in filters]
    round_change, direction_change = (
        float(np.linalg.norm(np.mean([p[i] for p in parts[onset:]], 0) - np.mean([p[i] for p in parts[:onset]], 0)))
        for i in (0, 1))
    return dict(case=case, kind=label["kind"], onset=onset, specimen=DATA.cases[case]["specimen"],
                **{f"change_{k}": v for k, v in change.items()},
                direction_share=direction_change / (round_change + direction_change + 1e-12))


def best_split(values: pd.Series, kinds: pd.Series) -> tuple[float, float]:
    """The threshold on one number that sorts the most recordings into the right kind, and that share."""
    best = (0.0, np.nan)
    for t in np.unique(values):
        for above in KINDS:
            guess = np.where(values >= t, above, KINDS[1 - KINDS.index(above)])
            share = float((guess == kinds).mean())
            if share > best[0]:
                best = (share, t)
    return best


def main():
    cases = [c for c, label in DATA.labels.items() if label["kind"] in KINDS]
    table = pd.DataFrame([one(c) for c in cases])
    table["abs_change_size"] = table["change_size"].abs()
    table["abs_change_stretch"] = table["change_stretch"].abs()
    table.to_csv(OUT / "filter_moments.csv", index=False)
    print(table.groupby("kind")[["abs_change_size", "abs_change_stretch", "change_contrast"]].median())
    for column in ("abs_change_size", "abs_change_stretch", "direction_share"):
        share, t = best_split(table[column], table["kind"])
        print(f"{column}: one threshold sorts {share:.0%} of {len(table)} correctly (threshold {t:.3g})")

    fig, ax = plt.subplots(figsize=(5, 4))
    for kind, colour in zip(KINDS, ("tab:orange", "tab:purple")):
        part = table[table["kind"] == kind]
        ax.scatter(part["abs_change_size"], part["abs_change_stretch"], s=14, c=colour, label=f"{kind} ({len(part)})")
    ax.set(xlabel="change in filter size (px²)", ylabel="change in filter stretch", xscale="symlog")
    ax.legend()
    ax.set_title("Fitted filters before vs after the step (synthetic)")
    fig.savefig(OUT / "filter_moments.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
