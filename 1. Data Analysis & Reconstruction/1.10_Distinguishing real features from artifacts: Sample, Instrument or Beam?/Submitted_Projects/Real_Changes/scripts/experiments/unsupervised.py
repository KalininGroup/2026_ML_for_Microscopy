"""An unsupervised look at the recordings: generic Fourier-space features, then k-means, scored against what is known.

    uv run python -m scripts.experiments.unsupervised        writes reports/unsupervised.json and reports/6_clusters.png

Features (the same 26 for every recording; none is built for one noise type):
- after undoing the logged stage move, the coherence between two frames in 6 rings of spatial frequency, for
  neighbouring frames (mean) and for the first and last frame: 12 numbers. Coherence is 1 where only the stage moved.
- the change of power from the first to the last frame in the same 6 rings (log ratio): 6 numbers.
- in the difference image of the first and last frame: the share of its power on the two frequency axes (lines
  along rows or columns), its kurtosis (lone pixels), and the share of pixels far from their neighbours: 4 numbers.
- the spread of the frames' mean brightness, and how the change from frame 1 grows: its value at frame 2, its
  value at frame 5, and how straight that growth is: 4 numbers.

The 600 augmented tuning recordings are clustered; the 90 challenge recordings are placed on the same map.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import kurtosis
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.preprocessing import QuantileTransformer

from scripts.experiments.augment import NOISES

HERE = Path(__file__).resolve().parents[2]
AUGMENTED = HERE / "data" / "augmented-600"
KIT = HERE / "data" / "starter-kit" / "challenges" / "05-sample-instrument-beam" / "data"
RESULTS = HERE / "reports"
RINGS = np.linspace(0.02, 0.5, 7)


def table(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def aligned(raw, case):
    """Frames moved back by the logged stage position, cropped to what all of them share."""
    frames = raw["frames"].astype(float)
    px = raw["stage_nm"] * 10 / float(case["pixel_A"])
    ky, kx = np.meshgrid(np.fft.fftfreq(frames.shape[1]), np.fft.fftfreq(frames.shape[2]), indexing="ij")
    out = []
    for f, (dx, dy) in zip(frames, px - px[0]):
        out.append(np.fft.ifft2(np.fft.fft2(f) * np.exp(2j * np.pi * (kx * dx + ky * dy))).real)
    m = min(int(np.ceil(np.abs(px - px[0]).max())) + 2, 30)
    return np.array(out)[:, m:-m, m:-m]


def spectrum(f):
    n = f.shape[0]
    window = np.outer(np.hanning(n), np.hanning(n))
    return np.fft.fft2((f / f.mean() - 1) * window)


def ring_index(n):
    ky, kx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    return np.digitize(np.hypot(kx, ky), RINGS) - 1, kx, ky


def coherence(a, b, rings):
    cross = a * np.conj(b)
    return [abs(cross[rings == r].sum()) / np.sqrt((abs(a[rings == r]) ** 2).sum() * (abs(b[rings == r]) ** 2).sum())
            for r in range(len(RINGS) - 1)]


def features(raw, case):
    f = aligned(raw, case)
    n = f.shape[1]
    rings, kx, ky = ring_index(n)
    spectra = [spectrum(a) for a in f]
    neighbours = np.mean([coherence(spectra[k], spectra[k + 1], rings) for k in range(len(f) - 1)], 0)
    ends = coherence(spectra[0], spectra[-1], rings)
    power = [np.log((abs(spectra[-1][rings == r]) ** 2).sum() / (abs(spectra[0][rings == r]) ** 2).sum())
             for r in range(len(RINGS) - 1)]
    diff = f[-1] / f[-1].mean() - f[0] / f[0].mean()
    d = abs(np.fft.fft2(diff)) ** 2
    axes = (d[(abs(kx) < 1.5 / n) & (abs(ky) > 0.02)].sum() + d[(abs(ky) < 1.5 / n) & (abs(kx) > 0.02)].sum()) / d.sum()
    local = diff - median_filter(diff, 3)
    lone = np.mean(abs(local) > 6 * np.median(abs(local)) / 0.674)
    raw_means = raw["frames"].reshape(len(raw["frames"]), -1).mean(1)
    flicker = raw_means.std() / raw_means.mean()
    change = [1 - np.mean(coherence(spectra[0], s, rings)) for s in spectra[1:]]
    straight = np.corrcoef(np.arange(len(change)), change)[0, 1] if np.std(change) > 0 else 0.0
    return [*neighbours, *ends, *power, axes, kurtosis(diff.ravel()), lone, abs(local).std(), flicker,
            change[0], change[-1], straight]


def main():
    flags = {r["case"]: r for r in table(AUGMENTED / "flags.csv")}
    cases = table(AUGMENTED / "cases.csv")
    causes = {r["case"]: r["origin"] for r in table(RESULTS.parent / "data" / "synthetic" / "labels.csv")}
    X = np.array([features(np.load(AUGMENTED / c["file"]), c) for c in cases])
    challenge = table(KIT / "cases.csv")
    Y = np.array([features(np.load(KIT / c["file"]), c) for c in challenge])
    # each feature to a normal spread by its rank, so that no long-tailed feature dominates the distances
    ranks = QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=0).fit(X)
    Xs, Ys = ranks.transform(X), ranks.transform(Y)
    pca = PCA(0.9, random_state=0).fit(Xs)
    P, Q = pca.transform(Xs), pca.transform(Ys)
    tried = {k: silhouette_score(P, KMeans(k, n_init=10, random_state=0).fit_predict(P)) for k in range(4, 25)}
    k = max(tried, key=tried.get)
    km = KMeans(k, n_init=10, random_state=0).fit(P)
    groups = km.labels_
    # how well each known thing is captured: score every recording by its cluster's share of that thing
    # (leaving the recording itself out), and ask how well that score separates present from absent (AUC)
    def captured(truth):
        truth = np.asarray(truth, float)
        score = np.empty(len(truth))
        for g in range(k):
            members = groups == g
            total, count = truth[members].sum(), members.sum()
            score[members] = (total - truth[members]) / max(count - 1, 1)
        return round(float(roc_auc_score(truth, score)), 3) if 0 < truth.sum() < len(truth) else None
    names = [c["case"] for c in cases]
    report = dict(features=X.shape[1], pca_dimensions=int(pca.n_components_), clusters=k,
                  silhouette={str(a): round(float(b), 3) for a, b in tried.items()},
                  noise_auc={nz: captured([int(flags[n][nz]) for n in names]) for nz in NOISES},
                  cause_auc={c: captured([causes[flags[n]["source"]] == c for n in names])
                             for c in ("sample", "instrument", "beam")},
                  clusters_described=[])
    for g in range(k):
        members = [n for n, gg in zip(names, groups) if gg == g]
        share = {nz: round(np.mean([int(flags[n][nz]) for n in members]), 2) for nz in NOISES}
        cause = {c: round(np.mean([causes[flags[n]["source"]] == c for n in members]), 2)
                 for c in ("sample", "instrument", "beam")}
        report["clusters_described"].append(dict(cluster=chr(65 + g), size=len(members),
                                                  noise_share={a: b for a, b in share.items() if b >= 0.4},
                                                  cause_share=cause))
    distance = np.min(np.linalg.norm(Q[:, None] - km.cluster_centers_[None], axis=2), 1)
    usual = np.percentile(np.min(np.linalg.norm(P[:, None] - km.cluster_centers_[None], axis=2), 1), 95)
    report["challenge_far_from_every_cluster"] = int((distance > usual).sum())
    report["challenge_clusters"] = {chr(65 + g): int((km.predict(Q) == g).sum()) for g in range(k)}
    (RESULTS / "unsupervised.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({key: report[key] for key in report if key not in ("silhouette",)}, indent=1))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ax.scatter(P[:, 0], P[:, 1], c=groups, cmap="tab20", s=10, alpha=0.6, linewidths=0)
    ax.scatter(Q[:, 0], Q[:, 1], s=26, facecolors="none", edgecolors="black", linewidths=0.8,
               label="challenge recordings")
    for g, c in enumerate(km.cluster_centers_):
        ax.text(c[0], c[1], chr(65 + g), fontsize=12, weight="bold", ha="center", va="center")
    ax.set_xlabel("first principal direction")
    ax.set_ylabel("second principal direction")
    ax.legend(frameon=False, loc="best")
    fig.savefig(RESULTS / "6_clusters.png", dpi=160)


if __name__ == "__main__":
    main()
