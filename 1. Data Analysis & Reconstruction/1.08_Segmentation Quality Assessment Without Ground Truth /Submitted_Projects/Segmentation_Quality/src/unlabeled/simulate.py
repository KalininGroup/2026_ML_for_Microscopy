"""Training examples: damaged copies of ground truth with known Dice."""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .config import BLOCK, MIXED_COPIES, SEED
from .features import shape_cues
from .metrics import dice
from .preprocessing.masks import read_mask


def find_vesicles(mask):
    """Number the vesicles: fill the rings slice by slice, then connect in 3D."""
    filled = np.stack([ndi.binary_fill_holes(s) for s in mask])
    labels, n = ndi.label(ndi.binary_opening(filled, np.ones((1, 3, 3))))
    size = np.bincount(labels.ravel(), minlength=n + 1)
    keep = size >= 500  # smaller pieces are not vesicles
    keep[0] = False
    return (np.cumsum(keep) * keep)[labels]


def copies_without_vesicles(volume, candidates, gt_path):
    """Every real candidate, and copies that lost 10%, 30% and 50% of the vesicles.

    Shape cues are shares of the candidate's own volume, so they cannot see that
    whole vesicles are absent. These copies teach the model to use the volume.
    """
    gt = read_mask(gt_path)
    vesicles = find_vesicles(gt)
    nearest = ndi.distance_transform_edt(vesicles == 0, return_distances=False, return_indices=True)
    owner = vesicles[tuple(nearest)]  # the closest vesicle of every voxel
    rng = np.random.default_rng(int("".join(filter(str.isdigit, volume))))
    rows = []
    for f in candidates:
        mask, order = read_mask(f), rng.permutation(np.arange(1, vesicles.max() + 1))
        for share in (0, 0.1, 0.3, 0.5):
            copy = mask & ~np.isin(owner, order[:round(share * len(order))])
            rows.append({"volume_id": volume, "file": f.name, "deleted": share,
                         "dice": dice(copy, gt), **shape_cues(copy, rings=True)})
    return rows


def vesicle_groups(table, mixed=12, plain=3):
    """Training groups: the real candidates, and groups in which one to three
    candidates are replaced by their copies without some of the vesicles."""
    rng = np.random.default_rng(SEED)
    groups = []
    for v, t in table.groupby("volume_id"):
        real, copies = t[t["deleted"] == 0], t[t["deleted"] > 0]
        for k in range(plain + mixed):
            group = real
            if k >= plain:
                chosen = rng.choice(real["file"], rng.integers(1, 4), replace=False)
                group = pd.concat([real[~real["file"].isin(chosen)]] + [
                    copies[copies["file"] == f].sample(1, random_state=int(rng.integers(1e9)))
                    for f in chosen])
            groups.append(group.assign(volume_id=f"{v}_{k}", source=v))
    return pd.concat(groups, ignore_index=True)


def random_field(sigma, rng):
    """Smooth random pattern with mean 0 and standard deviation 1."""
    x = ndi.gaussian_filter(rng.normal(size=(BLOCK,) * 3).astype(np.float32), sigma, mode="wrap")
    return (x - x.mean()) / x.std()


def signed_distance(mask):
    """Distance to the surface: positive inside the mask, negative outside."""
    inside = ndi.distance_transform_edt(np.pad(mask, 1, mode="edge"))[1:-1, 1:-1, 1:-1]
    return np.where(mask, inside - 0.5, 0.5 - ndi.distance_transform_edt(~mask)).astype(np.float32)


def damage(truth, depth, kind, severity, rng, extreme=False):
    """Damaged copy of a mask. `depth` is its signed distance, severity is 0-1.
    With `extreme`, one network-like copy in four invents a lot of tissue."""
    volume = truth.sum()
    amount = 0.08 + 0.3 * severity  # share of the volume to change

    if kind == "cuts":  # cubes and balls removed
        a = truth.copy()
        for _ in range(3000):
            centre, r = [rng.integers(0, BLOCK) for _ in range(3)], rng.integers(4, 9)
            box = tuple(slice(max(0, c - r), c + r) for c in centre)
            if rng.random() < 0.5:
                a[box] = False
            else:
                grid = np.ogrid[tuple(slice(b.start, min(b.stop, BLOCK)) for b in box)]
                a[box] &= ~(sum((g - c) ** 2 for g, c in zip(grid, centre)) <= r * r)
            if volume - a.sum() > amount * volume:
                break
        return a

    if kind == "erosion":  # surface layer removed
        return depth > np.quantile(depth[truth], amount)

    if kind == "dilation":  # surface layer added
        outside = depth[~truth]
        k = int(min(outside.size * 0.9, volume * amount * 1.3))
        return depth > np.partition(outside, -k)[-k]

    if kind == "bites":  # irregular pieces missing along the surface
        rim = truth & (depth < rng.uniform(5, 12))
        x = random_field(rng.uniform(2, 4), rng)
        share = min(0.98, amount * volume / rim.sum())
        return truth & ~(rim & (x > np.quantile(x[rim], 1 - share)))

    if kind == "noise":  # patches flipped near the surface
        band = np.abs(depth) < rng.uniform(6, 30)
        x = random_field(rng.uniform(1.2, 2.2), rng)
        return truth ^ (band & (x > np.quantile(x, 1 - (0.06 + 0.22 * severity))))

    # "network": smoothed borders, large regions missed or invented, and streaks
    # along the axes as seen in the real network predictions of this dataset
    streaks = sum(ndi.gaussian_filter(rng.normal(size=truth.shape).astype(np.float32),
                                      [12 if i == axis else 0.7 for i in range(3)])
                  for axis in range(3))
    streaks /= streaks.std()
    regions = random_field(rng.uniform(10, 22), rng)
    smooth = ndi.gaussian_filter(truth.astype(np.float32), rng.uniform(0.7, 2.5))
    w = severity ** 1.5
    unsure = np.exp(-2 * np.abs(smooth - 0.5 + 0.45 * w * regions))
    # A positive bias invents tissue. Strong ones are needed because some network
    # predictions in this dataset fill a nearly empty volume.
    if extreme and rng.random() >= 0.75:
        bias = rng.uniform(0.4, 1.2)
    else:
        bias = w * rng.uniform(-0.2, 0.45)
    return (smooth + w * 0.45 * regions + bias
            + rng.uniform(0.02, 0.12 + 0.35 * w) * streaks * unsure) > 0.5


def damaged_set(gt, source, number, extreme):
    """Simulated volume: ten damaged copies of one block, two of each kind.

    The two placenta ground truths are about 85% tissue, whereas many other
    volumes are sparse. To cover these, the undamaged block is a piece of ground
    truth, its inverse, or (gt=None) a random tissue-like pattern. As in the real
    data, a volume contains either eroded or dilated copies. `extreme` adds very
    sparse volumes and network-like copies that fill almost everything.
    """
    rng = np.random.default_rng([number, sum(map(ord, source))])
    for _ in range(60):
        if gt is None:
            x = random_field(rng.uniform(4, 12), rng)
            share = (np.exp(rng.uniform(np.log(0.01), np.log(0.85))) if extreme
                     else rng.uniform(0.04, 0.85))
            truth = x > np.quantile(x, 1 - share)
        else:
            corner = [rng.integers(0, s - BLOCK) for s in gt.shape]
            truth = gt[tuple(slice(c, c + BLOCK) for c in corner)]
            if number % 2:
                truth = ~truth
        if (0.008 if extreme else 0.03) < truth.mean() < 0.96:
            break
    depth = signed_distance(truth)
    size_change = "erosion" if rng.random() < 0.5 else "dilation"
    rows = []
    kinds = ("cuts", "bites", "noise", size_change, "network")
    for kind in kinds:
        for low, high in ((0, 0.6), (0.4, 1)):  # a lighter and a heavier copy
            a = damage(truth, depth, kind, rng.uniform(low, high), rng, extreme)
            rows.append({"volume_id": f"{source}_{number}{'x' if extreme else ''}", "source": source, "kind": kind,
                         "dice": dice(a, truth), **shape_cues(a, rings=False)})
    # Damage kinds in random combinations. Drawn after the single
    # kinds, so the copies above stay exactly as before.
    for _ in range(MIXED_COPIES):
        mix = sorted(rng.choice(kinds, size=int(rng.integers(2, 4)), replace=False))
        a = truth
        for kind in rng.permutation(mix):
            a = damage(a, signed_distance(a), kind, rng.uniform(0.1, 0.7), rng)
        rows.append({"volume_id": f"{source}_{number}{'x' if extreme else ''}", "source": source,
                     "kind": "+".join(mix), "dice": dice(a, truth), **shape_cues(a, rings=False)})
    return rows
