"""Independent audit of synthetic beta signed sweeps.

Run python3 audit.py SPLIT_DIR OUTPUT_DIR Atomap=PATH Atomap_fit=PATH v0_37_adaptive=PATH
and supply every method in the frozen comparison as a name=path argument.
Dependencies: NumPy, SciPy, pandas (tested with pandas 3.1.2).
The only model outputs needed are per-image x,y coordinate CSVs.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

KINDS = ["inplane", "within", "gap"]
DELTAS = [-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20]


def read(path):
    return pd.read_csv(path, dtype={"image_id": str, "geometry_id": str})


def xy(data, scale):
    x = data[["x_px", "y_px"]].to_numpy(float) * scale
    assert np.isfinite(x).all()
    return x


def interior(x, scale):
    return ((x >= 80) & (x <= 255 * scale - 80)).all(axis=1)


def edges(labels, m, scale):
    # Integer index of each motif row and lateral position in thirds of a pitch.
    # This never infers adjacency or projection axes from a prediction.
    b, l, c = np.array([s.split(".") for s in labels.atom_id], int).T
    assert np.array_equal(l, labels.layer.str[1:].astype(int))
    g = xy(labels, scale)
    keep = interior(g, scale)
    row = b * 5 + l - 1
    tick = c * 3 + (b - l + 1) % 3
    assert len(set(zip(row, tick))) == len(g)
    i, j = np.where(
        keep[:, None]
        & keep
        & (
            ((row[:, None] == row) & (tick[:, None] + 3 == tick))
            | ((row[:, None] + 1 == row) & (abs(tick[:, None] - tick) == 1))
        )
    )
    k = np.where(row[i] == row[j], 0, np.where(l[i] == 5, 2, 1))
    axes = np.array([[m.ux, m.uy], [m.nx, m.ny]])
    np.testing.assert_allclose(axes @ axes.T, np.eye(2), atol=1e-12)
    unit = axes[(k > 0).astype(int)]
    truth = np.sum((g[j] - g[i]) * unit, axis=1)
    expected = np.array([m.pitch_pm, m.d12_pm, m.d23_pm, m.d34_pm, m.d45_pm, m.gap_pm])
    np.testing.assert_allclose(
        truth, expected[np.where(k == 0, 0, l[i])], atol=1e-9, rtol=0
    )
    return g, keep, i, j, np.array(KINDS)[k], unit, truth


def score(folder, paths, deltas=DELTAS):
    meta = read(folder / "inputs.csv")
    assert meta.image_id.is_unique and set(meta.phase) == {"beta"}
    assert set(meta.change) == set(KINDS)
    for _, series in meta.groupby(["geometry_id", "replicate", "change"]):
        assert sorted(series.delta_pm) == deltas
    assert meta.groupby(["geometry_id", "replicate"]).size().eq(len(deltas) * len(KINDS)).all()
    labels = read(folder / "labels.csv").groupby("image_id")
    assert set(labels.groups) == set(meta.image_id)
    methods = {}
    for name, path in paths.items():
        data = read(path)
        assert set(data.image_id) <= set(meta.image_id)
        methods[name] = {iid: part for iid, part in data.groupby("image_id")}
    pairs, frames = [], []
    for m in meta.itertuples():
        iid = m.image_id
        a = labels.get_group(iid)
        scale = m.pixel_A * 100
        g, keep, i, j, kind, u, truth = edges(a, m, scale)
        tree = cKDTree(g)
        assert not tree.query_pairs(100)  # matching balls cannot overlap
        ids = a.atom_id.to_numpy()
        d = {
            "image_id": iid,
            "geometry_id": m.geometry_id,
            "replicate": m.replicate,
            "change": m.change,
            "delta_pm": m.delta_pm,
            "kind": kind,
            "left": ids[i],
            "right": ids[j],
            "truth": truth,
        }
        for name, images in methods.items():
            p = xy(images.get(iid, a.iloc[:0]), scale)
            dis, near = tree.query(p)
            # If multiple predictions point to one atom, take the closest only.
            order = np.argsort(dis)
            order = order[dis[order] <= 50]
            idx, first = np.unique(near[order], return_index=True)
            take = order[first]
            q = np.full_like(g, np.nan)
            q[idx] = p[take]
            extra = interior(p, scale)
            extra[take] = False
            miss = keep & np.isnan(q[:, 0])
            lengths = np.sum((q[j] - q[i]) * u, axis=1)
            assert np.all(lengths[np.isfinite(lengths)] > 0)
            err = lengths - truth
            d[name] = err
            cost = np.nansum(abs(err)) + 100 * (np.isnan(err).sum() + extra.sum())
            frames.append(
                {
                    "image_id": iid,
                    "method": name,
                    "geometry_id": m.geometry_id,
                    "columns": keep.sum(),
                    "misses": miss.sum(),
                    "extras": extra.sum(),
                    "pairs": len(err),
                    "found": np.isfinite(err).sum(),
                    "abs_sum": np.nansum(abs(err)),
                    "penalty_sum": cost,
                }
            )
        pairs.append(pd.DataFrame(d))
    return pd.concat(pairs, ignore_index=True), pd.DataFrame(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("methods", nargs="+")
    parser.add_argument(
        "--check", type=Path, help="Compare to frozen seven-method review output"
    )
    parser.add_argument("--stress", action="store_true", help="Expect 0 and ±3/7 pm sweeps")
    args = parser.parse_args()
    paths = dict(s.split("=", 1) for s in args.methods)
    names = list(paths)
    p, f = score(args.folder, paths, [-7, -3, 0, 3, 7] if args.stress else DELTAS)
    totals = f.groupby("method").sum(numeric_only=True)
    totals["penalized_pm"] = totals.penalty_sum / totals.pairs
    if "HILLCLIMB_RESULT" in os.environ:
        assert len(paths) == 1
        cases = dict(zip(f.image_id, f.penalty_sum / f.pairs))
        Path(os.environ["HILLCLIMB_RESULT"]).write_text(
            json.dumps({"score": totals.penalized_pm.iloc[0], "instances": cases})
        )
        return
    args.dest.mkdir(exist_ok=True, parents=True)
    f.to_csv(args.dest / "frames.csv", index=False)
    common = p.dropna()
    totals["common_n"] = len(common)
    totals["common_pm"] = common[names].abs().mean()
    totals["signed_pm"] = common[names].mean()
    totals["own_pm"] = p[names].abs().mean()
    print(totals.to_string())
    totals.to_csv(args.dest / "summary.csv")
    key = ["image_id", "left", "right"]
    assert not p.duplicated(key).any()
    print(
        "shared pair SHA256",
        hashlib.sha256(
            common[key].sort_values(key).to_csv(index=False).encode()
        ).hexdigest(),
    )
    report(args.dest, p, names)
    if args.check:
        crosscheck(args.check, args.dest, p)


def interval(blocks):
    # Paired bootstrap across independent geometries, including every frame.
    rng = np.random.default_rng(20261216)
    a = blocks.to_numpy()
    idx = rng.integers(len(a), size=(20000, len(a)))
    draws = a[idx].sum(1)
    return np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])


def report(dest, p, names):
    contrasts = []
    for kind in KINDS + ["all"]:
        q = p.dropna()
        if kind != "all":
            q = q[q.kind == kind]
        for base in ["Atomap", "Atomap_fit"]:
            if base not in names:
                continue
            for name in names:
                if name == base:
                    continue
                diff = q[name].abs() - q[base].abs()
                b = diff.groupby(q.geometry_id).agg(["sum", "count"])
                contrasts.append(
                    {
                        "method": name,
                        "baseline": base,
                        "kind": kind,
                        "n": len(q),
                        "delta_mae_pm": diff.mean(),
                        "lo95": interval(b)[0],
                        "hi95": interval(b)[1],
                        "wins": (b["sum"] < 0).sum(),
                        "geometries": len(b),
                    }
                )
    if contrasts:
        table = pd.DataFrame(contrasts)
        table.to_csv(dest / "contrasts.csv", index=False)
        print(table[table.method == names[-1]].to_string(index=False))
    q = p[p.kind == p.change]
    keys = ["geometry_id", "change", "replicate", "left", "right"]
    z = q[q.delta_pm == 0][keys + ["truth"] + names]
    response = q.merge(z, on=keys, validate="m:1", suffixes=("", "_zero"))
    np.testing.assert_allclose(
        response.truth - response.truth_zero, response.delta_pm, rtol=0, atol=1e-9
    )
    for name in names:
        response[name] -= response[name + "_zero"]
    # Zero is the reference image itself, so it only tests alignment.
    nonzero = response.dropna().query("delta_pm != 0")
    measured = nonzero[names].add(nonzero.delta_pm, axis=0)
    wrong = measured.mul(nonzero.delta_pm, axis=0) <= 0
    print("wrong individual signs on", len(nonzero), "common responses")
    print(wrong.sum())
    paired = []
    group = ["geometry_id", "change", "replicate", "delta_pm"]
    for fields, rows in response.groupby(group):
        for scope in ("common", "own"):
            frame = rows.dropna() if scope == "common" else rows
            for name in names:
                x = frame[name].dropna()
                paired.append(
                    dict(
                        zip(group, fields),
                        method=name,
                        set=scope,
                        eligible=len(rows),
                        n=len(x),
                        truth_pm=fields[-1],
                        measured_pm=fields[-1] + x.mean(),
                        mae_pm=x.abs().mean(),
                    )
                )
    paired = pd.DataFrame(paired)
    paired.to_csv(dest / "paired.csv", index=False)
    signed = paired.query("set == 'common' and delta_pm != 0").copy()
    signed["wrong_sign"] = signed.delta_pm * signed.measured_pm <= 0
    signed["bias"] = signed.measured_pm - signed.delta_pm
    print(
        signed.groupby("method").agg(
            {"wrong_sign": "sum", "mae_pm": "mean", "bias": "mean"}
        )
    )
    signed.groupby(["change", "method"]).mae_pm.mean().to_csv(
        dest / "response_by_change.csv"
    )
    by_geo = signed.groupby(["geometry_id", "method"]).mae_pm.mean().unstack()
    by_geo.to_csv(dest / "response_by_geometry.csv")
    print(by_geo.to_string())
    for base in ["Atomap", "Atomap_fit"]:
        if base not in names:
            continue
        x = p.dropna()
        total = x[[base, names[-1]]].abs().groupby(x.geometry_id).sum()
        print(
            "MAE ratio",
            base,
            total.sum().iloc[0] / total.sum().iloc[1],
            interval(total),
        )
        print(
            "response ratio",
            base,
            by_geo[base].mean() / by_geo[names[-1]].mean(),
            interval(by_geo[[base, names[-1]]]),
        )
    for name in names[:-1]:
        diff = by_geo[names[-1]] - by_geo[name]
        print(
            "response difference vs",
            name,
            diff.mean(),
            interval(pd.DataFrame({"diff": diff, "count": 1})),
            "wins",
            (diff < 0).sum(),
        )


def compare_rows(left, right, key, values):
    a = left.set_index(key).sort_index()[values]
    b = right.set_index(key).sort_index()[values]
    assert a.index.is_unique and b.index.is_unique
    pd.testing.assert_index_equal(a.index, b.index, exact=False)
    np.testing.assert_allclose(
        a.to_numpy(), b.to_numpy(), atol=1e-8, rtol=0, equal_nan=True
    )
    print("verified", len(a), "rows by", key, "max difference", np.nanmax(abs(a - b)))


def crosscheck(src, dest, p):
    compare_rows(
        read(dest / "frames.csv"),
        read(src / "frames.csv"),
        ["image_id", "method"],
        ["columns", "misses", "extras", "pairs", "found", "abs_sum", "penalty_sum"],
    )
    compare_rows(
        read(dest / "paired.csv"),
        read(src / "paired.csv"),
        ["geometry_id", "change", "replicate", "delta_pm", "method", "set"],
        ["eligible", "n", "truth_pm", "measured_pm", "mae_pm"],
    )
    pairs = p.rename(columns={"left": "atom_a", "right": "atom_b", "truth": "truth_pm"})
    pairs["atomap_pm"] = pairs.Atomap + pairs.truth_pm
    pairs["atomap_fit_pm"] = pairs.Atomap_fit + pairs.truth_pm
    pairs["unet_fit_pm"] = pairs.v0_37_adaptive + pairs.truth_pm
    compare_rows(
        pairs,
        read(src / "distances.csv.gz"),
        ["image_id", "geometry_id", "atom_a", "atom_b", "kind"],
        ["truth_pm", "atomap_pm", "atomap_fit_pm", "unet_fit_pm"],
    )


if __name__ == "__main__":
    main()
