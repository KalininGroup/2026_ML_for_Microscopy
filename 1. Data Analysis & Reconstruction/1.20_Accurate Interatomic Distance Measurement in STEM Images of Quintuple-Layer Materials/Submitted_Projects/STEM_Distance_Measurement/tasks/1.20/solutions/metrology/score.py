"""Local metric. Supply model=predictions.csv for every method in one comparison."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from exchange import coords, inputs, points, write
from geometry import KINDS, distances, geometry, inside, match


def interval(groups):
    # Resample entire geometries. Input rows hold numerator and denominator.
    cells = np.array(list(groups.values()), float)
    if len(cells) < 2:
        return ("", "")
    rng = np.random.default_rng(42)
    samples = cells[rng.integers(len(cells), size=(2000, len(cells)))].sum(1)
    return tuple(
        np.nanpercentile(samples[:, 0] / np.maximum(samples[:, 1], 1), [2.5, 97.5])
    )


def evaluate(folder, meta, methods, out):
    labels = points(folder / "labels.csv")
    pred = {key: points(path) for key, path in methods.items()}
    keys = list(methods)
    frames, errors, kinds, groups, responses = [], [], [], [], []
    paired = defaultdict(dict)
    for m in meta:
        idx, px = m["image_id"], float(m["pixel_A"])
        gid = m["geometry_id"]
        change, delta = m["change"], float(m["delta_pm"])
        group = labels[idx]
        g = coords(group)
        layer = np.array([int(r["layer"].lstrip("L")) for r in group])
        geom = geometry(g, layer, px, change != "none")
        i, j, k, _, _ = geom
        true = distances(g, geom, px)
        eligible = inside(g, px)
        results = []
        for name, data in pred.items():
            a, extra = match(coords(data[idx]), g, px)
            err = distances(a, geom, px) - true
            results.append(err)
            radial = np.linalg.norm((a - g)[eligible], axis=1) * px * 100
            misses = np.isnan(radial).sum()
            # Fixed denominator, charge 100 pm for every unavailable pair and extra column.
            penalty = np.nan_to_num(abs(err), nan=100).sum() + 100 * extra
            frames.append(
                [
                    idx,
                    gid,
                    change,
                    delta,
                    name,
                    eligible.sum(),
                    misses,
                    extra,
                    np.nansum(radial),
                    len(k),
                    np.isfinite(err).sum(),
                    np.nansum(abs(err)),
                    penalty,
                ]
            )
        values = np.array(results).T
        errors.append(values)
        kinds.append(k)
        groups.extend([gid] * len(k))
        if change in KINDS:
            mask = k == KINDS.index(change)
            ids = [r["atom_id"] for r in group]
            assert len(set(ids)) == len(ids)
            lookup = {
                tuple(sorted((ids[a], ids[b]))): np.r_[d, v + d]
                for a, b, d, v in zip(i[mask], j[mask], true[mask], values[mask])
            }
            series = paired[gid, change, m["replicate"]]
            assert delta not in series
            series[delta] = lookup
    out.mkdir(exist_ok=True, parents=True)
    write(
        out / "frames.csv",
        "image_id geometry_id change delta_pm method columns misses extras radial_sum pairs found abs_sum penalty_sum",
        frames,
    )
    e, k, g = np.vstack(errors), np.concatenate(kinds), np.array(groups)
    common = np.isfinite(e).all(1)
    summary = []
    for col, name in enumerate(keys):
        f = np.array([row[5:] for row in frames if row[4] == name]).sum(0)
        cols, miss, extra, radial, pairs, found, _, penalty = f
        print(name, "miss/extra", int(miss), int(extra), "penalized", penalty / pairs)
        for t, kind in enumerate((*KINDS, "all")):
            mask = k == t if t < 3 else np.ones(len(k), bool)
            for label, valid in (("common", common), ("own", np.isfinite(e[:, col]))):
                ok = valid & mask
                v = e[ok, col]
                stats = [v.mean(), v.std(), abs(v).mean()] if len(v) else [""] * 3
                by_geo = {
                    a: (abs(v[g[ok] == a]).sum(), (g[ok] == a).sum())
                    for a in np.unique(g[ok])
                }
                summary.append(
                    [
                        name,
                        label,
                        kind,
                        int(cols),
                        int(miss),
                        int(extra),
                        radial / max(1, cols - miss),
                        int(mask.sum()),
                        len(v),
                        len(v) / max(1, mask.sum()),
                        *stats,
                        *interval(by_geo),
                        penalty / pairs,
                    ]
                )
    write(
        out / "metrics.csv",
        "method set kind columns misses extras mean_radial_pm eligible n coverage signed_pm sd_pm mae_pm lo95 hi95 penalized_pm",
        summary,
    )
    contrasts = []
    for base in ("Atomap", "Atomap_fit"):
        if base not in keys:
            continue
        for col, key in enumerate(keys):
            if key == base:
                continue
            for t, kind in enumerate((*KINDS, "all")):
                mask = common & (k == t) if t < 3 else common
                if not mask.any():
                    continue
                delta_abs = abs(e[mask, col]) - abs(e[mask, keys.index(base)])
                blocks = g[mask]
                totals = {
                    a: (delta_abs[blocks == a].sum(), (blocks == a).sum())
                    for a in np.unique(blocks)
                }
                contrasts.append(
                    [
                        key,
                        base,
                        kind,
                        len(totals),
                        len(delta_abs),
                        delta_abs.mean(),
                        *interval(totals),
                    ]
                )
    if contrasts:
        write(
            out / "contrasts.csv",
            "method baseline kind geometries n delta_mae_pm lo95 hi95",
            contrasts,
        )
    for (gid, change, rep), series in paired.items():
        for d in sorted(series):
            a, b = series[d], series[0]
            shared = sorted(a.keys() & b.keys())
            diffs = np.array([a[j] - b[j] for j in shared]).reshape(-1, len(keys) + 1)
            for scope, valid in (
                ("common", np.isfinite(diffs).all(1)),
                ("own", np.isfinite(diffs[:, 0])),
            ):
                for i, key in enumerate(keys):
                    ok = valid & np.isfinite(diffs[:, i + 1])
                    if not ok.any():
                        responses.append(
                            [
                                gid,
                                change,
                                rep,
                                d,
                                key,
                                scope,
                                len(shared),
                                0,
                                "",
                                "",
                                "",
                            ]
                        )
                        continue
                    truth = diffs[ok, 0]
                    measured = diffs[ok, i + 1]
                    responses.append(
                        [
                            gid,
                            change,
                            rep,
                            d,
                            key,
                            scope,
                            len(shared),
                            int(ok.sum()),
                            truth.mean(),
                            measured.mean(),
                            abs(measured - truth).mean(),
                        ]
                    )
    if responses:
        write(
            out / "paired.csv",
            "geometry_id change replicate delta_pm method set eligible n truth_pm measured_pm mae_pm",
            responses,
        )
        curves = defaultdict(lambda: defaultdict(list))
        for (
            gid,
            change,
            rep,
            d,
            key,
            scope,
            eligible,
            n,
            truth,
            value,
            mae,
        ) in responses:
            if n:
                curves[change, d, key, scope][gid].append([truth, value, mae])
        table = []
        for ident, blocks in curves.items():
            arr = np.array([np.mean(block, axis=0) for block in blocks.values()])
            table.append(
                [
                    *ident,
                    len(arr),
                    *arr.mean(0),
                    arr[:, 1].std(),
                    *interval({i: (x, 1) for i, x in enumerate(arr[:, 1])}),
                ]
            )
        write(
            out / "curves.csv",
            "change delta_pm method set geometries truth_pm measured_pm mae_pm sd_pm lo95 hi95",
            table,
        )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("methods", nargs="+")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int)
    args = ap.parse_args()
    evaluate(
        args.folder,
        inputs(args.folder)[args.start : args.end],
        dict(v.split("=", 1) for v in args.methods),
        args.out,
    )
