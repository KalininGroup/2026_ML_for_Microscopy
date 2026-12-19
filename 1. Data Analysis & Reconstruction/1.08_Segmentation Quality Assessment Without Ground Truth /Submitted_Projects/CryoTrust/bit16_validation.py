"""Nuh Enes's blind 16-bit diagnostics for the Dataset 3 retrospective split.

Use extracted TIFFs and split.csv from a verified grouped snapshot. No answer
key is needed. The four method names and CSV columns match nuh/ranking c3c2024.
"""
import argparse
from pathlib import Path

import numpy as np

import quality
import research_ranking as rr
import viewer_data as vd
from experiments import write_csv
from grouped_validation import validate_split

TOL = vd.ATOL
METHODS = ["contrast", "boundary_blend", "chelsea_50_40_10", "combined"]


def rank_method(scores):
    """Return display ranks (A-D breaks exact ties), raw/relative gaps and a tie flag."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (4,) or not np.isfinite(scores).all():
        raise ValueError("Expected four finite scores in A-D order")
    order = sorted(range(4), key=lambda i: -scores[i])
    ordered = scores[order]
    tied = vd.leader_count(ordered, TOL) > 1
    span = ordered[0] - ordered[-1]
    gap = ordered[0] - ordered[1]
    ranks = {i: n for n, i in enumerate(order, 1)}
    return ranks, gap, (gap / span if span > TOL else 0.), bool(tied)


def score_image(root, item, bits):
    image, masks = vd.load_case(root, item)
    if image.dtype.kind != "u" or image.itemsize * 8 != bits:
        raise ValueError(f"{item['image_id']} · TIFF bit depth differs from split")
    slots = vd.SLOTS
    fresh, _ = quality.rank_masks(image, [masks[s] for s in slots])
    by_slot = {r["label"]: r for r in fresh}
    b, main = rr.score_case(image, masks, fresh)
    vacuum = vd.vacuum_statistics(image, masks)
    sd = np.array([vacuum[s]["sd"] for s in slots])
    peer = np.array([by_slot[s]["peer"] for s in slots])
    v, p = -rr.scale(sd), rr.scale(peer)
    if not np.allclose(.5 * b + .4 * v + .1 * p, main, atol=TOL, rtol=0):
        raise ValueError(f"{item['image_id']} · 50/40/10 component mismatch")
    return dict(
        bits=bits,
        contrast=[by_slot[s]["contrast"] for s in slots],
        boundary_blend=list(b), chelsea_50_40_10=list(main),
        combined=[by_slot[s]["score"] for s in slots],
        b=list(b), v=list(v), p=list(p), sd=list(sd))


def run(root, split_csv, out_csv, gaps_csv=None):
    outputs = [out_csv] if gaps_csv is None else [out_csv, gaps_csv]
    if len({path.resolve() for path in outputs}) != len(outputs):
        raise ValueError("Choose separate paths for detail and gap tables")
    for path in outputs:
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)

    index = vd.manifest(root)
    split = vd.unique_rows(split_csv)
    if split.keys() != index.keys():
        raise ValueError("Split must cover the full dataset manifest")
    depths = {i: int(r.get("bits", "0")) for i, r in split.items()}
    validate_split(split, depths)

    scored, rows, gaps = {}, [], []
    ids16 = []
    for ident, row in sorted(split.items()):
        if row["split"] != "validation":
            continue
        s = score_image(root, index[ident], depths[ident])
        scored[ident] = s
        if s["bits"] == 16:
            ids16.append(ident)
        for m in METHODS:
            ranks, gap, gap_rel, tied = rank_method(s[m])
            gaps.append(dict(image_id=ident, bits=s["bits"], method=m, gap=gap,
                             gap_rel=gap_rel, tied_first=tied))
            if s["bits"] != 16:
                continue
            for k, label in enumerate(vd.SLOTS):
                rows.append(dict(
                    image_id=ident, bits=s["bits"], method=m, label=label,
                    score=s[m][k], rank=ranks[k], gap=gap, gap_rel=gap_rel, tied_first=tied,
                    boundary_scaled=s["b"][k], vacuum_scaled=s["v"][k], peer_scaled=s["p"][k],
                    boundary_pts=.5 * s["b"][k], vacuum_pts=.4 * s["v"][k], peer_pts=.1 * s["p"][k],
                    vacuum_sd=s["sd"][k]))
    write_csv(out_csv, rows)
    if gaps_csv is not None:
        write_csv(gaps_csv, gaps)
    return ids16, scored


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("develop_dir", type=Path, nargs="?", help="Legacy argument for this checkout")
    ap.add_argument("dataset_root", type=Path)
    ap.add_argument("split_csv", type=Path)
    ap.add_argument("out_csv", type=Path)
    ap.add_argument("--gaps_csv", "--gaps-csv", type=Path)
    a = ap.parse_args(argv)
    if a.develop_dir is not None and a.develop_dir.resolve() != Path(__file__).resolve().parent:
        ap.error("Run the script in the desired checkout or omit develop_dir")
    return run(a.dataset_root, a.split_csv, a.out_csv, a.gaps_csv)


if __name__ == "__main__":
    main()
