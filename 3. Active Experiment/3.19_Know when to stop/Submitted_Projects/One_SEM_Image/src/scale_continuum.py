"""Enclose all constant detector weights, including endpoints, exact ties and narrow gaps."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import pairwise
from math import lcm
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, PAPER, dump, read_json, require, sha, table
from scale_continuum_bank import DEPOSIT
from scale_map import CELLS
from scale_slot_data import pairs
from scale_weight import BANK, SIDE, encode
from scale_weight_pick import OUT, check_bank
from scale_weight_score import heldout, weight_values

P = 1 << 37
D = 100 * (1 << 18)
BLOCK = CELLS // (SIDE * SIDE)
TARGET = PAPER / "study/scale-v1/continuum"
Row = dict[str, Any]


@dataclass(frozen=True)
class Envelope:
    """Sorted lower and upper thresholds for both possible switching directions."""

    fixed: int
    inc_sure: np.ndarray
    dec_sure: np.ndarray
    inc_maybe: np.ndarray
    dec_maybe: np.ndarray

    @classmethod
    def from_dispute(cls, fixed: int, values: np.ndarray) -> Envelope:
        """Partition disputed cells by the detector that alone reaches threshold."""
        require(
            values.dtype == np.float32
            and values.ndim == 2
            and values.shape[1] == 2
            and np.all((values >= 0) & (values <= 1))
            and 0 <= fixed <= SIDE * SIDE - len(values),
            "Wrong disputed probabilities",
        )
        x, y = values.T
        up = x < 0.5
        require(np.array_equal(up, y >= 0.5), "Non-disputed cells included")
        return cls(
            fixed,
            required(x[up], y[up], up=False),
            required(y[~up], x[~up], up=False),
            required(x[up], y[up], up=True),
            required(y[~up], x[~up], up=True),
        )

    def levels(self, share: np.ndarray, *, possible: bool) -> tuple[np.ndarray, np.ndarray]:
        """Counts for increases and decreases at specified integer shares of SE."""
        a, b = (self.inc_maybe, self.dec_maybe) if possible else (self.inc_sure, self.dec_sure)
        return a.searchsorted(share, side="right") + self.fixed, b.searchsorted(
            D - share, side="right"
        )


def required(low: np.ndarray, high: np.ndarray, *, up: bool) -> np.ndarray:
    """Get first grid share of the high detector reaching half intensity.

    Rounding both inputs up gives an optimistic threshold. Rounding both
    down gives a sufficient share. The largest product is below 2**62.
    The gap below 1/2 for binary32 is at least 2**-25.
    """
    rounding = np.ceil if up else np.floor
    a, b = (rounding(x.astype(np.float64) * P).astype(np.int64) for x in (low, high))
    require(
        D * P < 2**62 and np.all((a >= 0) & (a < P // 2) & (b >= P // 2) & (b <= P)),
        "Invalid crossing",
    )
    return np.sort(1 + ((P // 2 - a) * D - 1) // (b - a))


def ranges(edges: np.ndarray, rows: list[Envelope]) -> tuple[np.ndarray, ...]:
    """Get the outer counts on each closed interval, then at each exact endpoint."""
    require(
        edges.ndim == 1
        and edges.dtype == np.int64
        and edges[0] == 0
        and edges[-1] == D
        and np.all(np.diff(edges) > 0),
        "Partition must cover the entire unit interval",
    )
    a, b = np.stack([r.levels(edges, possible=False) for r in rows], axis=1)
    c, d = np.stack([r.levels(edges, possible=True) for r in rows], axis=1)
    return (
        (a[:, :-1] + b[:, 1:]) * BLOCK,
        (c[:, 1:] + d[:, :-1]) * BLOCK,
        (a + b) * BLOCK,
        (c + d) * BLOCK,
    )


def cohorts(rows: list[Row]) -> dict[str, list[int]]:
    """Include the six original panels and fixed-rule matched deletions."""
    series = read_json(DATA / "episodes.json")
    starter = {e["identifier"] for e in series if e["standard"]}
    matched = {e["identifier"] for pair in pairs(series) for e in pair}
    m = [i for i, r in enumerate(rows) if r["case"] in matched]
    groups = {
        "pairs": m,
        "match5": [i for i in m if rows[i]["voltage"] == 5000],
        "match20": [i for i in m if rows[i]["voltage"] == 20000],
        "starter": [i for i, r in enumerate(rows) if r["case"] in starter],
        "stress": [i for i, r in enumerate(rows) if r["case"] not in starter],
        "outside": [i for i, r in enumerate(rows) if r["sem"] != "Helios NanoLab"],
    }
    require(list(map(len, groups.values())) == [58, 29, 29, 12, 121, 97], "Test membership drift")
    for attr in ("specimen", "sem", "roi"):
        for key in sorted({rows[i][attr] for i in m}):
            groups[f"omit_{attr}:{key}"] = [i for i in m if rows[i][attr] != key]
    require(len(groups) == 24, "Missing omissions")
    return groups


def units(groups: dict[str, list[int]], rows: list[Row]) -> np.ndarray:
    """Return exact per-case integer weights for means over fields in each panel."""
    matrix = np.zeros((len(groups), len(rows)), dtype=np.int64)
    for i, (name, indices) in enumerate(groups.items()):
        selected = [rows[j] for j in indices]
        weights = weight_values(selected, paired=name == "pairs" or name.startswith("omit_"))
        base = lcm(*(w.denominator for w in weights))
        require(CELLS * base * 200000 < 2**62 and sum(weights) == 1, "Unsafe aggregation scale")
        matrix[i, indices] = [int(w * base) for w in weights]
        require(
            matrix[i].sum() == base and np.count_nonzero(matrix[i]) == len(indices),
            "Lost field weights",
        )
    return matrix


def targets(errors: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return raw misses, equal-field miss units and equal-field absolute-error pixels."""
    bad = (errors * 20 > CELLS).astype(np.int64)
    return np.stack([(weights > 0).astype(np.int64) @ bad, weights @ bad, weights @ errors])


def refine(
    envelopes: list[Envelope], truth: np.ndarray, weights: np.ndarray, anchors: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cover the continuum, splitting only leaves that can improve an extremum.

    An endpoint is counted as a witness with its worst-case error. Stopping
    on a unit interval does not treat the inner count range as attainable.
    """
    edges = np.arange(101, dtype=np.int64) * (D // 100)
    steps = 0
    while True:
        lo, hi, p, q = ranges(edges, envelopes)
        if not steps:
            require(np.all((p <= anchors) & (anchors <= q)), "Archived masks outside bounds")
        dist = np.maximum(0, np.maximum(lo - truth, truth - hi))
        low = targets(dist, weights)
        upper = targets(np.maximum(abs(p - truth), abs(q - truth)), weights)
        diff = upper.min(axis=2, keepdims=True) - low
        more = (
            (diff[0] > 0)
            | (diff[1] > 0)
            | (diff[2] * 200000 > CELLS * weights.sum(axis=1, keepdims=True))
        )
        split = more.any(axis=0) & (np.diff(edges) > 1)
        if not split.any():
            return edges, low, upper
        middle = ((edges[1:] + edges[:-1]) // 2)[split]
        edges = np.sort(np.r_[edges, middle])
        steps += 1
        require(steps <= 18 and len(edges) < 50000, "Excessive subdivision")


def report(
    rows: list[Row],
    groups: dict[str, list[int]],
    weights: np.ndarray,
    edges: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> list[Row]:
    """Summarise extremal enclosures beside the untouched three-action rules."""
    errors = np.asarray(
        [
            [r["distances"][r["options"][rule]] for r in rows]
            for rule in ("three_voltage", "three_setting")
        ]
    ).T
    achieved = targets(errors, weights)
    out = []
    for i, (name, indices) in enumerate(groups.items()):
        total = int(weights[i].sum())
        rec: Row = {"group": name, "n": len(indices), "units": total}
        for j, key in enumerate(("miss", "field_miss", "mae")):
            scale = 100 / (total * CELLS) if j == 2 else 1
            left = int(lower[j, i].min())
            upper_values = upper[j, i]
            witness = int(np.argmin(upper_values))
            right = int(upper_values[witness])
            require(0 <= left <= right, "Invalid enclosure")
            rec.update(
                {
                    key + "_lo": left * scale,
                    key + "_hi": right * scale,
                    key + "_witness_num": int(edges[witness]),
                    key + "_weight": float(edges[witness]) / D,
                    key + "_voltage": int(achieved[j, i, 0]) * scale,
                    key + "_setting": int(achieved[j, i, 1]) * scale,
                }
            )
        out.append(rec)
    return out


def load(root: Path) -> tuple[list[Row], list[Envelope]]:
    """Check all deposited disputed probabilities against the original decisions."""
    rows = heldout(BANK, OUT)
    _, codes = check_bank(BANK)
    envelopes = []
    with np.load(root / "dispute.npz", allow_pickle=False) as data:
        require(set(data.files) == {r["case"] for r in rows}, "Missing observation")
        for r in rows:
            a = codes[r["index"]]
            dispute = (a != 101) & (a != 0)
            probs = data[r["case"]]
            require(len(probs) == int(dispute.sum()), "Incorrect disagreement count")
            if len(probs):
                b, s = probs.T
                require(
                    np.array_equal(encode(b[None, :], s[None, :])[0], a[dispute]),
                    "Disputed evidence cannot reproduce previous masks",
                )
            envelopes.append(Envelope.from_dispute(int((a == 101).sum()), probs))
    return rows, envelopes


def run(root: Path, out: Path) -> None:
    """Export a checkable cover, its exact integer bounds and each witness share."""
    require(not out.exists(), "Choose a fresh output directory")
    rows, envelopes = load(root)
    groups = cohorts(rows)
    scales = units(groups, rows)
    truth = np.array([r["target"] for r in rows], dtype=np.int64)[:, None]
    anchors = np.array([r["values"] for r in rows], dtype=np.int64)
    edges, low, high = refine(envelopes, truth, scales, anchors)
    bounds = report(rows, groups, scales, edges, low, high)
    out.mkdir(parents=True)
    table(out / "bounds.csv", bounds)
    table(
        out / "partition.csv",
        [{"start": int(a), "stop": int(b)} for a, b in pairwise(edges)],
    )
    for name, value, points in (("lower", low, edges[:-1]), ("witnesses", high, edges)):
        table(
            out / f"{name}.csv",
            [
                {
                    "group": group,
                    "numerator": int(x),
                    "miss": int(value[0, i, j]),
                    "field_miss": int(value[1, i, j]),
                    "weighted_error_pixels": int(value[2, i, j]),
                }
                for i, group in enumerate(groups)
                for j, x in enumerate(points)
            ],
        )
    summary = {
        "input": sha(root / "sealed.json"),
        "choices": sha(OUT / "sealed.json"),
        "denominator": D,
        "scale": P,
        "intervals": len(edges) - 1,
        "groups": len(groups),
        "exact": sum(
            r["miss_lo"] == r["miss_hi"] and r["field_miss_lo"] == r["field_miss_hi"]
            for r in bounds
        ),
        "widest_pp": max(r["mae_hi"] - r["mae_lo"] for r in bounds),
        "outputs": {f.name: sha(f) for f in out.glob("*.csv")},
    }
    dump(out / "manifest.json", summary)
    print(
        f"Exact miss counts in {summary['exact']} of {summary['groups']} groups. "
        f"Widest error interval {summary['widest_pp']:.6f} pp."
    )
    for r in bounds[:6]:
        print(
            r["group"],
            r["miss_lo"],
            r["miss_hi"],
            r["field_miss_lo"],
            r["field_miss_hi"],
            r["mae_lo"],
            r["mae_hi"],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=DEPOSIT)
    cli.add_argument("--out", type=Path, default=TARGET)
    args = cli.parse_args()
    run(args.root, args.out)
