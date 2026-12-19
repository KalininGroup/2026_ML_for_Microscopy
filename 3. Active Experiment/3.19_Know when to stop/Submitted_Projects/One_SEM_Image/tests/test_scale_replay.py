"""Check the compact replay without access to any real probability or target array."""

from __future__ import annotations

import hashlib
import itertools
from decimal import Decimal
from statistics import fmean
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
import scale_replay as runner
import scale_score as scorer
from common import SAMPLES, VIEWS, dump, read_json, sha
from controller import HIGH, LOW, SE
from scale_map import BASE, CELLS, CONFIG, FINE, SEEDS, Surface, map_name

if TYPE_CHECKING:
    from pathlib import Path

    from decision import Policy
    from scale_map import MapBank

Row = dict[str, Any]


class _Frames:
    """Remember the chronological sequence to check for access to future images."""

    def __init__(self) -> None:
        """Start with an empty list of recorded requests."""
        self.access: list[str] = []

    def __call__(self, roi: str, view: str) -> np.ndarray:
        """Record a request and return the corresponding synthetic image."""
        self.access.append(view)
        return np.full((1024, 1024), 10 * int(roi[-1]) + VIEWS.index(view), dtype=np.uint8)


class _Bank:
    """Generate an exactly known rank difference in the two same-image masses."""

    def get(self, image: np.ndarray, train: int, side: int, tile: int = 0) -> Surface:
        """Supply the prediction associated with this image and scale."""
        assert tile in (0, 256, 512)
        i, v = divmod(int(image[0, 0]), 10)
        value = np.full((3, side, side), 0.125, dtype=np.float32)
        h = side // 4 + i * side // 32 * (train == FINE) + v * side // 16
        value[:, :h] = 0.875
        return Surface.from_outputs(value, side)


class _Gate:
    def decide(self, summaries: Row, prices: Row, credit: float) -> Row:
        """Return a controlled decision based on the detector history."""
        assert set(summaries) == {LOW}
        assert set(prices) == set(VIEWS)
        assert credit == 0
        return {"risk_pp": 1.0}


def _region(i: int, j: int, *, standard: bool = True) -> Row:
    """Supply four artificial, aligned views with a detector and a dwelling time."""
    kind = "Overview" if i // 2 == 0 else "Detail"
    name = f"{SAMPLES[j]}_{kind}_{i}"
    return {
        "specimen": SAMPLES[j],
        "identifier": name + "_one",
        "roi": name,
        "sem": "model",
        "voltage": 10000,
        "standard": standard,
        "crop_yxhw": [0, 0, 1024, 1024],
        "views": {
            v: {
                "dwell_s": (10 if v.endswith("high") else 0.3 + i % 2 * 0.2) / 1e6,
                "file_id": j * 100 + 4 * i + k,
            }
            for k, v in enumerate(VIEWS)
        },
    }


@pytest.mark.parametrize(("standard", "crossed"), [(True, True), (True, False), (False, False)])
def test_costed_decisions(tmp_path: Path, *, standard: bool, crossed: bool) -> None:
    """Check all roles, membership of the revealed set and pixel-count conservation."""
    folder = tmp_path / "decisions"
    log = runner.Records(folder)
    frames = _Frames()
    panel = [_region(i, 0, standard=standard) for i in range(4)]
    bank = cast("MapBank", _Bank())
    rule = cast("Policy", _Gate())
    priorities = runner.batch(log, panel, frames, bank, rule)
    assert frames.access[:4] == [LOW] * 4
    assert set(frames.access) == {LOW, HIGH}
    assert [r["net"] for r in priorities] == [0, 3.125, 6.25, 9.375]
    key = "buy2_net" if standard else "half_net"
    assert [r["requested"] for r in log.rows if r["policy"] == key] == [
        [LOW],
        [LOW],
        [LOW, HIGH],
        [LOW, HIGH],
    ]
    frames.access.clear()
    runner.report_fixed(log, panel[0], frames, bank, crossed=crossed)
    assert frames.access == [LOW, LOW, SE, LOW, HIGH]
    initial = [r for r in log.rows if r["case"] == panel[0]["identifier"]]
    expected = scorer.labels(standard=standard, crossed=crossed)
    assert len(initial) == len(expected)
    assert {(x["policy"], x["seed"]) for x in initial} == expected
    ref = np.zeros((1024, 1024), dtype=bool)
    ref[:320] = True
    for report in initial:
        scorer.score_one(folder, report, panel[0], ref)
    index = {x["policy"]: x for x in initial if x["seed"] == 0}
    assert index["low_256"]["miss"]
    assert index["low_256"]["error_pp"] == 6.25
    assert index["long_256"]["iou"] == 1
    assert index["mean_256"]["iou"] is None
    assert index["mean_256"]["prediction_fraction"] == 0.3125
    assert index["locate_256"]["prediction_fraction"] == index["locate_512"]["prediction_fraction"]
    assert index["count_256"]["prediction_fraction"] == 0.3125
    assert index["low_256"]["cost_proxy"] == index["count_256"]["cost_proxy"]
    assert index["both_256"]["cost_proxy"] == pytest.approx(0.6 * CELLS)
    assert index["long_256"]["cost_proxy"] == pytest.approx(10.3 * CELLS)
    assert index["both_256"]["simultaneous_us"] == pytest.approx(0.3)
    bad = {**index["long_256"], "cost_proxy": 10 * CELLS}
    with pytest.raises(ValueError, match="Charge"):
        scorer.score_one(folder, bad, panel[0], ref)
    with pytest.raises(ValueError, match="Missing short"):
        scorer.score_one(folder, {**index["both_256"], "requested": [LOW]}, panel[0], ref)
    scorer.load_mask.cache_clear()
    digest = index["low_256"]["mask"]
    (folder / "masks" / (digest + ".bin")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Damaged"):
        scorer.score_one(folder, index["low_256"], panel[0], ref)


def test_wrong_stop_is_strictly_over_five(tmp_path: Path) -> None:
    """The five-point boundary is included even at complete coverage."""
    e = _region(0, 0)
    replay = runner.Replay(e, _Frames())
    replay.request(LOW)
    rec = runner.Records(tmp_path)
    for p in (0.05, 0.050001):
        rec.store(e, replay, "mean_256", None, fraction=p)
        scorer.score_one(tmp_path, rec.rows[-1], e, np.zeros((1024, 1024), dtype=bool))
    assert [r["miss"] for r in rec.rows] == [False, True]


def test_exact_placement() -> None:
    """Counterexample with asymmetric prices and two distinct field kinds."""
    prices = [Decimal(x) for x in ["0.3", "0.1", "0.2", "0.2"]]
    kinds = ["o", "o", "d", "d"]
    assert scorer.allocations(prices, kinds, {0, 1}, same_kind=False) == [(0, 1), (2, 3)]
    assert scorer.allocations(prices, kinds, {0, 1}, same_kind=True) == [(0, 1)]
    with pytest.raises(ValueError, match="placement"):
        scorer.allocations(prices, kinds, {8}, same_kind=False)


def test_exact_joint_distribution() -> None:
    """Check the true 216 outcomes independently of the fold factorisation."""
    groups = [[_region(i, j) for i in range(4)] for j in range(3)]
    rows = []
    priorities = {}
    for j, g in enumerate(groups):
        for i, e in enumerate(g):
            ident = e["identifier"]
            priorities[ident] = {"roi": e["roi"], **{cue: float(i) for cue in CONFIG["ranking"]}}
            for name in (
                "low_256",
                "long_256",
                *[f"buy{k}_{cue}" for k in range(5) for cue in CONFIG["ranking"]],
            ):
                buy = name == "long_256" or (name.startswith("buy") and i >= 4 - int(name[3]))
                value = (j + 1) * ((i + 1) if buy else (4 - i))
                rows.append(
                    {
                        "case": ident,
                        "policy": name,
                        "seed": 0,
                        "mask": str(value),
                        "requested": [LOW, HIGH] if buy else [LOW],
                        "cost_proxy": CELLS * (0.5 + 10 * buy),
                        "prediction_fraction": value / 20,
                        "priority": float(i),
                        "cutoff_tie": False,
                        "error_pp": float(value),
                        "miss": value > 5,
                        "iou": 0.5,
                    }
                )
    _, result = scorer.compare(rows, groups, priorities, standard=True)
    test = [r for r in result if r["k"] == 2]
    all_subsets = list(itertools.combinations(range(4), 2))
    scores = [
        fmean(
            (j + 1) * (i + 1 if i in plan[j] else 4 - i)
            for i, j in itertools.product(range(4), range(3))
        )
        for plan in itertools.product(all_subsets, repeat=3)
    ]
    for r in test:
        if r["rule"] == "uniform":
            assert r["placements"] == len(scores) == 216
            assert r["as_good"] == 216
            assert r["uniform_pp"] == fmean(scores)
            assert r["mae_pp"] == max(scores)
            assert r["min_pp"] == min(scores)
        else:
            assert r["placements"] == 1
            assert r["gain_pp"] == 0
    rows[-1]["mask"] = "untied"
    with pytest.raises(ValueError, match="rank"):
        scorer.compare(rows, groups, priorities, standard=True)


@pytest.mark.parametrize(
    ("x", "y", "bad", "overlap", "pass_area", "pass_mask"),
    [
        (3, 3, 0, 0.7, True, True),
        (2, 3, 1, 0.9, False, False),
        (2, 3, 0, 0.69, True, False),
        (4, 3, 0, 0.75, False, False),
    ],
)
def test_locked_rule(
    x: float, y: float, bad: int, overlap: float, *, pass_area: bool, pass_mask: bool
) -> None:
    """Require the area comparison and check whether overlap also survives."""
    stats = [
        {
            "policy": name,
            "specimen": "macro",
            "seed": 0,
            "mae_pp": y,
            "wrong": 0,
            "iou": 0.7,
            "accepted": 12,
        }
        for name in ("both_256", "low_256", "locate_256", "locate_512")
    ]
    stats.append(
        {
            "policy": "low_512",
            "specimen": "macro",
            "seed": 0,
            "mae_pp": x,
            "wrong": bad,
            "iou": overlap,
            "accepted": 12,
        }
    )
    rules = [
        {
            "rule": "uniform",
            "cue": c,
            "k": 2,
            "mae_pp": 2,
            "uniform_pp": 3,
            "wrong": 1,
            "uniform_wrong": 1,
        }
        for c in CONFIG["ranking"]
    ]
    result = scorer.verdict(stats, rules)
    assert result["area_substitution"] is pass_area
    assert result["mask_substitution"] is pass_mask
    assert not result["net_beats_placement_controls"]
    rules[0]["mae_pp"] = 1.0
    assert scorer.verdict(stats, rules)["net_beats_placement_controls"]


def _synthetic_bank(path: Path, episodes: list[Row]) -> None:
    """Create metadata only with no microscopy data or network weights."""
    folds = CONFIG["folds"] + CONFIG["calibration_folds"]
    fits = [
        {
            "train": f,
            "side": t,
            "seed": k,
            "images": len(f) * 16,
            "checkpoint_sha256": f"{f}-{t}-{k}",
            "schedule_sha256": f"{f}-{k}",
        }
        for f in folds
        for t in (CONFIG["train_sides"] if len(f) == 2 else [BASE])
        for k in SEEDS
    ]
    job = {
        "design": sha(runner.PAPER / "configs/scale-v1.json"),
        "reader": sha(runner.PAPER / "src/scale_map.py"),
        "script": sha(runner.PAPER / "src/scale_predict.py"),
        "starter_only": True,
        "training": fits,
    }
    dump(path / "request.json", job)
    outputs = {"request.json": sha(path / "request.json")}
    total = 0
    for f in folds:
        entries: dict[str, Row] = {}
        for e in episodes:
            if e["specimen"] in runner.samples(f):
                continue
            for v in VIEWS if len(f) == 1 else (LOW, HIGH, SE):
                for t in [BASE] if len(f) == 1 else CONFIG["train_sides"]:
                    image = hashlib.sha256((e["identifier"] + v).encode()).hexdigest()
                    entries[map_name(image, t, t, 0)] = {
                        "image": image,
                        "case": e["identifier"],
                        "fold": f,
                        "grid": t,
                        "train": t,
                        "tile": 0,
                        "view": v,
                        "starter": True,
                        "specimen": e["specimen"],
                        "file_id": e["views"][v]["file_id"],
                    }
        total += len(entries)
        (path / f).mkdir()
        dump(
            path / f / "index.json",
            {
                "request": outputs["request.json"],
                "fold": f,
                "count": len(entries),
                "entries": entries,
            },
        )
        outputs[f + "/index.json"] = sha(path / f / "index.json")
    dump(path / "complete.json", {"outputs": outputs, "count": total})


def test_linked_inputs(tmp_path: Path) -> None:
    """Reject missing arms and specimen overlap, even if the files have the right names."""
    episodes = [_region(i, j) for i, j in itertools.product(range(4), range(3))]
    _synthetic_bank(tmp_path, episodes)
    runner.verify_bank(tmp_path, episodes, standard=True, crossed=False)
    with pytest.raises(ValueError, match="Incomplete response"):
        runner.verify_bank(tmp_path, episodes, standard=True, crossed=True)
    path = tmp_path / "01/index.json"
    index = read_json(path)
    next(iter(index["entries"].values()))["specimen"] = SAMPLES[0]
    dump(path, index)
    with pytest.raises(ValueError, match=r"01/index\.json"):
        runner.verify_bank(tmp_path, episodes, standard=True, crossed=False)
    document = read_json(tmp_path / "complete.json")
    document["outputs"]["01/index.json"] = sha(path)
    dump(tmp_path / "complete.json", document)
    with pytest.raises(ValueError, match="training overlap"):
        runner.verify_bank(tmp_path, episodes, standard=True, crossed=False)


@pytest.mark.parametrize("filename", ["priorities.csv", "calibration.json", "reports.json"])
def test_changed_run_cannot_reuse_score_record(tmp_path: Path, filename: str) -> None:
    """Reject altered inputs before looking up masks or calculating any metrics."""
    rows = [
        {"policy": "both_256", "mask": "a", "prediction_fraction": 0.3},
        {"policy": "both_512", "mask": "b", "prediction_fraction": 0.4},
    ]
    dump(tmp_path / "reports.json", rows)
    dump(tmp_path / "calibration.json", {"gain": 1})
    (tmp_path / "priorities.csv").write_text("risk\n3.5\n", encoding="utf-8")
    outputs = {x.name: sha(x) for x in tmp_path.iterdir()}
    dump(tmp_path / "sealed.json", {"outputs": outputs, "cohort": "starter"})
    if filename == "reports.json":
        rows[0]["policy"], rows[1]["policy"] = rows[1]["policy"], rows[0]["policy"]
        dump(tmp_path / filename, rows)
    elif filename == "priorities.csv":
        (tmp_path / filename).write_text("risk\n1.5\n", encoding="utf-8")
    else:
        dump(tmp_path / filename, {"gain": 2})
    with pytest.raises(ValueError, match=filename):
        scorer.score(tmp_path, tmp_path / "output")
    assert not (tmp_path / "output").exists()
