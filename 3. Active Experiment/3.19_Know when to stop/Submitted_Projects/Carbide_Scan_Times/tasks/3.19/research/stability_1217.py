"""One low BSE image. Recompute the retrospective 12-region comparison, no model fitting."""
import csv
import json
from pathlib import Path
from statistics import mean, variance

SOURCE = Path(__file__).resolve().parents[1] / "solutions" / "frane"


def predict(controls, rows):
    # Regularize inverse variance with the other specimens' typical zoom variation.
    floor = mean(variance(scales) for case in controls for _, scales in case) + 1e-10
    weights = [1 / (floor + variance(scales)) for _, scales in rows]
    return sum(value * w for (value, _), w in zip(rows, weights)) / sum(weights)


def replay():
    raw = []
    for i in range(2):
        raw.extend(json.loads((SOURCE / "out" / f"res_gpu{i}.json").read_text()))
    with (SOURCE / "selection.csv").open() as f:
        costs = {r["roi"]: float(r["dwell_s"]) * 1024**2 for r in csv.DictReader(f)
                 if r["view"] == "bse_low"}
    specimens = sorted({r["specimen"] for r in raw})
    assert len(specimens) == 3

    def fold(train, held):
        assert held not in train
        regions = sorted({r["roi"] for r in raw if r["specimen"] == held})
        assert len(regions) == 4
        for roi in regions:
            group = [r for r in raw if r["specimen"] == held and r["roi"] == roi
                     and r["view"] == "bse_low" and set(r["train"]) == set(train)]
            assert len(group) == len({(r["arch"], r["seed"]) for r in group}) == 4
            assert len({r["true"] for r in group}) == 1
            yield roi, [(r["hard"], r["hard_scales"]) for r in group], group[0]["true"]

    cases = []
    for held in specimens:
        a, b = [s for s in specimens if s != held]
        controls = [x for _, x, _ in [*fold([a], b), *fold([b], a)]]
        for roi, rows, truth in fold([a, b], held):
            old = mean(v for v, _ in rows)
            new = predict(controls, rows)
            cases.append((held, roi, costs[roi], abs(old - truth) * 100, abs(new - truth) * 100))
    assert len(cases) == 12
    for name, pos in [("mean", 3), ("stability", 4)]:
        print(name, "MAE (pp)", mean(c[pos] for c in cases), "wrong", sum(c[pos] > 5 for c in cases),
              "cost (M)", mean(c[2] for c in cases))
        print({s: mean(c[pos] for c in cases if c[0] == s) for s in specimens})
    return cases


if __name__ == "__main__":
    replay()
