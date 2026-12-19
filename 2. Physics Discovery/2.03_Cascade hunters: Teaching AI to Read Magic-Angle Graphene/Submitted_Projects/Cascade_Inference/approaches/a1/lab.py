"""Training-only utilities. Neither the method nor the canonical runner imports this."""
import json
import os
from pathlib import Path
from time import perf_counter

from cascade_hunters.baseline import Baseline
import numpy as np

from . import method as m

OUT = Path(os.environ["A1_OUTPUT"])
ARMS = ("official", "interior", "nominal", "offset", "scale", "affine",
        "reg1", "reg2", "reg3", "curve", "bias", "tip", "joint")


def save(name, data):
    with (OUT / name).open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False,
                  default=lambda x: x.tolist())
        f.write("\n")


def config(name):
    if name in ("official", "interior"):
        return None
    cfg = json.loads(Path(f"configs/a1/{name}.json").read_text())
    assert cfg["seed"] == 31 and cfg["params"]["fixed"] == m.FIXED
    return cfg["params"]


def energy(cfg):
    return bool(cfg and set(cfg["free"]).intersection(m.AXES[3:]))


def libraries(arms):
    banks, build = {}, {}
    for mode in dict.fromkeys("official" if config(a) is None else str(energy(config(a)))
                              for a in arms):
        start = perf_counter()
        banks[mode] = Baseline() if mode == "official" else m.Library(mode == "True")
        build[mode] = perf_counter() - start
    return banks, build


def run(banks, arm, sample):
    cfg = config(arm)
    mode = "official" if cfg is None else str(energy(cfg))
    bank = banks[mode]
    start = perf_counter()
    if cfg is None:
        gate, x = sample["gate"], sample["didv"]
        if arm == "interior":
            keep = abs(gate) <= 30
            gate, x = gate[keep], x[:, keep]
        p = bank.predict(x, gate)
        result = None
        prediction = {k: float(p[k]) for k in m.FIELDS}
    else:
        result = m.register(bank, sample, cfg)
        prediction = result.prediction
    return prediction, result, mode, perf_counter() - start


def training_samples(start, stop):
    from src.synthetic import training

    for i in range(start, stop):
        sample, label = training(i)
        assert sample["didv"].shape == (len(sample["bias"]), len(sample["gate"]))
        assert sample["didv"].shape == sample["current"].shape
        for v in sample.values():
            m.readonly(v)
        yield sample, label


def pilot():
    banks, build = libraries(ARMS)
    samples = [s for s, _ in training_samples(0, 12)]
    trials, errors = {}, []
    for arm in ARMS:
        times, results = [], []
        for sample in samples:
            p, result, mode, elapsed = run(banks, arm, sample)
            times.append(elapsed)
            results.append(p)
            if result:
                problem = m.Match(banks[mode], sample, energy(config(arm)))
                direct = problem.direct(result.eta[:, None])[:, 0]
                errors.append(float(np.max(abs(direct - result.raw))))
                np.testing.assert_allclose(direct, result.raw, rtol=0, atol=3e-13)
        if arm in ("affine", "joint"):
            assert results[::-1] == [run(banks, arm, s)[0] for s in samples[::-1]]
        average = float(np.mean(times))
        trials[arm] = dict(build=build[mode], total=sum(times), mean=average, max=max(times),
                           projected60=build[mode] + 60*average,
                           projected240=build[mode] + 240*average)
        print(arm, trials[arm], flush=True)
        save(arm + ".json", trials[arm])
    save("pilot.json", dict(timing=trials, max_pearson_error=max(errors),
                            comparisons=len(errors) * 86, n=12, reverse=["affine", "joint"]))
    print("max Pearson difference", max(errors))


if __name__ == "__main__":
    pilot()
