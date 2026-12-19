"""Generate the offline demo from simulator readings, model predictions and saved actions."""

from pathlib import Path
import base64
import csv
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import same_reading as matched
import agent_microscope as agent
from voltage_shift import shift, OFFSETS_MV
from transfer import DriftGuard
from novelty import run_checked, check_shape

CASES = ("patch", "one-off", "tip")
# First eligible random site, first random miss, first random delay > 15, first spread site.
SEEDS = (32400, 32407, 32408, 31400)


def compact(curve):
    return np.round(curve * 1e12, 3).tolist()


def unit_image(img):
    lo, hi = np.percentile(img, [1, 99])
    return (
        np.round(255 * np.clip((img - lo) / (hi - lo), 0, 1))
        .astype(int)
        .flatten()
        .tolist()
    )


def scenarios(seed):
    image, spectra, v, _ = matched.data()
    strategy = "spread" if seed < 32400 else "random"
    target = matched.setup(seed, strategy)
    band = (v >= 1) & (v <= 1.25)

    def prop(curve):
        return float(np.log10(max(curve[band].mean(), 1.0e-13)))

    def make(cause):
        return matched.Trial(image, spectra, v, seed, cause, target)

    result = {}
    prefix = None
    for cause in CASES:
        traces = {}
        for mode in ("local", "adaptive"):
            twin = make(cause)
            guard = DriftGuard() if mode == "adaptive" else None
            run = run_checked(twin, prop, strategy, seed=seed, guard=guard)
            assert np.array_equal(run.measured[10], target)
            if prefix is None:
                prefix = twin.traces[:11]
            np.testing.assert_array_equal(twin.traces[:11], prefix)
            traces[mode] = dict(
                sites=run.measured.tolist(),
                roles=run.roles,
                decision=run.decisions,
                currents=np.round(10**run.values * 1e12, 3).tolist(),
                error=round(float(run.rmse / np.std(run.truth)), 3),
                prediction=np.rint((run.prediction + 12) * 100).astype(int).tolist(),
                stop=guard.alarm if guard else None,
            )
        # Manual mode fixes one jitter draw per possible extra probe. This lets users
        # compare different test orders fairly without changing an observation.
        r, c = map(int, target)
        manual = make(cause)
        extra = [
            (r, c),
            (r, c - 1 if c > 5 else c + 1),
            (r, c + 1 if 5 < c < 44 else (c + 2 if c == 5 else c - 2)),
        ]
        extra.extend(run.measured[i] for i in guard.references)
        seq = [*run.measured[:11], *extra]
        curves = [manual.measure(*site) for site in seq]
        np.testing.assert_array_equal(curves[:11], prefix)
        result[cause] = dict(
            traces=traces,
            sites=np.array(seq).tolist(),
            refs=[int(x) for x in guard.references],
            currents=[round(1.0e12 * float(c[band].mean()), 3) for c in curves],
            curves=[compact(c) for c in curves],
            truth=np.rint((run.truth + 12) * 100).astype(int).tolist(),
        )
    return result


def agent_story(number):
    scan = agent.Scan(number)
    return dict(
        sites=scan.state["sites"],
        steps=scan.state["calls"],
        curves=[compact(c) for c in scan.curves],
        shapes=[check_shape(c) for c in scan.curves],
        kinds=[kind for _, _, kind in scan.twin.log],
        onset=scan.onset,
        labels=[scan.label(k) for k in range(len(scan.curves))],
        claimed=scan.state["weak_from"],
        currents=[round(1.0e12 * 10**v, 3) for v in scan.values],
    )


def worlds():
    with (ROOT / "results" / "gain-review.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["case"] == "step30"]
    assert len(rows) == 100
    worlds = {}
    for key, prefix in (("sample", "sample_"), ("tip", "")):
        a, b = [
            np.array([float(r[prefix + c]) for r in rows])
            for c in ("original", "alternate")
        ]
        worlds[key] = dict(
            errors=[float(a.mean()), float(b.mean())],
            better=int((b < a).sum()),
            worse=int((b > a).sum()),
        )
    return worlds


def offsets():
    """Use one fixed site to illustrate the transformation, all runs to score it."""
    _, spectra, v, _ = matched.data()
    curve = spectra[31, 20]
    with (ROOT / "results" / "voltage-shift.csv").open() as f:
        rows = list(csv.DictReader(f))
    data = {}
    for mv in OFFSETS_MV:
        group = [r for r in rows if int(r["offset_mv"]) == mv]
        assert len(group) == 100
        assert all(
            not r["warning"] or int(r["warning"]) >= int(r["onset"]) for r in group
        )
        data[mv] = dict(
            trace=compact(shift(v, curve, mv / 1000)),
            warnings=sum(bool(r["warning"]) for r in group),
            stops=sum(bool(r["stop"]) for r in group),
            retained=round(float(np.mean([int(r["retained"]) for r in group])), 2),
        )
    return data


def build():
    image, _, _, _ = matched.data()
    data = dict(
        overview=unit_image(image),
        worlds=worlds(),
        shifts=offsets(),
        runs={s: scenarios(s) for s in SEEDS},
        agents={n: agent_story(n) for n in range(13, 37)},
    )
    with (ROOT / "experiments" / "same_reading.csv").open() as f:
        for row in csv.DictReader(f):
            seed = int(row["seed"])
            if seed not in SEEDS or row["cause"] not in CASES:
                continue
            path = data["runs"][seed][row["cause"]]["traces"][row["method"]]
            assert path["decision"][10] == row["final_decision"] and len(
                path["sites"]
            ) == int(row["calls"])
    template = (ROOT / "scripts" / "demo.html").read_text()
    assert template.count("__DEMO_DATA__") == 1
    assets = ROOT / "scripts" / "assets"
    template = template.replace(
        "__INTER_WOFF2__",
        base64.b64encode((assets / "Inter.woff2").read_bytes()).decode("ascii"),
    ).replace("__INTER_OFL__", (assets / "Inter-OFL.txt").read_text())
    html = template.replace(
        "__DEMO_DATA__",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )
    out = ROOT / "demo" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html)
    print(f"Saved {out.name}, {len(html):,} characters")


if __name__ == "__main__":
    build()
