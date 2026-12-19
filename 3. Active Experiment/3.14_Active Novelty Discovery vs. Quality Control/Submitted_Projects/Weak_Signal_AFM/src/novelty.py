"""Challenge 3.14: flags for unexpected curves inside the active learning loop.

The default cAFM policy checks shape and model surprise, then consults neighbours
and, when useful, repeats an isolated reading. A novelty label is a candidate.
Optional cyclic shape checks and reference measurements live in transfer.py.
ArtifactTwin and plant_regions supply simulated events for scoring.
"""
from dataclasses import dataclass

import numpy as np

from sampling import STRATEGIES, GPModel, choose_next, default_features, run_experiment
from twin import ArrayTwin

ARTIFACT_KINDS = ("spike", "flat top", "lost contact", "noise burst")
HARD = {"spike", "flat top", "noisy"}  # no physical curve looks like this: an artifact, decided at once
SOFT = {"no rise"}  # physically possible but odd: ask the neighbours


def corrupt(curve, kind, rng):
    """Return a copy of `curve` with one artifact of the given kind."""
    curve = np.asarray(curve, dtype=float)
    out, top = curve.copy(), np.abs(curve).max()
    if kind == "spike":  # 1 to 3 neighbouring points jump far up
        width = int(rng.integers(1, 4))
        start = int(rng.integers(0, curve.size - width + 1))
        out[start : start + width] += rng.uniform(5, 50) * top
    elif kind == "flat top":  # the amplifier saturates
        out = np.minimum(curve, rng.uniform(0.2, 0.6) * top)
    elif kind == "lost contact":  # the tip does not touch the sample: only the noise is left
        floor = max(np.std(curve[: max(curve.size // 10, 2)]), 1e-6 * top)
        out = rng.normal(0, floor, curve.size)
    elif kind == "noise burst":
        out = curve + rng.normal(0, rng.uniform(0.2, 0.5) * top, curve.size)
    else:
        raise ValueError(f"unknown artifact {kind!r}; choose from {ARTIFACT_KINDS}")
    return out


class ArtifactTwin:
    """Wrap a twin: each measurement gets one artifact with probability `rate`, drawn again on every call.

    `log` records (row, col, kind or None) for every measurement. The answer used for scoring stays clean.
    """

    def __init__(self, twin, rate=0.05, kinds=ARTIFACT_KINDS, seed=0):
        self.twin, self.rate, self.kinds = twin, rate, tuple(kinds)
        self.rng = np.random.default_rng([seed, 7])
        self.energy = twin.energy
        self.log = []

    @property
    def n_measured(self):
        return self.twin.n_measured

    def overview(self):
        return self.twin.overview()

    def measure(self, row, col):
        curve = self.twin.measure(row, col)
        kind = self.kinds[self.rng.integers(len(self.kinds))] if self.rng.random() < self.rate else None
        self.log.append((int(row), int(col), kind))
        return curve if kind is None else corrupt(curve, kind, self.rng)

    def full_spectra_for_scoring(self):
        return self.twin.full_spectra_for_scoring()


def plant_regions(twin, regions):
    """Hide round regions in the curves, not in the image. regions: list of (row, col, radius, factor).

    Curves are multiplied by factor ** exp(-(d / radius) ** 2): `factor` at the centre, fading out with distance d.
    Returns the new twin and one mask per region (d <= radius) for scoring.
    """
    spectra = twin.full_spectra_for_scoring().astype(float)
    rows, cols = np.indices(spectra.shape[:2])
    masks = []
    for row, col, radius, factor in regions:
        distance = np.hypot(rows - row, cols - col)
        spectra = spectra * (float(factor) ** np.exp(-((distance / radius) ** 2)))[..., None]
        masks.append(distance <= radius)
    return ArrayTwin(twin.overview(), spectra, twin.energy), masks


def check_shape(curve, spike=0.5, noisy=0.05, rise=0.3):
    """None if the curve looks like a physical current-voltage curve, else the reason: one of SOFT or HARD.

    smooth = running median over 9 points; it follows any rising or falling curve exactly and removes short spikes.
    sigma  = the curve's noise (robust spread of curve - smooth); R = its range (95th minus 5th percentile).
    trend  = rank correlation of the curve with the point number: 1 for a curve that only rises, near 0 for pure noise.
    """
    curve = np.asarray(curve, dtype=float)
    padded = np.pad(curve, 4, mode="edge")
    residual = curve - np.median(np.lib.stride_tricks.sliding_window_view(padded, 9), axis=1)
    sigma = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    low, high = np.percentile(curve, [5, 95])
    span = max(high - low, 1e-30)
    trend = np.corrcoef(np.argsort(np.argsort(curve)), np.arange(curve.size))[0, 1]
    if abs(trend) < rise:
        return "no rise"
    if np.sum(curve == curve.max()) >= 3:
        return "flat top"
    if sigma > noisy * span:
        return "noisy"
    if np.abs(residual).max() > spike * span:
        return "spike"
    return None


NEIGHBOUR_PAIRS = (((0, -1), (0, 1)), ((-1, 0), (1, 0)), ((0, -2), (0, 2)), ((-2, 0), (2, 0)))


def pick_neighbours(point, free):
    """Up to two neighbours of `point` among the `free` (row, col) pixels, on opposite sides when possible.

    Tries left/right, up/down, then the same two pixels away. With no complete pair free, returns the free ones in
    that order (at most two), and an empty list at a corner where nothing is free.
    """
    row, col = point
    for pair in NEIGHBOUR_PAIRS:
        pixels = [(row + dr, col + dc) for dr, dc in pair]
        if all(p in free for p in pixels):
            return pixels
    candidates = [(row + dr, col + dc) for pair in NEIGHBOUR_PAIRS for dr, dc in pair]
    return [p for p in candidates if p in free][:2]


def agrees(value, neighbour_value, neighbour_expected):
    """True when the neighbour is closer to the odd value than to what the model expected at the neighbour."""
    return abs(neighbour_value - value) < abs(neighbour_value - neighbour_expected)


def judge_neighbours(value, neighbours):
    """Is the odd `value` novelty? neighbours: list of (value, shape-check result, what the model expected there).

    Returns (novelty?, one decision per neighbour). A neighbour with an impossible shape is an artifact and never
    counts. A neighbour that agrees is part of the same region. A neighbour that does not agree is normal, unless its
    curve hardly rises: then it is a bad contact of its own.
    """
    decisions = []
    for neighbour_value, shape, expected in neighbours:
        if shape in HARD:
            decisions.append("artifact")
        elif agrees(value, neighbour_value, expected):
            decisions.append("novelty")
        else:
            decisions.append("artifact" if shape in SOFT else "normal")
    return "novelty" in decisions, decisions



def judge_repeat(value, repeat, repeat_shape, expected):
    """A lone odd point was measured again. "one pixel": the second reading repeats the first (closer to it than to the
    model's expectation), so it is real. "artifact": a clean second reading looks as expected, so the first was a one-off.
    "unconfirmed": the second reading is itself flagged and does not settle it, so the first is kept."""
    if repeat_shape in HARD:
        return "unconfirmed"
    if agrees(value, repeat, expected):
        return "one pixel"
    return "artifact" if repeat_shape is None else "unconfirmed"

@dataclass
class CheckedRun:
    strategy: str
    measured: np.ndarray  # (n, 2) pixel positions in the order they were measured, neighbours included
    values: np.ndarray  # property at those positions, as measured (artifacts included)
    roles: list  # "seed", "chosen", "neighbour", "repeat", "follow-up" or "reference"
    decisions: list  # "normal", "artifact", "novelty", "one pixel", "unconfirmed" (odd, not settled), "reference" or "quarantine"
    reasons: list  # why: the shape-check result, "neighbours agree", "did not repeat", ...
    used: np.ndarray  # True where the measurement went into the model
    coords: np.ndarray = None  # every pixel that could be measured
    prediction: np.ndarray = None  # model prediction at coords after the last point
    truth: np.ndarray = None  # true property at coords (scoring only)
    rmse: float = float("nan")  # final map error


def run_checked(twin, property_fn, strategy, n_seed=10, budget=40, seed=0, window=11, z=3.0, follow_up=4, radius=5,
                make_model=GPModel, make_features=default_features, shape_fn=check_shape, guard=None):
    """Like sampling.run_experiment (same seed points, same rule for choosing), with the four checks added.

    Neighbour and follow-up measurements count in the budget: at most n_seed + budget curves are measured.
    An optional reference guard can stop early. Use a fresh guard per experiment.
    """
    features, coords = make_features(twin.overview(), window)
    index_of = {(int(r), int(c)): i for i, (r, c) in enumerate(coords)}
    total = n_seed + budget
    if total > len(coords):
        raise ValueError(f"{total} measurements asked for, only {len(coords)} pixels available")
    model, rng = make_model(), np.random.default_rng([seed, 1])
    seeds = np.random.default_rng([seed, 0]).choice(len(coords), n_seed, replace=False)
    idx, values, shapes, roles, decisions, reasons, used = [], [], [], [], [], [], []
    free = set(index_of)
    prediction = {"mean": None, "std": None}

    def take(i, role):
        curve = twin.measure(*coords[i])
        free.discard((int(coords[i][0]), int(coords[i][1])))
        idx.append(int(i)); values.append(property_fn(curve)); shapes.append(shape_fn(curve)); roles.append(role)
        decisions.append("normal"); reasons.append(""); used.append(True)
        return len(idx) - 1

    def expected_at(i):
        if prediction["mean"] is not None:
            return float(prediction["mean"][i])
        kept = [v for v, u in zip(values, used) if u] or [v for v, s in zip(values, shapes) if s not in HARD] or [0.0]
        return float(np.median(kept))

    def mark(k, decision, reason, keep):
        decisions[k], reasons[k], used[k] = decision, reason, keep

    def ask_neighbours(k):
        """Check 3. Returns True when the odd measurement k turned out to be novelty."""
        point = (int(coords[idx[k]][0]), int(coords[idx[k]][1]))
        expected = {p: expected_at(index_of[p]) for p in pick_neighbours(point, free)}
        asked = list(expected)[: total - len(idx)]
        if not asked:  # never throw away what might be new
            mark(k, "unconfirmed", "no budget left to ask" if expected else "no free neighbour to ask", True)
            return False
        taken = [take(index_of[p], "neighbour") for p in asked]
        novel, verdicts = judge_neighbours(values[k], [(values[j], shapes[j], expected[p]) for j, p in zip(taken, asked)])
        for j, verdict in zip(taken, verdicts):
            mark(j, verdict, shapes[j] or ("agrees with the odd point" if verdict == "novelty" else ""), verdict != "artifact")
        if novel:
            mark(k, "novelty", "neighbours agree", True)
        elif all(verdict == "artifact" for verdict in verdicts):  # no usable answer is no evidence against it
            mark(k, "unconfirmed", "no usable neighbour", True)
        else:
            measure_again(k)
        return novel

    def measure_again(k):
        """The neighbours differ: measure the same pixel once more. An artifact does not repeat; a real one-pixel
        feature does. A point that repeats is kept but gets no follow-up, because its neighbours showed it does not spread."""
        if len(idx) >= total:  # never throw away what might be new
            mark(k, "unconfirmed", "no budget left to measure again", True)
            return
        expected = expected_at(idx[k])
        j = take(idx[k], "repeat")
        verdict = judge_repeat(values[k], values[j], shapes[j], expected)
        if verdict == "one pixel":
            mark(k, "one pixel", "repeats; neighbours differ", True)
            mark(j, "one pixel", "repeat", True)
        elif verdict == "unconfirmed":  # never throw away what might be new
            mark(k, "unconfirmed", "second reading was an artifact", True)
            mark(j, "artifact", shapes[j], False)
        else:
            mark(k, "artifact", "did not repeat", False)  # the clean second reading stays, so the pixel is still mapped

    def check(k, surprise):
        """Checks 1 and 2 for measurement k; returns True when it turned out to be novelty."""
        if shapes[k] in HARD:
            mark(k, "artifact", shapes[k], False)
            return False
        if shapes[k] in SOFT or surprise:
            return ask_neighbours(k)
        return False

    def refit():
        keep = [i for i, u in zip(idx, used) if u]
        if keep:
            model.fit(features[keep], np.array([v for v, u in zip(values, used) if u]))
            prediction["mean"], prediction["std"] = model.predict(features)
        else:  # nothing trustworthy yet: no model
            prediction["mean"], prediction["std"] = None, None

    for i in seeds:  # check 2 needs a model, so the seed points get checks 1 and 3 only
        take(i, "seed")
    for k in range(len(seeds)):
        check(k, surprise=False)

    def read_reference(k):
        j = take(idx[k], "reference")
        mark(j, "reference", "instrument check", False)
        return values[j]

    site, follow_left = None, 0
    while len(idx) < total:  # count this run's own measurements: the twin may have been used before
        if guard is not None and guard.poll(values, roles, used, total - len(idx), read_reference):
            for j in range(guard.last_good, len(idx)):
                if roles[j] != "reference":
                    mark(j, "quarantine", "reference signal dropped", False)
            break
        if len(idx) == total:  # a non-stopping two-site check can use both remaining calls
            break
        refit()
        mean = prediction["mean"] if prediction["mean"] is not None else np.zeros(len(coords))
        std = prediction["std"] if prediction["std"] is not None else np.ones(len(coords))
        open_ = np.array(sorted(index_of[p] for p in free))
        near = open_[np.hypot(*(coords[open_] - site).T) <= radius] if follow_left > 0 else open_[:0]
        if near.size:
            i, role, follow_left = int(near[std[near].argmax()]), "follow-up", follow_left - 1
        else:
            i, role, follow_left = choose_next(strategy, open_, coords, np.array(idx), mean, std, rng), "chosen", 0
        k = take(i, role)
        surprise = prediction["mean"] is not None and abs(values[k] - mean[i]) > z * std[i]
        novel = check(k, surprise)
        # Only independent search decisions contribute to the change statistic.
        # Use the prediction made before the measurement, never the refitted one.
        if (role == "chosen" and used[k] and prediction["mean"] is not None
                and hasattr(guard, "observe")):
            guard.observe(values[k], mean[i], std[i])
        if novel:
            site, follow_left = coords[i], follow_up

    model = make_model()  # the final map comes from a freshly tuned model, as at the end of sampling.run_experiment
    refit()
    spectra = twin.full_spectra_for_scoring()
    truth = np.array([property_fn(spectra[r, c]) for r, c in coords])
    run = CheckedRun(strategy, coords[idx], np.array(values), roles, decisions, reasons, np.array(used),
                     coords=coords, prediction=prediction["mean"], truth=truth)
    if prediction["mean"] is not None:
        run.rmse = float(np.sqrt(np.mean((prediction["mean"] - truth) ** 2)))
    return run


SETUPS = ("artifacts", "artifacts + checks")  # the plain loop and the checked loop, both on data with artifacts
MARKS = {  # decision -> (marker, colour); the legend names each one, so colour is never the only cue
    "normal": ("o", "#ffffff"),
    "artifact": ("X", "#e0245e"),
    "novelty": ("*", "#f47230"),
    "unconfirmed": ("s", "#257de0"),
    "one pixel": ("D", "#00a6a6"),
    "reference": ("P", "#8766bd"),
    "quarantine": ("v", "#eeb32b"),
}


def compare_checked(make_twin, property_fn, masks, strategies=STRATEGIES, seeds=range(6), rate=0.05, n_seed=10, budget=40,
                    **checks):
    """Run the plain loop and the checked loop on the same artifact-adding data, for every strategy and seed.

    Both loops get the same n_seed and budget; `checks` (z, follow_up, radius) go to the checked loop only.
    masks: one boolean map per hidden region, for scoring. Each run gets `artifacts`: the injected kind (or None) of
    every measurement, in order. Returns a summary table keyed by (setup, strategy) and all the runs. The checked rows
    also hold the change in map error against the plain run with the same seed: its mean, standard error, and the
    number of seeds where the checks lowered it.
    """
    runs = {setup: {s: [] for s in strategies} for setup in SETUPS}
    for setup in SETUPS:
        loop = run_experiment if setup == "artifacts" else run_checked
        for strategy in strategies:
            for k in seeds:
                twin = ArtifactTwin(make_twin(), rate=rate, seed=k)
                extra = checks if loop is run_checked else {}
                run = loop(twin, property_fn, strategy, n_seed=n_seed, budget=budget, seed=k, **extra)
                run.artifacts = [kind for _, _, kind in twin.log]
                runs[setup][strategy].append(run)
    table = {}
    for setup, by_strategy in runs.items():
        for strategy, group in by_strategy.items():
            table[setup, strategy] = _score(group, masks, checked=setup != "artifacts")
    for strategy in strategies:
        plain, checked = runs["artifacts"][strategy], runs["artifacts + checks"][strategy]
        delta = np.array([c.rmse - p.rmse[-1] for p, c in zip(plain, checked)])
        scales = np.array([p.truth.std() for p in plain])
        # A uniform target has no spatial variation to normalize by.
        change = np.divide(delta, scales, out=np.full_like(delta, np.nan, dtype=float), where=scales > 0)
        table["artifacts + checks", strategy].update(
            change=float(change.mean()),
            change_se=float(change.std(ddof=1) / np.sqrt(len(change))) if len(change) > 1 else float("nan"),
            better_in=int((delta < 0).sum()))
    return table, runs


def _score(group, masks, checked):
    rmse = [r.rmse if checked else r.rmse[-1] for r in group]
    scale = group[0].truth.std()
    row = {
        "map_error_relative": float(np.mean(rmse) / scale) if scale > 0 else float("nan"),
        "runs": len(group),
        "found": [sum(any(m[r, c] for r, c in run.measured) for run in group) for m in masks],
        "confirmed": None, "injected": 0, "caught": 0, "reached_model": 0, "false_alarms": 0, "neighbour_measurements": 0,
        "repeat_measurements": 0, "one_pixel": 0,
    }
    if checked:
        row["confirmed"] = [sum(any(m[r, c] and d == "novelty" and kind is None
                                    for (r, c), d, kind in zip(run.measured, run.decisions, run.artifacts)) for run in group)
                            for m in masks]
    for run in group:
        decisions = run.decisions if checked else ["normal"] * len(run.artifacts)
        used = run.used if checked else [True] * len(run.artifacts)
        for kind, decision, kept in zip(run.artifacts, decisions, used):
            row["injected"] += kind is not None
            row["caught"] += kind is not None and decision == "artifact"
            row["reached_model"] += kind is not None and bool(kept)
            row["false_alarms"] += kind is None and decision == "artifact"
        row["neighbour_measurements"] += run.roles.count("neighbour") if checked else 0
        row["repeat_measurements"] += run.roles.count("repeat") if checked else 0
        row["one_pixel"] += sum(d == "one pixel" and role != "repeat" for d, role in zip(decisions, run.roles)) if checked else 0
    return row


def decision_table_text(table, region_names):
    """The summary as a Markdown table. Counts are over all runs of a setup and strategy."""
    names = " / ".join(region_names)
    lines = [f"| Setup | Strategy | Map error, relative | Regions measured ({names}) | Confirmed as novelty | "
             "Artifacts added | caught | reached the model | Normal curves called artifact | Kept as one pixel | "
             "Extra measurements (neighbour / repeat) | Map error change by the checks (± SE), runs improved |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (setup, strategy), row in table.items():
        found = " / ".join(str(n) for n in row["found"]) + f" of {row['runs']}"
        confirmed = "-" if row["confirmed"] is None else " / ".join(str(n) for n in row["confirmed"])
        lines.append(f"| {setup} | {strategy} | {row['map_error_relative']:.3f} | {found} | {confirmed} | {row['injected']} | "
                     f"{row['caught']} | {row['reached_model']} | {row['false_alarms']} | {row['one_pixel']} | "
                     f"{row['neighbour_measurements']} / {row['repeat_measurements']} | "
                     + (f"{row['change']:+.3f} ± {row['change_se']:.3f}, {row['better_in']} of {row['runs']} |" if "change" in row else "- |"))
    return "\n".join(lines)


def plot_decisions(run, truth_map, ax, masks=()):
    """Every measurement of one checked run on top of the true map, marked by its decision; hidden regions outlined."""
    ax.imshow(truth_map, cmap="gray")
    for mask in masks:
        ax.contour(mask, levels=[0.5], colors="#ffd23f", linewidths=1)
    for decision, (marker, colour) in MARKS.items():
        points = np.array([p for p, d in zip(run.measured, run.decisions) if d == decision]).reshape(-1, 2)
        if len(points):
            ax.scatter(points[:, 1], points[:, 0], marker=marker, s=60 if marker == "*" else 30, c=colour,
                       edgecolors="black", linewidths=0.6, label=decision)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.85)
    ax.set_title(f"{run.strategy}: what the checks decided")
    ax.axis("off")
