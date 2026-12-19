"""Budgeted online policy. It imports no reference masks or artifact labels."""

from collections import Counter
from time import perf_counter_ns

import numpy as np
from scipy.linalg import solve_triangular
from scipy.ndimage import uniform_filter

from .kernels import matern52 as _matern
from .models import ACCEPT, NOVELTY, REJECT
from .group_sampling import REPLICATE
from .signals import CycleGeometry
from .simulator import rng_for


POLICIES = (
    "random", "gp_naive", "gp_roughness", "gp_qc", "gp_threshold_repeat", "gp_selective",
)
REVISION_POLICIES = ("maximin", "gp_diverse", "gp_diverse_threshold", "gp_diverse_selective")
DIVERSITY_RADIUS = 2
DIVERSITY_PENALTY = .25


def make_covariates(topography, extra=None):
    rows, cols = topography.shape
    rr, cc = np.indices(topography.shape)
    grid = np.c_[rr.ravel() / max(rows - 1, 1), cc.ravel() / max(cols - 1, 1)]
    features = [grid / 0.22]
    for image in (topography,) if extra is None else (topography, extra):
        image = np.asarray(image, dtype=float)
        if image.shape != topography.shape or not np.isfinite(image).all():
            raise ValueError("The image channel must match the spectroscopy grid and be finite")
        local = uniform_filter(image, size=5, mode="nearest")
        var = np.maximum(uniform_filter(image**2, size=5, mode="nearest") - local**2, 0)
        grad = np.hypot(*np.gradient(image))
        patch = np.c_[local.ravel(), np.sqrt(var).ravel(), grad.ravel()]
        p25, med, p75 = np.quantile(patch, [0.25, 0.50, 0.75], axis=0)
        scale = np.maximum(p75 - p25, np.finfo(float).eps)
        features.append(np.clip((patch - med) / scale, -4, 4) / 3)
    return grid, np.column_stack(features)


class GaussianProcess:
    """Append-only exact GP for the small observation set in a single episode."""

    def __init__(self, covariates, budget, *, kernel=_matern):
        self.x = np.empty((budget, covariates.shape[1]))
        self.y = np.empty(budget)
        self.cholesky = np.zeros((budget, budget))
        self.n = 0
        self.mean = 0.50
        self.variance = 0.30**2
        self.noise = 0.12**2
        self.kernel = kernel

    def update(self, x, score):
        i = self.n
        if i:
            k = self.variance * self.kernel(self.x[:i], x[None, :])[:, 0]
            self.cholesky[i, :i] = solve_triangular(
                self.cholesky[:i, :i], k, lower=True, check_finite=False
            )
        previous = self.cholesky[i, :i]
        self.cholesky[i, i] = np.sqrt(max(self.variance + self.noise - previous @ previous, 1e-12))
        self.x[i] = x
        self.y[i] = score - self.mean
        self.n += 1

    def posterior(self, candidates):
        if not self.n:
            return np.full(len(candidates), self.mean), np.full(len(candidates), np.sqrt(self.variance))
        n = self.n
        lower = self.cholesky[:n, :n]
        projected = solve_triangular(
            lower, self.variance * self.kernel(self.x[:n], candidates), lower=True, check_finite=False,
        )
        whitened = solve_triangular(lower, self.y[:n], lower=True, check_finite=False)
        mean = self.mean + whitened @ projected
        sd = np.sqrt(np.maximum(self.variance - np.einsum("ij,ij->j", projected, projected), 0.0))
        return mean, sd

    def ucb(self, candidates):
        mean, sd = self.posterior(candidates)
        return mean + 1.5 * sd


class ObservationScorer:
    """Memoize the deterministic assessment of the same reading in paired arms."""

    def __init__(self, models, *, allow_single_peak_cycle=False):
        self.models = models
        self.geometry = None
        self.cache = {}
        self.allow_single_peak_cycle = allow_single_peak_cycle

    def __call__(self, voltage, response, key):
        if key in self.cache:
            return self.cache[key]
        if self.geometry is None:
            self.geometry = CycleGeometry(voltage, allow_single_peak_cycle=self.allow_single_peak_cycle)
        elif not np.array_equal(voltage, self.geometry.voltage):
            raise ValueError("Unexpected voltage waveform change within an episode")
        extract = getattr(self.models, "features", None)
        features = (extract(self.geometry, response) if extract else
                    self.geometry.features(response, drift=getattr(self.models, "drift_features", False)))
        if features is None:
            result = (None, None, None)
        else:
            q, n = self.models.predict(features)
            result = (q, n, features)
        self.cache[key] = result
        return result


def _decision(policy, q, novelty, features, roughness_limit):
    if features is None:
        return "inconclusive", "invalid_response"
    if policy in {"random", "gp_naive"}:
        accepted = True
    elif policy == "gp_roughness":
        accepted = features[2] <= roughness_limit
        if not accepted:
            return "artifact", "roughness_cutoff"
    else:
        accepted = q < ACCEPT
        if not accepted:
            return ("artifact", "high_artifact_score") if q >= REJECT else (
                "inconclusive", "intermediate_artifact_score"
            )
    return ("novelty", "high_rarity") if novelty >= NOVELTY else ("valid", "common_response")


def run_policy(scope, models, policy, seed, *, budget=200, max_repeats=20,
               use_image2=False, scorer=None, group_plan=None, kernel=_matern,
               gp_factory=GaussianProcess, stop_after=None, diversity=False,
               quality_weighted=False, measure_processing=False, spend_rejected=False):
    """Return decisions in call order. scope exposes acquisitions, never labels."""
    if policy not in (*POLICIES, *REVISION_POLICIES) or budget < 1 or max_repeats < 0:
        raise ValueError("Invalid policy or measurement budget")
    topography = scope.scan_image("image")
    if group_plan is not None and (policy != "gp_qc" or use_image2):
        raise ValueError("Grouped acquisition uses GP + QC and the topography channel only")
    grouped = group_plan.start(topography, max_repeats) if group_plan is not None else None
    refine = getattr(grouped, "refine", None)
    extra = scope.scan_image("image2") if use_image2 else None
    grid, covariates = make_covariates(topography, extra)
    size = grid.shape[0]
    if budget > size:
        raise ValueError("The budget exceeds the unique positions in the grid")
    cols = topography.shape[1]
    gp = gp_factory(covariates, budget, kernel=kernel)
    quality_gp = GaussianProcess(covariates, budget, kernel=kernel) if quality_weighted else None
    quality_classes = set()
    scorer = ObservationScorer(models) if scorer is None else scorer
    visited = np.zeros(size, dtype=bool)
    closest = np.full(size, np.inf)
    diverse = diversity or policy.startswith("gp_diverse")
    explored_neighborhoods = np.zeros(topography.shape, dtype=bool) if diverse else None
    attempts = Counter()
    results = []
    warmup = min(12, budget)
    used_repeats = 0
    distinct = 0
    regular = 0
    successful_new = 0
    pending = None

    while len(results) < budget:
        start_ns = perf_counter_ns() if measure_processing else 0
        followup = None
        if grouped is not None and grouped.pending:
            point, followup = grouped.take(visited, gp, covariates)
            strategy = followup.kind
            repeat = strategy == REPLICATE
        elif pending is not None:
            repeat = True
            point = pending
            pending = None
            used_repeats += 1
            strategy = "replicate"
        else:
            repeat = False
            unseen = np.flatnonzero(~visited)
            random = rng_for("policy", seed, regular)
            if regular == 0:
                point, strategy = random.choice(unseen), "warmup"
            elif regular < warmup or policy == "maximin" or (
                policy != "random" and (regular - warmup) % 4 == 3
            ):
                strategy = "warmup" if regular < warmup else "coverage"
                if strategy == "coverage" and grouped is not None and grouped.plan.coverage_only:
                    point = grouped.coverage(unseen, gp, covariates, random)
                    strategy = "group_coverage"
                else:
                    point = unseen[np.argmax(closest[unseen])]
            elif policy == "random":
                point, strategy = random.choice(unseen), "random"
            else:
                candidates = np.sort(random.choice(unseen, min(len(unseen), 256), replace=False))
                acquisition = gp.ucb(covariates[candidates])
                if explored_neighborhoods is not None:
                    near_alert = explored_neighborhoods.ravel()[candidates]
                    acquisition = np.maximum(acquisition, 0)
                    acquisition[near_alert] *= DIVERSITY_PENALTY
                if quality_gp is not None and len(quality_classes) == 2:
                    mean, _ = quality_gp.posterior(covariates[candidates])
                    acquisition = np.maximum(acquisition, 0) * (.5 + .5 * np.clip(mean, 0, 1))
                if grouped is None:
                    point, strategy = candidates[np.argmax(acquisition)], "gp_ucb"
                else:
                    point, strategy = grouped.choose(candidates, acquisition, random), "group_gp"
            regular += 1
        if not repeat:
            visited[point] = True
            closest = np.minimum(closest, np.sum((grid - grid[point]) ** 2, axis=1))
            distinct += 1

        row, col = divmod(int(point), cols)
        attempts[point] += 1
        attempt = attempts[point]
        read_start = perf_counter_ns() if measure_processing else 0
        voltage, response = scope.spectroscopy(col, row, units="px")
        read_end = perf_counter_ns() if measure_processing else 0
        q, rarity, features = scorer(voltage, response, (row, col, attempt))
        decision, reason = _decision(policy, q, rarity, features, models.roughness_limit)
        update = decision in {"novelty", "valid"}
        if update and policy not in {"random", "maximin"}:
            gp.update(covariates[point], rarity)
        elif spend_rejected and decision == "artifact" and policy not in {"random", "maximin"}:
            # Opt-in refinement. A rejected reading carries no rarity evidence, so it enters at
            # the prior mean: the site's exploration bonus is spent and the estimate stays neutral.
            gp.update(covariates[point], gp.mean)
        if quality_gp is not None:
            quality_classes.add(update)
            quality_gp.update(covariates[point], float(update))
        if decision == "novelty" and explored_neighborhoods is not None and not explored_neighborhoods[row, col]:
            radius = DIVERSITY_RADIUS
            explored_neighborhoods[max(0, row - radius):row + radius + 1,
                                   max(0, col - radius):col + radius + 1] = True

        estimate = None
        comparison = None
        if not repeat:
            successful_new += decision == "novelty"
        may_repeat = (
            not repeat and distinct > warmup and used_repeats < max_repeats and len(results) + 1 < budget
            and policy in {"gp_threshold_repeat", "gp_selective", "gp_diverse_threshold", "gp_diverse_selective"}
            and (explored_neighborhoods is None or not explored_neighborhoods[row, col])
            and reason == "intermediate_artifact_score"
        )
        if may_repeat:
            estimate = models.repeat_probability(q, rarity)
            comparison = (10 * models.repeat_prior + successful_new) / (10 + distinct)
            if policy in {"gp_threshold_repeat", "gp_diverse_threshold"} or estimate > comparison:
                pending = point
                reason = "repeat_queued"
            else:
                reason = "exploration_higher_utility"

        observation = {
            "call": len(results) + 1, "row": row, "col": col, "attempt": attempt,
            "strategy": strategy, "decision": decision, "reason": reason,
            "quality": q, "rarity": rarity, "repeat_value": estimate, "explore_value": comparison,
            "remaining": budget - len(results) - 1, "accepted": update,
            "spike": None if features is None else float(features[2]),
            "plateau": None if features is None else float(features[4]),
            "cycle_disagreement": None if features is None else float(features[5]),
        }
        if grouped is not None:
            observation.update(grouped.record(
                point, observation["call"], decision, rarity, response, visited,
                observation["remaining"], check=followup, warmup=strategy == "warmup",
            ))
        if refine is not None:
            refine(observation, point, response, visited, followup, gp, covariates)
        if measure_processing:
            observation["processing_ns"] = (read_start - start_ns) + (perf_counter_ns() - read_end)
        results.append(observation)
        if stop_after is not None and stop_after(observation):
            break
    return results
