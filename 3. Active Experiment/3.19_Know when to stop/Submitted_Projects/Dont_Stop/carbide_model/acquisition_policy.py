"""Decide for each image: accept the mask, request more frames, or abstain.

    from acquisition_policy import decide, follow, random_run

decide()      one decision of our method, for the frames available now
follow()      repeats the decisions until the image is accepted or abstained
random_run()  the same game with random decisions, for the same total cost

Combinations are codes in the order bse_low, bse_high, se_low, se_high ("1000" = bse_low only).
Needs numpy only.
"""
from functools import lru_cache

import numpy as np

THRESHOLD = 0.016  # folded mean at 95% coverage
COSTS = {"1000": 0, "1100": 20, "1010": 1, "1001": 20,
         "1110": 21, "1101": 40, "1011": 21, "1111": 41}


def reachable(code):
    """Combinations that contain all frames of `code` and at least one more."""
    return [c for c in COSTS if c != code and all(x <= y for x, y in zip(code, c))]


def decide(code, folded_mean, options, threshold=THRESHOLD, costs=COSTS):
    """Returns ("accept", code), ("request", new code) or ("abstain", code).

    folded_mean : measured on the current probability map
    options     : list returned by frame_advisor.advise() for the current frames
    """
    if folded_mean < threshold:
        return "accept", code
    steps = []
    for o in options:
        if o["folded_mean"] < threshold:
            steps.append((costs[o["combination"]], o["folded_mean"], o["combination"]))
    return ("request", min(steps)[2]) if steps else ("abstain", code)


def follow(decisions, start="1000"):
    """(final action, path) for one image, e.g. ("accept", ["1000", "1010"]).
    decisions: code -> result of decide()."""
    path = [start]
    while decisions[path[-1]][0] == "request":
        path.append(decisions[path[-1]][1])
    return decisions[path[-1]][0], path


def random_outcomes(start="1000", chance=1.0, path=()):
    """All ways random decisions can go for one image, as (probability, action, path).
    Accept, abstain and request are equally likely; a request goes to a random combination
    with more frames. With all 4 frames only accept and abstain are left."""
    path = [*path, start]
    larger = reachable(start)
    each = chance / (3 if larger else 2)
    out = [(each, "accept", path), (each, "abstain", path)]
    for code in larger:
        out += random_outcomes(code, each / len(larger), path)
    return out


@lru_cache(maxsize=None)
def _chances(n_images, total_cost, costs):
    """Outcomes of one image, their costs, and left[n, c] = chance that n images cost c in total."""
    outcomes = random_outcomes()
    price = np.array([dict(costs)[path[-1]] for _, _, path in outcomes])
    chance = np.array([p for p, _, _ in outcomes])
    left = np.zeros((n_images + 1, total_cost + 1))
    left[0, 0] = 1
    for n in range(1, n_images + 1):
        for p, c in zip(chance, price):
            if c <= total_cost:
                left[n, c:] += p * left[n - 1, :total_cost + 1 - c]
    return outcomes, price, chance, left


def random_run(n_images, total_cost, rng, costs=COSTS):
    """Random decisions for n_images, given that the total cost is exactly total_cost and
    at least one image is accepted. Same result as redrawing until both are true."""
    outcomes, price, chance, left = _chances(n_images, total_cost, tuple(costs.items()))
    if left[n_images, total_cost] == 0:
        raise ValueError(f"{n_images} images cannot cost {total_cost} in total")
    while True:
        run, budget = [], total_cost
        for n in range(n_images - 1, -1, -1):
            fits = price <= budget
            weight = np.where(fits, chance * left[n, np.where(fits, budget - price, 0)], 0)
            i = rng.choice(len(outcomes), p=weight / weight.sum())
            run.append(outcomes[i][1:])
            budget -= price[i]
        if any(action == "accept" for action, _ in run):
            return run
