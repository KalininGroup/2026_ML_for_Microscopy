"""Matched-cost alternatives for the second set of 96 crop positions."""

from collections import Counter, defaultdict
from itertools import permutations, product
from statistics import mean

from .dataset import LONG, QUICK, SE
from .files import check, rows
from .readouts import EPS, TOL
from .scoring import position

# Each block has exactly one field of each type, in this order.
LETTERS = {
    "Detail_Nital": "A",
    "Overview_Nital": "B",
    "Detail_Vilella": "C",
    "Overview_Vilella": "D",
}
ACTIONS = {QUICK: "Q", QUICK + "+" + SE: "S", QUICK + "+" + LONG: "L"}


def bill(block, actions):
    """Match long counts and the number of SE purchases at each distinct price."""
    se_prices = Counter(
        site["se_price"]
        for site, action in zip(block, actions, strict=True)
        if action == "S"
    )
    return actions.count("L"), se_prices


def allocate(block, budget, priority):
    """Assign SE to eligible fields first, then long BSE to remaining fields."""
    remaining, slots = budget
    slots = slots.copy()
    actions = ["Q"] * 4
    for i in priority:
        price = block[i]["se_price"]
        if slots[price]:
            actions[i] = "S"
            slots[price] -= 1
    for i in priority:
        if actions[i] == "Q" and remaining:
            actions[i] = "L"
            remaining -= 1
    check(bill(block, actions) == budget, "Schedule changed the acquisition bill")
    return actions


def tally(block, actions):
    error = cost = 0.0
    correct = wrong = encodes = 0
    for site, action in zip(block, actions, strict=True):
        point = float(site["long" if action == "L" else "quick"])
        report = int(site["long_ok" if action == "L" else "quick_ok"])
        if action == "S" and not int(site["needs_long"]):
            report = 100 * abs(point - float(site["se"])) <= TOL + EPS
        distance = 100 * abs(point - site["reference"])
        error += distance
        if report:
            correct += distance <= TOL
            wrong += distance > TOL
        cost += float(
            site[{"Q": "quick_cost", "S": "se_cost", "L": "long_cost"}[action]]
        )
        encodes += int(site["quick_encodes"]) + (action != "Q")
    return error, correct, wrong, cost, encodes, actions.count("L"), actions.count("S")


def compare_schedules(output, outcomes):
    """Average over valid assignments within each block, with no Monte Carlo noise."""
    scenarios = {position(r): r for r in rows(output / "alternatives.csv")}
    groups = defaultdict(list)
    for result in outcomes:
        if result["panel"] != "shift2" or result["method"] != "unified":
            continue
        row = scenarios[position(result)]
        letter = LETTERS[row["roi"].removeprefix(row["specimen"] + "_")]
        groups[row["specimen"], row["window"]].append(
            row
            | {
                "letter": letter,
                "reference": result["reference"],
                "action": ACTIONS[result["views"]],
            }
        )
    check(len(groups) == 24, "Expected 24 matched blocks")
    totals = defaultdict(list)
    for group in groups.values():
        block = sorted(group, key=lambda x: x["letter"])
        check("".join(x["letter"] for x in block) == "ABCD", "Invalid four-field block")
        actual = [r["action"] for r in block]
        budget = bill(block, actual)
        totals["unified"].append(tally(block, actual))
        options = [
            tally(block, o)
            for o in product("QLS", repeat=4)
            if bill(block, o) == budget
        ]
        totals["uniform"].append(tuple(mean(v) for v in zip(*options, strict=True)))
        for priority in permutations(range(4)):
            name = "".join("ABCD"[i] for i in priority)
            totals[name].append(tally(block, allocate(block, budget, priority)))

    records = []
    for name, blocks in totals.items():
        error, correct, wrong, cost, encodes, long, se = map(
            sum, zip(*blocks, strict=True)
        )
        records.append(
            {
                "method": name,
                "n": 96,
                "correct": correct,
                "wrong": wrong,
                "held": 96 - correct - wrong,
                "reported": correct + wrong,
                "mae_pp": error / 96,
                "dwell": round(cost, 8),
                "long": long,
                "se": se,
                "encodes": encodes,
            }
        )
    return records
