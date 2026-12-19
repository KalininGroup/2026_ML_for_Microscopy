"""Inspect the practical review value of a frozen Dataset 3 ranking."""
import argparse
import csv
import sys
from collections import defaultdict
from math import ceil, isfinite
from pathlib import Path
from viewer_data import TIE_POLICY, rank_span, tie_tolerance

METHODS = ("peer", "starter", "score")
EXPLORATORY_METHODS = ("lowest_peer", "fewest_components")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_cases(ranking, key, methods):
    groups = defaultdict(list)
    for row in read_csv(ranking):
        groups[row["image_id"]].append(row)
    answers = read_csv(key)
    if not groups or len(groups) != len(answers) or set(groups) != {a["image_id"] for a in answers}:
        raise ValueError("Expected matching, unique key IDs for the complete ranking")
    cases = []
    for answer in answers:
        rows = groups[answer["image_id"]]
        if sorted(row["label"] for row in rows) != list("ABCD"):
            raise ValueError("Expected one candidate per slot A–D")
        target, = [i for i, row in enumerate(rows) if answer[row["label"]] == "proofread"]
        case = {field: rows[0][field] for field in ("batch", "bits")}
        if any(row[field] != case[field] for row in rows for field in case):
            raise ValueError("Inconsistent batch or bit depth within image")
        for method in methods:
            if method == "lowest_peer":
                scores = [-float(row["peer"]) for row in rows]
            elif method == "fewest_components":
                scores = [-float(row["components"]) for row in rows]
            else:
                scores = [float(row[method]) for row in rows]
            if not all(map(isfinite, scores)):
                raise ValueError("Non-finite score")
            first, second, *_ = sorted(scores, reverse=True)
            tol = tie_tolerance(method) if rows[0].get('tie_policy') == TIE_POLICY else 0.
            start, end = rank_span(scores, scores[target], tol)
            better, tied = start - 1, end - start + 1
            top_one = max(0, 1 - better) / tied
            top_two = min(tied, max(0, 2 - better)) / tied
            case[method] = (first - second, 1 - top_one, top_two, second >= first - tol)
        cases.append(case)
    return cases


def summarize(observations, fraction):
    n = len(observations)
    budget = ceil(n * fraction)
    by_gap = defaultdict(list)
    tied_errors = []
    for gap, error, _, *flags in observations:
        by_gap[gap].append(error)
        if (flags[0] if flags else gap == 0):
            tied_errors.append(error)
    captured = 0.0
    remaining = budget
    for gap in sorted(by_gap):
        errors = by_gap[gap]
        reviewed = min(remaining, len(errors))
        # Select uniformly when the review budget cuts through an equal-gap group.
        captured += reviewed * sum(errors) / len(errors)
        remaining -= reviewed
        if not remaining:
            break
    total_errors = sum(row[1] for row in observations)
    return {
        "n": n,
        "review_budget": budget,
        "first_place_ties": len(tied_errors),
        "tied_first_expected_errors": sum(tied_errors),
        "top_one_expected_hits": n - total_errors,
        "top_two_guaranteed_hits": sum(row[2] == 1 for row in observations),
        "top_two_expected_hits": sum(row[2] for row in observations),
        "top_two_random_hits": n / 2,
        "priority_expected_errors_caught": captured,
        "random_expected_errors_caught": total_errors * budget / n,
    }


def report(ranking, key, fraction, exploratory=False):
    if not 0 < fraction <= 1:
        raise ValueError("Review fraction must be in (0, 1]")
    methods = METHODS + EXPLORATORY_METHODS if exploratory else METHODS
    cases = load_cases(ranking, key, methods)
    yield from report_group("all", "all", cases, fraction, methods)
    for field in ("batch", "bits"):
        groups = defaultdict(list)
        for case in cases:
            groups[case[field]].append(case)
        for value, group in sorted(groups.items()):
            yield from report_group(field, value, group, fraction, methods)


def report_group(group, value, cases, fraction, methods):
    for method in methods:
        yield dict(group=group, value=value, method=method,
                   **summarize([case[method] for case in cases], fraction))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Reports expected counts with uniform tie-breaking for slots and equal gaps. "
               "Each group gets a review budget rounded up to a whole image."
    )
    parser.add_argument("ranking", type=Path)
    parser.add_argument("key", type=Path)
    parser.add_argument("--review-fraction", type=float, default=0.2)
    parser.add_argument("--exploratory", action="store_true",
                        help="Include lowest peer agreement and fewest components.")
    args = parser.parse_args()
    if not 0 < args.review_fraction <= 1:
        parser.error("--review-fraction must be in (0, 1]")
    rows = list(report(args.ranking, args.key, args.review_fraction, args.exploratory))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
