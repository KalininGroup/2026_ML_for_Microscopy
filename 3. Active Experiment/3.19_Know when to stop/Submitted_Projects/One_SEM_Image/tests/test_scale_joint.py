"""Check the all-combinations warning comparison without accessing real observations."""

import scale_joint as joint


def test_second_flag_can_correct_and_harm() -> None:
    """A second purchase can undo a first error or introduce one on an initially good field."""
    rows = [
        {
            "roi": str(i),
            "D": 20 * int(d),
            "S": 20 * int(s),
            "first_error": e,
            "both_error": f,
            "first_radius": 10 * int(d),
            "both_radius": 0,
            "extra": 2,
            "first_us": 1,
        }
        for i, ((d, s), e, f) in enumerate(
            zip(joint.PAIRS, (0, 9, 11, 8), (8, 2, 2, 10), strict=True)
        )
    ]
    strata = joint.regions(rows)
    assert strata[0]["induced"] == 1
    assert strata[1]["fixed"] == strata[2]["fixed"] == 1
    assert strata[3]["fixed"] == 0
    totals = {v["rule"]: v for v in joint.compare(rows)}
    assert totals["never"]["misses"] == 3
    assert totals["always"]["misses"] == 2
    assert totals["either_flag"]["misses"] == 1
    assert totals["either_flag"]["issued"] == 4
    assert totals["S"]["issued"] == 3
    assert totals["both_flags"]["buys"] == 1
    assert totals["D"]["sum_us"] == 8


def test_empty_cells() -> None:
    """A missing group has no mean rather than zero mean error."""
    cases = [
        {
            "roi": "A",
            "D": 0,
            "S": 10,
            "first_error": 5,
            "both_error": 5,
            "first_radius": 0,
            "both_radius": 0,
            "extra": 2,
            "first_us": 1,
        }
    ]
    summary = joint.regions(cases)
    assert [r["n"] for r in summary] == [1, 0, 0, 0]
    assert [r["mean_gain"] for r in summary] == [0, None, None, None]
    assert joint.compare(cases)[4]["buys"] == 0
