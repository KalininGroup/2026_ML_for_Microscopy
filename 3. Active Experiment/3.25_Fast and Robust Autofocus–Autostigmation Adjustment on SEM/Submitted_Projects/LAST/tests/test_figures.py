import json

from last import figures

FIGURE_DATA = figures.REPOSITORY / "presentation/figures/figure-data.json"


def test_committed_figure_data_matches_evidence():
    data = figures.figure_data()
    assert json.loads(json.dumps(data)) == json.loads(FIGURE_DATA.read_bytes())


def test_headline_values():
    data = figures.figure_data()
    rows = {(row["cap"], row["arm"]): row for row in data["primary_arms"]}
    assert f"{rows[25, 'L+E+F']['exact_volume_percent']:.2f}" == "55.61"
    assert f"{rows[25, 'L+E']['exact_volume_percent']:.2f}" == "41.19"
    volumes = data["paired_volumes"]
    assert sum(row["gains"] for row in volumes) == 699
    assert sum(row["losses"] for row in volumes) == 0
