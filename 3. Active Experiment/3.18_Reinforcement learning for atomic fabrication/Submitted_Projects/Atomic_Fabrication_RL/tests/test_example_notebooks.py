"""Keep each editable example's default experiment aligned with its published declaration and training protocol."""
import json
from pathlib import Path

import pytest

from atomfab_gym.evaluation.policy import EvaluationPlan


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name,digest,evaluation_seed,steps,controllers", [
    ("trimer", "dab141efc28c745741da50c57d55fec502642d787abca707d3ac0bc8cba0490a",
     845319, 1024, ("random", "greedy")),
    ("hexagon", "dfe0c05459a6d4b04ac2b8eee175eeec3254ef1c5a77d21f0bf18604dbba2aec",
     7303, 256, ("random", "greedy", "dose_aware", "planner")),
    ("islands", "292900eaf226b56c54293481f114049b34d7233e4577b76f279e9a4a52bd0c54",
     7302, 256, ("random", "greedy", "dose_aware", "planner")),
    ("utk", "4bbc7af8ec9ba9e16a69ad4970dcf3703213179f5ee523a4559fd6815b186110",
     8675309, 2048, ("greedy", "planner")),
], ids=["trimer", "hexagon", "islands", "utk"])
def test_notebook_declares_published_experiment(name, digest, evaluation_seed, steps, controllers,
                                               tmp_path, monkeypatch):
    notebook = json.loads((ROOT / "examples" / f"{name}.ipynb").read_text())
    configuration, = [
        cell for cell in notebook["cells"] if "configuration" in cell["metadata"].get("tags", [])
    ]
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec("".join(configuration["source"]), namespace)
    output = namespace["out"]
    with namespace["workspace"]:
        assert not output.is_relative_to(tmp_path)
        saved = EvaluationPlan.load(output / "declaration.json")
    assert not output.exists()
    assert not list(tmp_path.iterdir())
    assert saved.digest == digest
    assert namespace["evaluation_seed"] == evaluation_seed
    assert namespace["references"] == controllers
    assert namespace["training_steps"] == steps
    assert namespace["training_seed"] == 17


def test_hackathon_starter_is_clean_and_physics_is_opt_in():
    notebook = json.loads((ROOT / "hackathon" / "starter.ipynb").read_text())
    assert "widgets" not in notebook["metadata"]
    cells = notebook["cells"]
    for cell in cells:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and not cell["outputs"]
            assert "execution" not in cell["metadata"]
            compile("".join(cell["source"]), cell["id"], "exec")

    lab = next(i for i, cell in enumerate(cells) if cell["id"] == "science")
    assert cells[lab]["metadata"]["jp-MarkdownHeadingCollapsed"]
    editable = [cell["id"] for cell in cells[:lab] if "edit-me" in cell["metadata"].get("tags", [])]
    assert editable == ["designer", "objectives", "learner"]
    switches = next(cell for cell in cells[lab:] if cell["id"] == "physics-switches")
    settings = {}
    exec("".join(switches["source"]), settings)
    for key in ("RUN_IMPACT", "RUN_SWEEPS", "RUN_REFERENCE"):
        assert settings[key] is False
