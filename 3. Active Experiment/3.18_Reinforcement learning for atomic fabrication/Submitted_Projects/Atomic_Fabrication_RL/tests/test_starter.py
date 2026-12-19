"""Run the hackathon notebook with the notebook and physics extras, or test an edit with pytest."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


STARTER = Path(__file__).resolve().parents[1] / "hackathon" / "starter.ipynb"


def run_starter(directory, *, edit_policy=False):
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.read(STARTER, as_version=4)
    cells = {cell.id: cell for cell in notebook.cells}
    if edit_policy:
        # Deliberately change every decision with a choice, keeping it legal.
        learner = cells["learner"]
        original = "    action = agent(observation)"
        assert learner.source.count(original) == 1
        learner.source = learner.source.replace(original, original + """
    legal = list(legal_actions(observation))
    action = int(legal[(legal.index(action) + 1) % len(legal)])""")

    switches = {}
    exec(cells["physics-switches"].source, switches)
    assert not any(switches[k] for k in ("RUN_IMPACT", "RUN_SWEEPS", "RUN_REFERENCE"))
    client = NotebookClient(notebook, timeout=360, kernel_name="python3", store_widget_state=False)
    client.execute(cwd=str(directory), env={**os.environ, "TMPDIR": str(directory)})

    # Test the actual download in isolation, including its generated Python source.
    html = next(o.data["text/html"] for o in cells["download"].outputs if "text/html" in o.get("data", {}))
    link = re.search(r'data:application/zip;base64,([^"]+)', html)
    assert link, "No ZIP download in the submission cell"
    export = directory / "submission"
    with ZipFile(BytesIO(base64.b64decode(link.group(1), validate=True))) as archive:
        required = {"target.json", "training.json", "evaluation-plan.json", "report.json", "report.html",
                    "agent.json", "sparse-agent.json", "exposure-agent.json", "fabrication_policy.py"}
        assert required <= set(archive.namelist())
        archive.extractall(export)
    training = json.loads((export / "training.json").read_text())
    report = json.loads((export / "report.json").read_text())
    assert training["backend"] == report["declaration"]["backend"] == "hybrid"
    assert training["versions"]["jax-md"]
    assert set(training["relaxed_swaps"]) == {"policy", "sparse", "exposure"}
    assert min(training["relaxed_swaps"].values()) > 0
    for episodes in report["runs"].values():
        frames = [frame for episode in episodes for frame in episode["frames"][1:]]
        assert any(frame["relaxation_fs"] > 0 for frame in frames)
        assert all(frame["relaxation_fs"] == (1.0 if frame["landing"] is not None else 0.)
                   for frame in frames)
    subprocess.run([sys.executable, "fabrication_policy.py"], cwd=export, check=True)
    return export


def test_edited_policy_applies_to_both_reward_conditions(tmp_path):
    import pytest

    for package in ("nbclient", "ipykernel", "pandas"):
        pytest.importorskip(package, reason="Requires the notebook extra")
    from atomfab_gym import legal_actions
    from atomfab_gym.agents.reference import ExposureAgent
    from atomfab_gym.agents.tabular_agent import Agent
    from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate

    folder = run_starter(tmp_path, edit_policy=True)
    saved = json.loads((folder / "report.json").read_text())
    plan = EvaluationPlan.load(folder / "evaluation-plan.json")

    # Independently reconstruct the edit on each checkpoint. A raw sparse learner
    # could otherwise bypass the wrapper at both stages and still pass a round trip.
    def edited(checkpoint):
        agent = Agent.load(folder / checkpoint)

        def choose(obs):
            legal = legal_actions(obs)
            index = list(legal).index(agent(obs))
            return int(legal[(index + 1) % len(legal)])

        return choose

    expected = evaluate(plan, edited("agent.json"), seed=saved["evaluation_seed"],
                        comparators={"sparse": edited("sparse-agent.json"),
                                     "exposure": ExposureAgent.load(folder / "exposure-agent.json")},
                        baselines=("random", "greedy", "dose_aware"))
    for name, episodes in expected["runs"].items():
        for actual, replay in zip(saved["runs"][name], episodes, strict=True):
            assert actual["metrics"]["valid"] and replay["metrics"]["valid"]
            assert actual["frames"] == replay["frames"], name


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        run_starter(Path(directory))
