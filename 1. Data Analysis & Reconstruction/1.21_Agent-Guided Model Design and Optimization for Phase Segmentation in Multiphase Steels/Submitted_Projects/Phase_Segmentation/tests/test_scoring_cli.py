"""The CLIs log, summarise and rescore every score that metrics.py returns. CPU only."""

import json
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD_KEYS = ("iou_martensite", "iou_ferrite", "miou", "precision_martensite",
            "recall_martensite", "frac_err_pp", "frac_mae_pp", "n_images")


def cli(script, *args, env):
    return subprocess.run([sys.executable, os.path.join(REPO, "scripts", script), *args],
                          cwd=REPO, env=env, capture_output=True, text=True)


@pytest.fixture
def b0_run(tiny_data):
    env = {**os.environ, "MH3_DATA": tiny_data["root"], "MH3_SPLIT": tiny_data["split"],
           "MH3_RESULTS": tiny_data["results"]}
    for seed in ("0", "1"):
        out = cli("run_experiment.py", "--track", "B0", "--seed", seed, "--set", "encoder=resnet18",
                  "--max-epochs", "1", "--no-pretrained", env=env)
        assert out.returncode == 0, out.stderr[-2000:]
    logbook = os.path.join(tiny_data["results"], "logbook", "B0.jsonl")
    return env, logbook


def rows(logbook):
    with open(logbook) as fh:
        return [json.loads(line) for line in fh]


def test_logbook_row_has_every_score(b0_run):
    _, logbook = b0_run
    val = rows(logbook)[0]["val"]
    assert set(OLD_KEYS) <= set(val)
    assert {"precision_ferrite", "recall_ferrite", "boundary_err_rate", "small_regions"} <= set(val)
    assert "per_image" not in val


def test_summary_covers_the_extra_scores(b0_run, tiny_data):
    env, _ = b0_run
    out = cli("summarize_track.py", "--track", "B0", env=env)
    assert out.returncode == 0, out.stderr
    with open(os.path.join(tiny_data["results"], "b0_summary.json")) as fh:
        summary = json.load(fh)
    assert summary["n_runs"] == 2 and "boundary_err_rate" in summary and "iou_martensite" in summary


def test_rescore_adds_scores_to_an_old_run(b0_run, tiny_data):
    env, logbook = b0_run
    # make the first run look like it was scored before T2: only the old keys
    all_rows = rows(logbook)
    run_dir = os.path.join(tiny_data["results"], "runs", all_rows[0]["run_id"])
    with open(os.path.join(run_dir, "scores_val.json")) as fh:
        full = json.load(fh)
    old = {k: full[k] for k in OLD_KEYS}
    with open(os.path.join(run_dir, "scores_val.json"), "w") as fh:
        json.dump(old, fh)
    all_rows[0]["val"] = dict(old)
    with open(logbook, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in all_rows)

    out = cli("rescore_runs.py", "--track", "B0", env=env)
    assert out.returncode == 0, out.stderr
    val = rows(logbook)[0]["val"]
    assert "boundary_err_rate" in val and all(val[k] == old[k] for k in OLD_KEYS)
    assert os.path.exists(os.path.join(run_dir, "scores_val.before.json"))


def test_rescore_refuses_when_an_existing_score_would_move(b0_run, tiny_data):
    env, logbook = b0_run
    run_dir = os.path.join(tiny_data["results"], "runs", rows(logbook)[0]["run_id"])
    path = os.path.join(run_dir, "scores_val.json")
    with open(path) as fh:
        scores = json.load(fh)
    scores["iou_martensite"] += 0.1
    with open(path, "w") as fh:
        json.dump(scores, fh)
    before = open(logbook).read()

    out = cli("rescore_runs.py", "--track", "B0", env=env)
    assert out.returncode != 0 and "changed existing scores" in out.stderr + out.stdout
    assert open(logbook).read() == before
