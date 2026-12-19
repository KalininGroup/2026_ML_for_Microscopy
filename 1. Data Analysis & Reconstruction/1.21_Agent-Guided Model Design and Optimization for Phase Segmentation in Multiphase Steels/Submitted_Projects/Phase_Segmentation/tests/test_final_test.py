"""T12: final selection, the one test scoring and its exposure guard, the results table. CPU, synthetic data."""

import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import final_test  # noqa: E402
import make_results  # noqa: E402
from mh3.config import validate_config  # noqa: E402
from mh3.train import build_model  # noqa: E402


def add_run(results, track, run_id, iou, decision, weights=True, llm=None, **row):
    """One logbook row plus its run folder (random weights), as the runner and the agent loop leave them."""
    cfg = validate_config({"encoder": "resnet18"})
    run_dir = os.path.join(results, "runs", run_id)
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh)
    if weights:
        torch.manual_seed(len(run_id))
        torch.save(build_model(cfg, pretrained=False).state_dict(), os.path.join(run_dir, "weights.pt"))
    os.makedirs(os.path.join(results, "logbook"), exist_ok=True)
    with open(os.path.join(results, "logbook", f"{track}.jsonl"), "a") as fh:
        fh.write(json.dumps({"run_id": run_id, "track": track, "seed": 0, "config": cfg, "status": "ok",
                             "val": {"iou_martensite": iou, "frac_mae_pp": 1.0}, "gpu_seconds": 60.0,
                             "llm": llm, "decision": decision, **row}) + "\n")


@pytest.fixture
def world(tiny_data, monkeypatch):
    """B0 with two seeds, B2 with a kept and a better-kept try, B3 with nothing kept and a failed try."""
    results = tiny_data["results"]
    monkeypatch.setenv("MH3_DATA", tiny_data["root"])
    monkeypatch.setenv("MH3_SPLIT", tiny_data["split"])
    monkeypatch.setenv("MH3_RESULTS", results)
    add_run(results, "B0", "b0-seed1", 0.81, "baseline", seed=1)
    add_run(results, "B0", "b0-seed0", 0.80, "baseline", seed=0)
    usage = {"calls": 3, "tokens_in": 1000, "tokens_out": 200, "cost_usd": 0.25}
    add_run(results, "B2", "b2-try1", 0.82, "keep", llm=usage, **{"try": 1})
    add_run(results, "B2", "b2-try2", 0.90, "revert", llm=usage, **{"try": 2})
    add_run(results, "B2", "b2-try3", 0.85, "keep", llm=usage, **{"try": 3})
    add_run(results, "B3", "b3-try1", 0.79, "revert", llm=usage, **{"try": 1})
    with open(os.path.join(results, "logbook", "B3.jsonl"), "a") as fh:
        fh.write(json.dumps({"run_id": None, "track": "B3", "try": 2, "status": "failed", "val": None,
                             "gpu_seconds": 0.0, "llm": usage, "decision": "failed"}) + "\n")
    return results


def read(results, name):
    with open(os.path.join(results, name)) as fh:
        return json.load(fh)


def test_select_takes_the_best_kept_try_and_falls_back_to_b0(world):
    assert final_test.select("B2", world)[0]["run_id"] == "b2-try3"  # 0.90 was reverted, so it does not count
    row, why = final_test.select("B3", world)
    assert row["run_id"] == "b0-seed0" and "no kept try in B3" in why
    assert final_test.select("B0", world)[0]["run_id"] == "b0-seed0"  # lowest seed, not the luckiest
    with pytest.raises(SystemExit, match="no logbook"):
        final_test.select("B1", world)


def test_dry_run_scores_val_and_leaves_no_test_trace(world):
    final_test.main(["--dry-val"])
    rec = read(world, "dryrun_val_B2.json")
    assert rec["dry_run"] is True and rec["split"] == "val" and rec["scores"]["n_images"] == 2
    assert sorted(os.listdir(os.path.join(world, "dryrun_val_pred", "B2"))) == ["3.png", "4.png"]
    assert not os.path.exists(os.path.join(world, "test_exposure.jsonl"))
    assert not [f for f in os.listdir(world) if f.startswith("final_test")]
    with pytest.raises(SystemExit, match="final_test.py first"):
        make_results.main(["--figures", os.path.join(world, "figures")])  # a dry run is no test result


def test_test_is_scored_once_and_a_second_time_only_with_force(world):
    final_test.main([])
    rec = read(world, "final_test_B2.json")
    assert rec["dry_run"] is False and rec["split"] == "test" and rec["run_id"] == "b2-try3"
    assert [p["id"] for p in rec["scores"]["per_image"]] == ["5"]  # the test id, never train or val
    with open(os.path.join(world, "test_exposure.jsonl")) as fh:
        exposure = [json.loads(line) for line in fh]
    assert [(e["track"], e["run_id"], e["forced"]) for e in exposure] == [
        ("B0", "b0-seed0", False), ("B2", "b2-try3", False), ("B3", "b0-seed0", False)]
    assert exposure[1]["test_ids"] == ["5"] and exposure[1]["config"]["encoder"] == "resnet18"

    with pytest.raises(SystemExit, match="already scored"):
        final_test.main(["--track", "B2"])
    assert len(open(os.path.join(world, "test_exposure.jsonl")).readlines()) == 3
    final_test.main(["--track", "B2", "--force"])
    with open(os.path.join(world, "test_exposure.jsonl")) as fh:
        assert json.loads(fh.readlines()[-1])["forced"] is True


def test_missing_weights_stop_before_any_scoring(world):
    add_run(world, "B2", "b2-try4", 0.95, "keep", weights=False, **{"try": 4})
    with pytest.raises(SystemExit, match="weights.pt is missing"):
        final_test.main([])
    assert not os.path.exists(os.path.join(world, "test_exposure.jsonl"))  # B0 comes first and was not scored either
    assert not os.path.exists(os.path.join(world, "final_test_B0.json"))


def test_results_table_and_figures(world, tmp_path):
    final_test.main([])
    figures = tmp_path / "figures"
    make_results.main(["--figures", str(figures)])
    table = open(os.path.join(world, "results.md")).read()
    assert "| Measure | B0 | B2 | B3 |" in table and "DRY RUN" not in table
    b2 = read(world, "final_test_B2.json")["scores"]
    for line, cells in (("| IoU martensite |", [f"{b2['iou_martensite']:.4f}"]),
                        ("| tries |", ["2", "3", "2"]), ("| kept tries |", ["0", "2", "0"]),
                        ("| GPU minutes |", ["2.0", "3.0", "1.0"]), ("| LLM calls |", ["0", "9", "6"]),
                        ("| tokens in |", ["0", "3000", "2000"]), ("| LLM cost (USD) |", ["0.00", "0.75", "0.50"])):
        row = next(r for r in table.splitlines() if r.startswith(line))
        got = [c.strip() for c in row.split("|")[2:-1]]
        assert got == cells or (len(cells) == 1 and got[1] == cells[0]), row
    assert sorted(os.listdir(figures)) == ["cost_quality.png", "error_maps.png"]

    final_test.main(["--dry-val"])
    make_results.main(["--dry-val", "--figures", str(figures)])
    assert "DRY RUN" in open(os.path.join(world, "dryrun_val_results.md")).read()
    assert "dryrun_val_error_maps.png" in os.listdir(figures)
