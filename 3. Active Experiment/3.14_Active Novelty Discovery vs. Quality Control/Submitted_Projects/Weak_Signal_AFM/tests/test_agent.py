"""The microscope command for an AI agent, and the count of its scans against our fixed rules."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mexpsimu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import agent_microscope as scope
import agent_report as report
from novelty import ARTIFACT_KINDS
from regions_and_new_kinds import NEW_KINDS
from sampling import default_features
from twin import ArrayTwin

VOLTS = np.linspace(0, 1.25, 128)
CURVE = np.expm1(VOLTS / 0.3) / np.expm1(1.25 / 0.3) + 0.01
HEALTHY, WEAK = 14, 13  # scan 13 has a weak tip from reading 32 on, scan 14 has a healthy tip


def run(folder, scan, action, text=""):
    scope.main([str(scan), action, *([text] if text else [])], folder)


# ------------------------------------------------------------------------------------------- what can go wrong

def test_exactly_one_of_every_two_scans_gets_a_weak_tip():
    onsets = [scope.scene(scan).onset for scan in range(40)]
    assert all((a is None) != (b is None) for a, b in zip(onsets[::2], onsets[1::2]))
    assert all(11 <= onset <= 36 for onset in onsets if onset)


def test_the_twin_adds_all_nine_kinds():
    twin = scope.AnyKindTwin(ArrayTwin(np.ones((20, 20)), np.ones((20, 20))[..., None] * CURVE, VOLTS), rate=1.0, seed=1)
    for k in range(200):
        twin.measure(k // 20, k % 20)
    assert {kind for *_, kind in twin.log} == set(ARTIFACT_KINDS + NEW_KINDS) == set(scope.KINDS)


def test_the_same_scan_gives_the_same_readings_again():
    first, second = scope.scene(WEAK).twin, scope.scene(WEAK).twin
    assert all(np.array_equal(first.measure(20, col), second.measure(20, col)) for col in range(5, 30)) and first.log == second.log


# ------------------------------------------------------------------------------------------- the command

def test_start_takes_the_random_sites_that_the_fixed_rules_start_with(tmp_path, capsys):
    run(tmp_path, HEALTHY, "start")
    _, coords = default_features(scope.scene(HEALTHY).twin.overview(), 11)
    first = np.random.default_rng([500 + HEALTHY, 0]).choice(len(coords), 10, replace=False)
    assert scope.Scan(HEALTHY, tmp_path).state["sites"] == coords[first].tolist()
    assert "[40 measurements left]" in capsys.readouterr().out


def test_the_agent_never_sees_the_answer(tmp_path, capsys):
    run(tmp_path, WEAK, "start")
    for row in range(8, 40, 8):
        run(tmp_path, WEAK, "measure", f"{row},10 {row},20 {row},30 {row},40")
    run(tmp_path, WEAK, "map")
    shown = capsys.readouterr().out
    assert not any(word in shown for word in (*NEW_KINDS, "lost contact", "noise burst", "onset"))
    assert set(json.loads((tmp_path / f"scan_{WEAK:03d}.json").read_text())) == {"sites", "labels", "calls", "weak_from", "done"}


def test_a_reading_shows_value_expectation_shape_check_and_the_whole_curve(tmp_path, capsys):
    run(tmp_path, HEALTHY, "start"); capsys.readouterr()
    run(tmp_path, HEALTHY, "measure", "20,35")
    head, curve, left = capsys.readouterr().out.strip().splitlines()
    assert head.startswith("#11 (20,35) log10(current)=") and "model expected" in head and "shape check" in head
    assert len(curve.split("A: ")[1].split()) == 128 and left == "[39 measurements left]"


@pytest.mark.parametrize("action, text, why", [
    ("start", "", "Already started"), ("measure", "4,20", "5 to 44"), ("measure", "somewhere", "5 to 44"),
    ("measure", "9,9 9,10 9,11 9,12 9,13 9,14", "At most 5"), ("label", "3=strange", "NUMBER=LABEL"),
    ("label", "11=artifact", "NUMBER=LABEL"), ("finish", "done", "weak_from=NUMBER")])
def test_a_wrong_command_is_refused_and_changes_nothing(tmp_path, action, text, why):
    run(tmp_path, HEALTHY, "start")
    file = tmp_path / f"scan_{HEALTHY:03d}.json"
    before = file.read_text()
    with pytest.raises(SystemExit, match=why):
        run(tmp_path, HEALTHY, action, text)
    assert file.read_text() == before


def test_nothing_can_be_measured_before_the_start(tmp_path):
    for action, text in (("measure", "20,20"), ("map", ""), ("finish", "weak_from=none")):
        with pytest.raises(SystemExit, match="Start the scan first"):
            run(tmp_path, HEALTHY, action, text)


def test_a_repeated_site_costs_a_measurement_and_fifty_is_the_end(tmp_path):
    run(tmp_path, HEALTHY, "start")
    for _ in range(8):
        run(tmp_path, HEALTHY, "measure", "20,35 " * 5)
    assert len(scope.Scan(HEALTHY, tmp_path).values) == 50
    with pytest.raises(SystemExit, match="0 measurements left"):
        run(tmp_path, HEALTHY, "measure", "20,35")


def test_readings_labelled_artifact_or_weak_stay_out_of_the_map(tmp_path):
    run(tmp_path, HEALTHY, "start")
    everything = scope.Scan(HEALTHY, tmp_path).predict()[0]
    run(tmp_path, HEALTHY, "label", "1=artifact 2=weak 3=novelty 4=normal")
    scan = scope.Scan(HEALTHY, tmp_path)
    assert scan.kept() == [2, 3, 4, 5, 6, 7, 8, 9] and not np.allclose(scan.predict()[0], everything)


def test_a_finished_scan_is_closed(tmp_path):
    run(tmp_path, HEALTHY, "start")
    run(tmp_path, HEALTHY, "finish", "2=artifact weak_from=7")
    state = scope.Scan(HEALTHY, tmp_path).state
    assert state["done"] and state["weak_from"] == 7 and state["labels"] == {"2": "artifact"}
    with pytest.raises(SystemExit, match="finished"):
        run(tmp_path, HEALTHY, "measure", "20,20")


# ------------------------------------------------------------------------------------------- the count

def test_the_count_on_a_small_example():
    """Six readings; the tip is weak from number 5 on. Reading 4 is an instrument check and is not counted."""
    region = np.zeros((10, 10), bool); region[0, :3] = True
    row = report.count(kinds=["spike", "hum", None, None, "leak", None], out=[True, False, True, True, True, False],
                       reference=[False, False, False, True, False, False], novel=[False, True, False, False, False, False],
                       sites=[(5, 5), (0, 1), (0, 2), (5, 5), (6, 6), (7, 7)], onset=5, masks={"given": region})
    assert (row["planned_caught"], row["planned"], row["other_caught"], row["other"]) == (1, 1, 1, 2)
    assert (row["other_caught_before"], row["other_before"]) == (0, 1)  # the leak came after the tip had become weak
    assert (row["real_lost"], row["real"]) == (1, 1)  # reading 3; reading 6 is real too, but from the weak tip
    assert (row["weak_kept"], row["weak"]) == (1, 1)
    assert (row["regions"], row["novel_elsewhere"]) == (0, 0)  # the novelty call in the region is an artifact


def test_every_saved_scan_is_finished_and_used_only_the_allowed_actions():
    for scan in (*report.FIRST, *report.NEW):
        state = scope.Scan(scan).state
        assert state["done"] and 10 <= len(state["sites"]) <= 50 and state["calls"][0] == ["start", ""]
        assert {action for action, _ in state["calls"]} <= {"start", "measure", "map", "label", "finish"}


@pytest.mark.parametrize("scan", [1, WEAK, HEALTHY])
def test_the_saved_scans_give_the_saved_numbers_again(scan):
    saved = {row["who"]: row for row in report.load() if int(row["scan"]) == scan}
    for who, again in (("agent", report.agent(scan)), ("rules", report.rules(scan))):
        assert saved[who].keys() == again.keys()
        for key, value in again.items():
            assert saved[who][key] == str(value) or float(saved[who][key]) == pytest.approx(value, abs=1e-5), (who, key)


def test_the_published_numbers():
    total = lambda who, scans, *keys: [sum(int(row[key]) for row in report.pick(report.load(), who, scans)) for key in keys]
    assert total("agent", report.NEW, "other_caught", "other", "planned_caught", "planned", "real_lost", "real") == [41, 42, 42, 42, 0, 808]
    assert total("rules", report.NEW, "other_caught", "other", "planned_caught", "planned", "real_lost", "real") == [18, 35, 34, 35, 73, 780]
    assert total("rules", report.NEW, "lost_at_stop") == [73]
    assert total("agent", report.NEW, "other_caught_before", "other_before") == [34, 35]
    assert total("rules", report.NEW, "other_caught_before", "other_before") == [17, 34]
    assert total("agent", report.NEW, "shape_ok_caught", "shape_ok") == [21, 22]  # other kinds that our shape check calls ok
    assert total("agent", report.FIRST, "other_caught", "other") == [21, 32]
    assert total("rules", report.FIRST, "other_caught", "other") == [11, 27]
    assert total("rules", report.MORE, "other_caught", "other", "real_lost", "real") == [203, 411, 845, 6291]


def test_the_page_shows_the_table_of_the_script():
    page = (Path(report.ROOT) / "docs" / "agent.md").read_text(encoding="utf-8")
    for scans in (report.FIRST, report.NEW):
        assert report.table(report.load(), scans) in page
