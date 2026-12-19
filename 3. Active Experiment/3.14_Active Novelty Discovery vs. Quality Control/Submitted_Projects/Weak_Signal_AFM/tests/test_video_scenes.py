"""The other scenes of the video: numbers come from the results, and each appears with its sentence."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mexpsimu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import video_scene2
import video_scenes as video

README = (video.ROOT / "README.md").read_text(encoding="utf-8")


def words_at(name, second):
    """Every text the viewer can read at this second of the voice."""
    from matplotlib import pyplot, text

    scene = video.FILMS[name]
    fig = scene.draw(scene.progress(second))
    found = [w.get_text() for w in fig.findobj(text.Text) if w.get_visible() and (w.get_alpha() is None or w.get_alpha() > 0.5)]
    pyplot.close(fig)
    return " | ".join(found)


def test_the_numbers_are_the_ones_in_the_voice_over():
    n = video.numbers()
    assert (n["caught"], n["added"], n["thrown"], n["normal"]) == (990, 1076, 3, 18924)
    assert round(100 * n["caught"] / n["added"]) == 92
    assert (n["normal_shape_caught"], n["normal_shape_added"]) == (175, 1060)
    assert (n["earlier_caught"], n["earlier_added"]) == (228, 1076)  # the better of the two limits we tried
    assert (n["other_caught"], n["other_added"]) == (443, 1160)
    assert round(100 * (1 - n["thrown"] / n["thrown_before"])) == 98
    assert n["caught_before"] - n["caught"] == 51
    assert [n["confirmed"][z] for z in (2.5, 3.0)] == [243, 216] and [n["elsewhere"][z] for z in (2.5, 3.0)] == [219, 141]
    assert [round(n["error"][key], 3) for key in ((0.7, "local"), (0.7, "adaptive"), (0.1, "local"), (0.1, "adaptive"))] == [0.818, 0.835, 2.090, 0.966]
    assert n["warned"] == n["stopped"] == n["scans"] == 80
    assert (n["pto_before"], n["pto_after"], n["pto_normal"]) == (624, 36, 2859)
    assert (n["agent_caught"], n["agent_added"], n["rules_caught"], n["rules_added"], n["agent_scans"]) == (41, 42, 18, 35, 24)


def test_the_two_numbers_without_a_results_file_are_in_the_readme():
    n = video.numbers()
    assert f"Without it, {n['thrown_before']} normal curves" in README
    assert f"({n['caught']} instead of {n['caught_before']:,})" in README


def test_the_scenes_follow_each_other_without_a_gap():
    parts = [(s.start, s.end) for s in video.SCENES.values()]
    parts.append((video_scene2.AUDIO_START, video.SCENES["scene3"].start))
    parts.sort()
    assert all(before[1] == after[0] for before, after in zip(parts, parts[1:]))
    assert video_scene2.AUDIO_START + video_scene2.still_from() <= video.SCENES["scene3"].start
    agent = video.FILMS["agent"]  # goes in before the closing card, with its own recording
    assert parts[-1][1] - parts[0][0] + agent.end - agent.start <= 150  # the form allows 2 to 3 minutes at most


@pytest.mark.parametrize("name", video.FILMS)
def test_every_scene_is_still_before_the_cut(name):
    scene = video.FILMS[name]
    assert all(scene.start <= at and at + lasts <= scene.end for at, lasts in scene.moments.values())


@pytest.mark.parametrize("name, words, early, late", [
    ("scene1", "2.1 pA", 2.2, 5.0), ("scene1", "2.2 pA", 5.2, 7.6), ("scene1", "Which one is it?", 5.2, 7.65),
    ("scene3", "92%", 28.4, 30.0), ("scene3", "990 of 1,076", 28.4, 31.9), ("scene3", "of the four kinds", 28.4, 31.9),
    ("scene3", "Closest earlier rule", 28.4, 31.9), ("scene3", "21%", 28.4, 31.9),
    ("scene3", "other kinds of artifact: 38% caught", 28.4, 31.9),
    ("scene3", "normal shape: 17% caught", 28.4, 31.9), ("scene3", "180", 31.9, 33.5),
    ("scene3", "98% fewer", 33.5, 37.3), ("scene3", "51 fewer", 38.6, 42.0),
    ("scene4", "216 → 243", 43.5, 46.0), ("scene4", "141 → 219", 46.0, 49.2), ("scene4", "We kept 3", 49.3, 52.0),
    ("scene5", "The neighbors agree", 54.6, 57.3), ("scene5", "11%", 61.8, 65.2), ("scene5", "9%", 61.8, 65.2),
    ("scene5", "Stopped at measurement 20", 65.4, 69.2),
    ("scene6", "warned", 72.4, 75.7), ("scene6", "0.835", 77.5, 79.2), ("scene6", "stopped", 81.1, 84.0), ("scene6", "0.966", 81.4, 85.7),
    ("scene7", "624", 92.0, 94.5), ("scene7", "36", 94.0, 96.4), ("closing", "real microscope", 97.6, 98.6), ("closing", "We add", 97.6, 98.6),
    ("agent", "did not plan for", 0.0, 4.0), ("agent", "Claude", 4.6, 9.4), ("agent", "41 of 42", 10.0, 13.1), ("agent", "18 of 35", 13.7, 16.3),
    ("agent", "The final map is not clearly better", 13.7, 16.3), ("agent", "In 400 scans, our fixed rules caught 38%", 0.0, 4.0),
])
def test_words_appear_with_their_sentence(name, words, early, late):
    assert words not in words_at(name, early)
    assert words in words_at(name, late)


def steady_moments():
    """Just before each change, and at the end: everything on screen has finished moving."""
    for name, scene in video.FILMS.items():
        finished = {at + lasts for at, lasts in scene.moments.values()}
        for second in sorted(finished):
            if not any(at < second < at + lasts for at, lasts in scene.moments.values()):
                yield pytest.param(name, second, id=f"{name}-{second:.1f}")


@pytest.mark.parametrize("name, second", list(steady_moments()))
def test_text_is_large_enough_stays_on_the_page_and_never_overlaps(name, second):
    from matplotlib import pyplot, text

    scene = video.FILMS[name]
    fig = scene.draw(scene.progress(second))
    fig.canvas.draw()
    words = [w for w in fig.findobj(text.Text) if w.get_visible() and w.get_text().strip(" ?") and (w.get_alpha() is None or w.get_alpha() > 0.05)]
    boxes = [(w.get_text(), w.get_window_extent()) for w in words]
    for said, box in boxes:
        assert 30 <= box.x0 and box.x1 <= 1890 and 10 <= box.y0 and box.y1 <= 1070, said
    for (one, a), (two, b) in itertools.combinations(boxes, 2):
        assert not (min(a.x1, b.x1) - max(a.x0, b.x0) > 2 and min(a.y1, b.y1) - max(a.y0, b.y0) > 2), (one, two)
    assert min(w.get_fontsize() * 100 / 72 for w in words) >= 36
    pyplot.close(fig)


def test_the_two_low_curves_look_the_same():
    insulating, weak = (video.low_currents()[key] for key in ("insulating", "weak"))
    assert insulating == pytest.approx(2.1, abs=0.05) and weak == pytest.approx(2.2, abs=0.05)


def test_the_weak_tip_example_is_the_one_in_the_summary():
    local, checked, guard = video.weak_tip()
    assert (len(local.roles), int(local.used[14:].sum()), guard.alarm) == (50, 36, 20)
    assert not checked.used[14:].any()  # nothing measured with the weak tip is left in the map
    assert [local.decisions[k] for k in (14, 15, 16)] == ["novelty"] * 3  # the neighbours agree, for the wrong reason
    ratios = [10 ** (after - before) for _, before, after in video.site_readings()]
    assert [round(100 * r) for r in ratios] == [11, 9]


def test_the_voltage_cycles_shown_were_thrown_away_before_and_kept_now():
    import novelty
    import transfer

    voltage, curve, period = video.cycles()
    assert novelty.check_shape(curve) is not None
    assert transfer.cyclic_check(voltage)(curve) is None
    assert len(curve) == 3 * period and np.allclose(voltage[:period], voltage[period:2 * period])


def test_the_agent_scan_on_screen_is_a_saved_one_and_its_marks_are_right():
    import agent_report

    sites, marks, added = video.agent_scan()[2:]
    assert video.AGENT_SCAN in agent_report.NEW and len(sites) == len(marks) == 50
    assert [k for k, mark in enumerate(marks) if mark == "artifact"] == [k for k, kind in enumerate(added) if kind]
    assert marks.count("artifact") == 6 and set(marks) == {"normal", "artifact", "novelty"}
    assert "scan 28" in words_at("agent", 9.4)
