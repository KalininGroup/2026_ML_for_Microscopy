"""Scene 2 of the video: the example run shows what the voice says, at the moment the voice says it."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mexpsimu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import video_scene2 as scene


@pytest.fixture(scope="module")
def run():
    return scene.example_run()


def inside(step):
    return step.low <= step.value <= step.high


def test_the_run_contains_every_check_the_voice_names(run):
    step = dict(enumerate(run.steps, 1))
    assert (step[3].decision, step[3].reason) == ("artifact", "noisy")  # "we check each curve's shape"
    assert all(inside(step[n]) and step[n].decision == "normal" for n in (11, 12, 13))  # "compare it with the prediction"
    assert not inside(step[14])  # "if a reading looks odd"
    assert [step[n].role for n in (15, 16)] == ["neighbour"] * 2 and inside(step[15]) and inside(step[16])  # "they disagree"
    assert step[17].pixel == step[14].pixel and inside(step[17])  # "we measure the original point again"
    assert (step[14].decision, step[14].reason) == ("artifact", "did not repeat")
    assert all(step[n].decision == "novelty" and not inside(step[n]) for n in (24, 25, 26))


def test_nothing_shown_is_a_mistake_of_the_checks(run):
    assert len(run.steps) == scene.LAST == 26
    assert all((step.added is not None) == (step.decision == "artifact") for step in run.steps)


def test_measurements_appear_in_order_and_with_their_sentence():
    times = [scene.MEASURED_AT[n] for n in range(1, scene.LAST + 1)]
    assert times == sorted(times)
    assert scene.shown(0.0) == 0
    assert scene.shown(2.3) == 10  # "a Gaussian process predicts": all ten are there
    assert scene.shown(8.5) == 13  # end of "compare it with the prediction"
    assert scene.shown(10.1) == 14  # end of "if a reading looks odd"
    assert scene.shown(12.1) == 16  # end of "we test nearby points"
    assert scene.shown(13.5) == 16  # "if they disagree": not measured again yet
    assert scene.shown(scene.VOICE_END) == scene.LAST


def test_an_odd_point_is_not_judged_before_its_check_is_finished(run):
    assert scene.mark(run, 14, scene.MEASURED_AT[14]) == "odd"
    assert scene.mark(run, 14, scene.MEASURED_AT[17] - 0.01) == "odd"
    assert scene.mark(run, 14, scene.VOICE_END) == "artifact"
    assert scene.mark(run, 24, scene.MEASURED_AT[26] - 0.01) == "odd"
    assert scene.mark(run, 24, scene.VOICE_END) == "novelty"


def test_the_map_never_knows_more_than_was_measured(run):
    for t in np.arange(0, scene.LENGTH, 0.1):
        assert scene.map_number(run, t) <= scene.shown(t)


def test_the_last_picture_stays_still_so_the_cut_can_be_moved():
    assert scene.LENGTH - scene.VOICE_END >= 2
    assert scene.still_from() <= scene.VOICE_END


def test_the_last_two_verdicts_stay_long_enough_to_read():
    cut = 25.2 - scene.AUDIO_START  # where scene 3 begins in the audio preview
    assert scene.MEASURED_AT[24] - scene.MEASURED_AT[17] >= 1.2 - 1e-9  # "It does not repeat: artifact"
    assert cut - scene.MEASURED_AT[26] >= 1.4 - 1e-9  # the orange stars, with the preview's short pause
    assert scene.LENGTH - scene.MEASURED_AT[26] >= 4  # and the film goes on, so the stars can be held longer


def test_the_map_on_screen_is_the_one_the_checks_used(run):
    assert max(run.maps) == 23  # measurements 24 to 26 were judged with this map; the loop tunes the next one later


@pytest.mark.parametrize("t", [1.2, 4.0, 6.0, 8.3, 9.8, 12.0, 14.4, 17.0])
def test_text_is_large_enough_and_stays_on_the_page(run, t):
    from matplotlib import pyplot, text

    fig = scene.draw(run, t)
    fig.canvas.draw()
    words = [w for w in fig.findobj(text.Text) if w.get_visible() and w.get_text().strip()]
    for word in words:
        box = word.get_window_extent()
        assert 0 <= box.x0 and box.x1 <= 1890 and 0 <= box.y0 and box.y1 <= 1080, word.get_text()
    sizes = {w.get_text(): w.get_fontsize() * 100 / 72 for w in words if w.get_text() != "?"}
    assert min(sizes.values()) >= 36, min(sizes, key=sizes.get)
    pyplot.close(fig)


def test_the_voice_keeps_the_pauses_that_the_recording_leaves_out():
    # The preview stores no sound at all between scenes. Joining the pieces would move the voice 0.9 s too early here.
    pytest.importorskip("av")
    sound = scene.voice(scene.ROOT / "docs" / "voiceover-preview.m4a")
    assert len(sound) == int(scene.LENGTH * scene.RATE)
    loudness = lambda start, end: np.abs(sound[int(start * scene.RATE):int(end * scene.RATE)]).max()
    speech = loudness(0.8, 2.0)
    assert loudness(0.0, 0.7) < 0.03 * speech  # before "From ten measurements"
    assert loudness(scene.VOICE_END + 0.1, 17.4) < 0.03 * speech  # the pause after "again."
    assert loudness(13.75, 15.8) > 0.3 * speech  # "we measure the original point again"
