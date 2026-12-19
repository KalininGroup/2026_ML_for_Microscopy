"""bench.eval: summary, paired difference, worker count. Pure functions, no harness, no processes."""
import pytest

from bench import eval as ev


def ep(task, seed, score, status="done", rms=500.0):
    return {"task": task, "seed": seed, "status": status, "instrument_time_s": 40.0, "wall_time_s": 100.0,
            "n_frames": 7, "score": {"score": score, "in_focus_fraction": 0.99, "height_rms_nm": rms}}


def test_failed_episode_counts_as_zero():
    infos = [ep("S2-a", 800, 0.2), ep("S2-a", 801, 0.4), ep("S2-a", 802, None, status="failed")]
    s = ev.summarize(infos, ["S2-a"], [800, 801, 802])
    t = s["tasks"]["S2-a"]
    assert t["failed"] == 1 and t["min"] == 0.0
    assert t["mean"] == pytest.approx(0.2)
    assert t["height_rms_nm"] == pytest.approx(500.0)        # factors from the finished episodes only


def test_missing_episode_counts_as_zero():
    s = ev.summarize([ep("S2-a", 800, 0.3)], ["S2-a"], [800, 801])
    assert s["tasks"]["S2-a"]["mean"] == pytest.approx(0.15) and s["tasks"]["S2-a"]["failed"] == 1


def test_family_score_is_mean_of_task_means():
    tasks = ["S2-a", "S2-b", "S2-c", "S2-d"]
    infos = [ep(t, s, v) for t, v in zip(tasks, (0.2, 0.3, 0.0, 0.1)) for s in (800, 801)]
    s = ev.summarize(infos, tasks, [800, 801])
    assert s["family"]["S2"] == pytest.approx(0.15)
    assert s["episodes"]["S2-b/801"] == pytest.approx(0.3)


def test_paired_difference():
    tasks = ["S2-a", "S2-b"]
    base = ev.summarize([ep(t, s, 0.1) for t in tasks for s in (800, 801, 802)], tasks, [800, 801, 802])
    new = ev.summarize([ep(t, s, 0.1 + 0.01 * (s - 799)) for t in tasks for s in (800, 801, 802)], tasks,
                       [800, 801, 802])
    d = ev.paired(new, base)
    assert d["S2-a"]["n"] == 3 and d["S2-a"]["diff"] == pytest.approx(0.02)
    assert d["S2"]["n"] == 3                                   # per seed, the two tasks of a specimen averaged
    assert d["S2"]["diff"] == pytest.approx(0.02) and d["S2"]["se"] == pytest.approx(0.01 / 3 ** 0.5)


def test_default_workers(monkeypatch):
    monkeypatch.setattr(ev, "total_ram_gb", lambda: 13.0)
    monkeypatch.setattr(ev.os, "cpu_count", lambda: 32)
    assert ev.default_workers() == 3
    monkeypatch.setattr(ev, "total_ram_gb", lambda: 2000.0)       # a big shared machine: the cores limit it
    monkeypatch.setattr(ev.os, "cpu_count", lambda: 192)
    assert ev.default_workers() == 24
    monkeypatch.setattr(ev, "total_ram_gb", lambda: 4.0)
    assert ev.default_workers() == 1


def test_markdown_has_the_family_score():
    infos = [ep("S2-a", 800, 0.25)]
    s = ev.summarize(infos, ["S2-a"], [800])
    meta = {"solver": "x", "seeds_name": "val-fast", "git_commit": "abc", "n_episodes": 1, "workers": 1,
            "batch_wall_s": 10.0, "params": {}}
    md = ev.markdown(meta, s, None)
    assert "S2 score" in md and "0.2500" in md and "| S2-a |" in md
