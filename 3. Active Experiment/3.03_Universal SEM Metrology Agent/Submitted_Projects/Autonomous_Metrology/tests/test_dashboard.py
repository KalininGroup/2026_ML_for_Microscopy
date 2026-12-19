"""Dashboard reads only trace.jsonl; the shipped example must always render."""

import json
import os
import time
from pathlib import Path

import pytest

from microscopy import challenges, trace
from microscopy.dashboard import data
from microscopy.dashboard.data import EXAMPLE, list_traces, load, state_at

APP = Path(__file__).resolve().parents[1] / "src" / "microscopy" / "dashboard" / "app.py"


def test_example_trace_is_shipped_and_valid():
    events = load(EXAMPLE)
    assert len(events) > 20 and all(e["v"] == trace.SCHEMA_VERSION for e in events)
    assert EXAMPLE in list_traces()


def test_state_at_end_of_example():
    events = load(EXAMPLE)
    s = state_at(events, len(events) - 1, EXAMPLE.parent)
    assert s.image is not None and s.image.exists()
    assert {"align", "locate", "measure"} <= set(s.modules)
    assert s.ledger["writes"] > 0 and s.answer and "value" in s.answer
    assert s.controls  # cumulative `set` params


def test_state_tracks_approval_requests(tmp_path):
    tr = trace.MemoryTracer()
    tr.emit("agent", "approval_request", params={"answer": {"value": 1e-6}}, why="submit?")
    assert state_at(tr.events, 0, tmp_path).pending_approval is not None
    tr.emit("human", "approval", params={"approved": True})
    assert state_at(tr.events, 1, tmp_path).pending_approval is None


def test_app_renders_example_headless(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from microscopy.dashboard import data

    monkeypatch.setattr(data, "list_traces", lambda *a, **k: [EXAMPLE])
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    assert any("allowed settings changes" in m.value for m in at.markdown)


# ---- experimenter front end ------------------------------------------------------------------------------


def _ev(seq, module, action, t=0.0, params=None, confidence=None, ledger=None):
    return {"v": 1, "run_id": "r", "seq": seq, "t": t, "module": module, "action": action,
            "params": params or {}, "confidence": confidence, "why": "", "ledger": ledger or {}, "image": None}


@pytest.mark.parametrize("cid", challenges.challenge_ids())
@pytest.mark.parametrize("source", data.SOURCES)
@pytest.mark.parametrize("mode", data.MODES)
def test_run_command_is_always_a_dry_run(cid, source, mode):
    cmd = data.orchestrator_cmd(cid, 3, source, mode, python="py")
    assert cmd[:3] == ["py", "-m", "microscopy.orchestrator"]
    assert not data.FORBIDDEN_FLAGS & set(cmd)
    assert cmd[cmd.index("--challenge") + 1] == cid and cmd[cmd.index("--seed") + 1] == "3"
    assert cmd[cmd.index("--source") + 1] == source and cmd[cmd.index("--mode") + 1] == mode


@pytest.mark.parametrize("bad", [{"source": "live"}, {"mode": "--live"}, {"challenge": "--i-mean-it"},
                                 {"challenge": "nope"}])
def test_run_command_refuses_anything_else(bad):
    args = {"challenge": "um-asic-pad", "seed": 1, "source": "fake", "mode": "scripted"} | bad
    with pytest.raises(ValueError):
        data.orchestrator_cmd(**args)


def test_run_is_blocked_while_a_sandbox_run_is_going():
    assert data.run_blocked("sandbox", False, True)  # any tab's sandbox run blocks a second one
    assert data.run_blocked("fake", False, True) is None  # fake runs never touch the sandbox
    assert data.run_blocked("fake", True, False)  # one run at a time per tab
    assert data.run_blocked("sandbox", False, False) is None


def test_app_never_mentions_the_scored_flags():
    src = APP.read_text()
    assert "--live" not in src and "--i-mean-it" not in src and "i_mean_it" not in src


@pytest.mark.parametrize("value,unit,want", [
    (4.123e-7, "m", "412.3 nm"), (5.97502557762262e-05, "m", "59.75 µm"), (2.5e-3, "m", "2.5 mm"),
    (8e-9, "m", "8 nm"), (0.51234, "1", "0.5123"), (1.7, "1", "1.7"), (None, "m", "–"), (float("nan"), "m", "–"),
])
def test_format_value(value, unit, want):
    assert data.format_value(value, unit) == want


def test_challenge_of_run_dir_names():
    assert data.challenge_of("20261217-165910-um-asic-pad") == "um-asic-pad"
    assert data.challenge_of("20261217-165910-um-lens-pillar-diameter") == "um-lens-pillar-diameter"
    assert data.challenge_of("20261217-165910-um-asic-pad-LIVE") == "um-asic-pad"
    assert data.challenge_of("example") is None and data.challenge_of("20261217-165910-foo") is None


def test_timeline_keeps_judgements_of_pipeline_modules_only():
    events = [_ev(0, "instrument", "set", 0.1), _ev(1, "align", "probe", 0.2),
              _ev(2, "align", "result", 0.3, confidence=0.0), _ev(3, "instrument", "x", 0.4, confidence=0.5),
              _ev(4, "measure", "result", 1.5, confidence=0.8), _ev(5, "orchestrator", "decision", 1.6,
                                                                     confidence=0.8)]
    assert data.timeline(events) == [(0.3, "align", 0.0), (1.5, "measure", 0.8), (1.6, "orchestrator", 0.8)]
    assert data.timeline([]) == []


def test_stage_progress_walks_the_pipeline():
    ev = [_ev(0, "instrument", "set")]
    assert data.stage_progress([]).current is None
    assert data.stage_progress(ev).current == "align"
    ev.append(_ev(1, "align", "stage"))
    assert data.stage_progress(ev).current == "locate"
    ev += [_ev(2, "locate", "stage"), _ev(3, "measure", "stage")]
    p = data.stage_progress(ev)
    assert p.current == "submit" and p.done == ("align", "locate", "measure") and p.dry_run is None
    ev.append(_ev(4, "orchestrator", "decision", params={"answer": {"value": 1e-6}, "dry_run": True}))
    p = data.stage_progress(ev)
    assert p.done == ("align", "locate", "measure", "submit") and p.dry_run is True and not p.submitted


def test_stage_progress_agent_run():
    ev = [_ev(0, "agent", "llm_call")]
    p = data.stage_progress(ev)
    assert p.stages == ("agent", "submit") and p.current == "agent"


def test_example_trace_reads_in_plain_units():
    events = load(EXAMPLE)
    value, _conf = data.final_answer(events)
    assert value is not None and data.format_value(value).endswith(("nm", "µm", "mm"))
    assert data.stage_progress(events).current == "submit" or "submit" in data.stage_progress(events).done
    assert data.timeline(events)


def test_truth_and_error():
    assert data.truth_of([_ev(0, "measure", "result", params={"answer": {"value": 1.0}})]) is None
    ev = [_ev(0, "orchestrator", "truth", params={"truth": {"value": 4e-7}})]
    assert data.truth_of(ev) == 4e-7
    assert data.truth_of([_ev(0, "orchestrator", "truth", params={"truth": 2.0})]) == 2.0
    assert data.rel_error(4.04e-7, 4e-7) == pytest.approx(0.01)
    assert data.rel_error(None, 4e-7) is None and data.rel_error(1.0, None) is None


def _write_trace(run_dir, events):
    run_dir.mkdir(parents=True)
    (run_dir / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return run_dir / "trace.jsonl"


def test_find_new_trace_picks_the_run_that_started_after_the_press(tmp_path):
    old = _write_trace(tmp_path / "20261217-100000-um-asic-pad", [_ev(0, "align", "probe")])
    os.utime(old, (time.time() - 100, time.time() - 100))
    other = _write_trace(tmp_path / "20261217-100001-um-lens-diameter", [_ev(0, "align", "probe")])
    before, since = {old, other}, time.time() - 1
    assert data.find_new_trace("um-asic-pad", before, since, tmp_path) is None
    new = _write_trace(tmp_path / "20261217-100105-um-asic-pad", [_ev(0, "align", "probe")])
    _write_trace(tmp_path / "20261217-100106-um-asic-m1-width", [_ev(0, "align", "probe")])
    assert data.find_new_trace("um-asic-pad", before, since, tmp_path) == new


def test_history_rows(tmp_path):
    ledger = {"elapsed_s": 3.2, "writes": 4}
    done = _write_trace(tmp_path / "20261217-100000-um-lens-diameter", [
        _ev(0, "align", "stage", 0.1, confidence=0.0),
        _ev(1, "orchestrator", "truth", 0.1, params={"truth": {"value": 4.0e-5}}),
        _ev(2, "measure", "result", 3.0, params={"answer": {"value": 4.04e-5}}, confidence=0.7, ledger=ledger),
        _ev(3, "orchestrator", "decision", 3.1, params={"answer": {"value": 4.04e-5}, "dry_run": True},
            confidence=0.7)])
    data.write_launch(done.parent, challenge="um-lens-diameter", seed=2, source="fake", mode="scripted")
    half = _write_trace(tmp_path / "20261217-100500-um-pic-grating-duty", [
        _ev(0, "measure", "result", 1.0, params={"answer": {"value": 0.4312}}, confidence=0.5)])
    _write_trace(tmp_path / "harness-x" / "um-asic-pad-s1-fake" / "measure", [_ev(0, "measure", "result")])
    rows = {r["run"]: r for r in data.history(tmp_path)}
    assert set(rows) == {done.parent.name, half.parent.name}  # harness cases are not runs
    r = rows[done.parent.name]
    assert (r["challenge"], r["seed"], r["source"], r["mode"]) == ("um-lens-diameter", 2, "fake", "scripted")
    assert r["answer"] == "40.4 µm" and r["confidence"] == 0.7 and r["time_s"] == 3.2
    assert r["error_pct"] == pytest.approx(1.0) and r["pass"] is True and r["status"] == "done"
    h = rows[half.parent.name]
    assert h["answer"] == "0.4312" and h["seed"] is None and h["error_pct"] is None and h["status"] == "incomplete"
    assert data.EXAMPLE not in {x["path"] for x in rows.values()}


def test_app_renders_history_and_run_panel(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    from microscopy.dashboard import data as d

    monkeypatch.setattr(d, "list_traces", lambda *a, **k: [EXAMPLE])
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    assert any(b.label == "Start run" for b in at.sidebar.button)
    assert at.sidebar.selectbox[0].value == "um-lens-diameter"
    assert {r.label for r in at.sidebar.radio} == {"3 · Microscope", "4 · Who drives"}
    assert {b.label for b in at.sidebar.button} == {"Start run", "Test on 4 samples"}
    assert [m.label for m in at.metric] == ["Answer"]  # one primary number, the rest in sentences
    for view in ("History", "Learn"):
        at.session_state["view"] = view
        at.run()
        assert not at.exception, at.exception
    assert any("Glossary" in h.value for h in at.subheader)


def test_theme_reload_url_keeps_trace_and_view(tmp_path):
    run = _write_trace(tmp_path / "20261217-100000-um-asic-pad", [_ev(0, "align", "probe")])
    key = data.trace_key(run, tmp_path)
    assert key == "20261217-100000-um-asic-pad" and data.trace_key(EXAMPLE, tmp_path) == "example"
    assert data.trace_from_key(key, [EXAMPLE, run], tmp_path) == run
    assert data.trace_from_key("example", [EXAMPLE, run], tmp_path) == EXAMPLE
    assert data.trace_from_key("gone", [run], tmp_path) is None and data.trace_from_key(None, [run], tmp_path) is None
    assert data.theme_query(True, key, "History") == \
        "?embed_options=dark_theme&trace=20261217-100000-um-asic-pad&view=History"
    assert data.theme_query(False) == "?embed_options=light_theme"


# ---- plain language + repeatability tests ----------------------------------------------------------------

def test_activity_reads_as_a_story():
    events = [_ev(0, "instrument", "set"), {**_ev(1, "align", "autofocus", 1.0), "why": "moved -295 um to sharp"},
              {**_ev(2, "locate", "result", 2.0, confidence=0.0), "why": "found the pad"},
              {**_ev(3, "locate", "stage", 2.0, confidence=0.0), "why": "found the pad"},
              {**_ev(4, "human", "approval", 3.0), "why": "ok"}]
    steps = data.activity(events)
    assert [(s["module"], s["text"]) for s in steps] == [("align", "moved -295 µm to sharp"),
                                                          ("locate", "found the pad")]
    assert all(m in data.STAGE_INFO for m in data.STAGE_MODULES)  # every module a step can come from has a name


def test_example_trace_story_and_units():
    steps = data.activity(load(EXAMPLE))
    assert steps and all(s["text"] for s in steps)
    assert data.plain("width 12um, 3 um") == "width 12 µm, 3 µm" and data.plain("umbrella") == "umbrella"
    assert data.plain("wobble_px: 10.9 -> 0.0 px") == "beam wobble (aperture alignment): 10.9 -> 0.0 px"


@pytest.mark.parametrize("c,want", [(None, "not stated"), (0.0, "low"), (0.3, "low"), (0.5, "medium"),
                                    (0.8, "medium"), (0.9, "high")])
def test_confidence_words(c, want):
    assert data.confidence_words(c) == want


def test_field_of_view_and_scale_bar():
    assert data.field_of_view({"params": {"mag": 1000.0}}) == pytest.approx(127e-6)  # hfw = 0.127 / mag
    assert data.field_of_view({"params": {}}) is None and data.field_of_view(None) is None
    length, px, text = data.scale_bar(127e-6, 512)
    assert length == pytest.approx(20e-6) and text == "20 µm" and px == round(20 / 127 * 512)
    assert data.scale_bar(1.27e-3, 512)[2] == "200 µm" and data.scale_bar(6e-7, 512)[2] == "100 nm"


def test_display_unit():
    assert data.display_unit(4.1e-5) == ("µm", 1e-6) and data.display_unit(3e-9) == ("nm", 1e-9)
    assert data.display_unit(0.43, "1") == ("no unit", 1.0)


def test_trace_labels(tmp_path):
    run = _write_trace(tmp_path / "20261217-170528-um-lens-diameter", [_ev(0, "align", "probe")])
    bench = _write_trace(tmp_path / "harness-x" / "case" / "measure", [_ev(0, "align", "probe")])
    assert data.trace_label(run, tmp_path) == "17 Dec 17:05:28 · um-lens-diameter"
    assert data.trace_label(bench, tmp_path) == "benchmark · harness-x/case/measure"
    assert data.trace_label(EXAMPLE, tmp_path).startswith("example run")


def test_test_seeds_skip_holdout():
    assert data.test_seeds(1) == [1, 2, 3, 4]
    assert data.test_seeds(3) == [3, 4, 6, 7]
    assert all(s % 5 for s in data.test_seeds(5, n=10))


def _row(batch, seed, value, challenge="um-lens-diameter", err=None, tol=0.01):
    return {"batch": batch, "seed": seed, "value_si": value, "answer": data.format_value(value),
            "challenge": challenge, "source": "fake", "mode": "scripted", "error_pct": err,
            "pass": None if err is None else abs(err) <= 100 * tol}


def test_sample_test_without_truth_says_it_cannot_be_checked():
    # Real numbers from seeds 1-4 of um-lens-diameter: the samples differ (true 43.75 ... 76.26 µm).
    rows = [_row("b", s, v) for s, v in zip((1, 2, 3, 4), (43.9e-6, 42.73e-6, 75.04e-6, 76.5e-6), strict=True)]
    t = data.batch_summary(rows)[0]
    assert t["n"] == 4 and t["seeds"] == [1, 2, 3, 4] and t["answers"][0] == "43.9 µm"
    assert t["bias_pct"] is None and t["two_sigma_pct"] is None and t["errors_pct"] is None
    assert t["verdict"].startswith("can't be checked")  # never a repeatability verdict from different samples


def test_sample_test_with_truth_reports_bias_precision_and_passes():
    errs = (0.34, 3.84, 0.27, 0.31)  # the same four runs, against each sample's true value
    rows = [_row("b", s, v, err=e) for s, v, e in
            zip((1, 2, 3, 4), (43.9e-6, 42.73e-6, 75.04e-6, 76.5e-6), errs, strict=True)]
    t = data.batch_summary([*rows, _row(None, 9, 1.0)])[0]
    assert t["bias_pct"] == pytest.approx(1.19, abs=0.01) and t["two_sigma_pct"] == pytest.approx(3.53, abs=0.01)
    assert t["passed"] == "3 / 4" and t["verdict"] == "3 of 4 within tolerance" and t["tolerance_pct"] == 1.0
    good = [_row("g", s, 1e-6, err=0.1) for s in (1, 2)]
    assert data.batch_summary(good)[0]["verdict"] == "all within tolerance"


def test_sample_test_groups_by_batch():
    out = {b["batch"] for b in data.batch_summary([_row("a", 1, 1e-6), _row("b", 1, 1e-6), _row(None, 1, 1e-6)])}
    assert out == {"a", "b"}


def test_history_row_carries_the_test_batch(tmp_path):
    run = _write_trace(tmp_path / "20261217-100000-um-lens-diameter", [_ev(0, "align", "probe")])
    data.write_launch(run.parent, challenge="um-lens-diameter", seed=1, source="fake", mode="scripted", batch="b7")
    assert data.history(tmp_path)[0]["batch"] == "b7"


def test_runs_are_listed_before_newer_benchmark_cases(tmp_path):
    import os
    run = _write_trace(tmp_path / "20261217-100000-um-lens-diameter", [_ev(0, "align", "probe")])
    case = _write_trace(tmp_path / "harness-x" / "um-asic-pad-s1-fake" / "measure", [_ev(0, "measure", "result")])
    os.utime(run, (1, 1))  # the harness case is newer, yet the page must open on the experiment
    found = data.list_traces(tmp_path)
    assert found.index(run) < found.index(case)
    assert found[-1] == data.EXAMPLE


def test_pct_text_is_blank_when_unknown():
    assert data.pct_text(None) == "" and data.pct_text(float("nan")) == ""
    assert data.pct_text(1.194) == "+1.19" and data.pct_text(-0.3) == "-0.30"
    assert data.pct_text(3.531, signed=False) == "3.53"


# ---- visual system ---------------------------------------------------------------------------------------
LIGHT_BG, DARK_BG = "#ffffff", "#171614"  # Streamlit's light and dark backgrounds


def test_accent_and_step_colours_meet_contrast_on_both_themes():
    assert data.contrast_ratio("#ffffff", data.ACCENT) >= 4.5  # button label on the accent
    for colour in [data.ACCENT, *(c for c, _ in data.STEP_STYLE.values())]:
        assert data.contrast_ratio(colour, LIGHT_BG) >= 3.0, colour  # WCAG 1.4.11 for graphics
        assert data.contrast_ratio(colour, DARK_BG) >= 3.0, colour
    styles = [data.STEP_STYLE[m] for m in ("align", "locate", "measure", "orchestrator")]
    assert len(set(styles)) == len(styles)  # each step of a scripted run looks different, not by colour alone
    assert len({shape for _, shape in styles}) == len(styles)


def test_streamlit_config_uses_the_same_accent():
    cfg = (APP.parents[3] / ".streamlit" / "config.toml").read_text()
    assert cfg.count(f'primaryColor = "{data.ACCENT}"') == 2  # [theme.light] and [theme.dark]


@pytest.mark.parametrize("value,want", [(2.16e-10, "2.16 × 10⁻¹⁰ C"), (1.4e-11, "1.4 × 10⁻¹¹ C"), (0.0, "0 C"),
                                        (9.996e-10, "1 × 10⁻⁹ C"), (float("nan"), "not known")])
def test_format_sci(value, want):
    assert data.format_sci(value, "C") == want


def test_no_em_dashes_in_dashboard_copy():
    for f in (APP, APP.with_name("data.py")):
        assert "\u2014" not in f.read_text(), f
