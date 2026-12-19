"""Offline tests for the survey mosaic and tile triage: synthetic tiles, fake client."""

from types import SimpleNamespace

import numpy as np

from autopilot import ledger as ledger_mod
from autopilot.router import Router
from autopilot.survey.mosaic import acquire_grid, grid_positions, stitch
from autopilot.survey.triage import counts_by_model, parse_label, png_data_uri, triage_tiles
from autopilot.survey.survey import overlay_figure


class FakeGridScope:
    name = "fake"

    def __init__(self):
        self.calls = []

    def set(self, **kw):
        self.calls.append(kw)

    def state(self):
        return {"stage_x_nm": 0.0, "stage_y_nm": 0.0}

    def acquire(self):
        return np.random.default_rng(len(self.calls)).random((16, 16))


def test_grid_positions_and_stage_moves():
    scope = FakeGridScope()
    pos = grid_positions(2, 3, 5.0, 7.0)
    assert pos == [(0.0, 0.0), (0.0, 5.0), (0.0, 10.0), (7.0, 0.0), (7.0, 5.0), (7.0, 10.0)]
    tiles = acquire_grid(scope, 2, 3, 5.0, 7.0, focus_offsets_nm=[0.0, 250.0], base_defocus_nm=-60.0)
    assert len(tiles) == 6
    assert scope.calls[0] == {"stage_x_nm": 0.0, "stage_y_nm": 0.0}
    assert scope.calls[1] == {"defocus_nm": -60.0}             # tile 0: offset 0
    assert scope.calls[3] == {"defocus_nm": -60.0 + 250.0}     # tile 1: offset 250
    assert scope.calls[5] == {"defocus_nm": -60.0}             # tile 2: offset 0 again


def test_stitch_averages_overlaps():
    tiles = [np.full((4, 4), float(i)) for i in range(4)]
    m = stitch(tiles, 2, 2, step_px=2)
    assert m.shape == (6, 6)
    assert m[0, 0] == 0.0                 # top-left corner: only tile 0
    assert m[2, 2] == (0 + 1 + 2 + 3) / 4  # four-way overlap centre
    assert m[0, 2] == (0 + 1) / 2          # horizontal overlap of tiles 0 and 1


class FakeTriageClient:
    """triage role: odd tiles unclear+low confidence; judge role: always sharp 0.95."""

    def __init__(self):
        self.calls = []
        self.triage_calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        text = kwargs["messages"][0]["content"][0]["text"]
        if text.startswith("Look carefully"):
            body = '{"label": "sharp", "confidence": 0.95}'
            served = "fake-judge-model"
        else:
            unclear = self.triage_calls % 2 == 1
            self.triage_calls += 1
            body = ('{"label": "unclear", "confidence": 0.4}' if unclear
                    else '{"label": "blurry", "confidence": 0.9}')
            served = "fake-triage-model"
        return SimpleNamespace(
            model=served,
            usage=SimpleNamespace(prompt_tokens=50, completion_tokens=10),
            choices=[SimpleNamespace(message=SimpleNamespace(content=body))],
        )


def test_triage_escalates_unclear_tiles(tmp_path):
    led = ledger_mod.Ledger(tmp_path / "survey.jsonl")
    router = Router(led, client=FakeTriageClient(), prices={}, run_id="t-survey")
    tiles = [np.random.default_rng(i).random((32, 32)) for i in range(4)]
    results = triage_tiles(router, tiles, board="survey", confidence_floor=0.7)
    assert len(results) == 4
    escalated = [r for r in results if r["escalated"]]
    assert escalated and all(r["role"] == "vision_judge" and r["label"] == "sharp" for r in escalated)
    settled = [r for r in results if not r["escalated"]]
    assert settled and all(r["role"] == "triage" and r["label"] == "blurry" for r in settled)
    counts = counts_by_model(results)
    assert counts == {"fake-triage-model": len(settled), "fake-judge-model": len(escalated)}
    rows = ledger_mod.read(led.path)
    assert all(r["board"] == "survey" for r in rows)
    assert any(r["command"] == "triage:tile0" for r in rows)
    assert any(r["command"].startswith("judge:tile") for r in rows)


def test_parse_label_and_data_uri():
    assert parse_label('{"label": "Sharp", "confidence": 0.8}') == ("sharp", 0.8)
    assert parse_label("no json here") == ("unclear", 0.0)
    uri = png_data_uri(np.random.default_rng(0).random((16, 16)))
    assert uri.startswith("data:image/png;base64,")


def test_overlay_figure_smoke(tmp_path):
    tiles = [np.random.default_rng(i).random((16, 16)) for i in range(4)]
    mosaic = stitch(tiles, 2, 2, step_px=8)
    results = [
        {"tile": i, "label": "sharp" if i % 2 else "blurry", "confidence": 0.9,
         "role": "triage", "served_model": "fake-a" if i % 2 else "fake-b", "escalated": False}
        for i in range(4)
    ]
    fig = overlay_figure(mosaic, results, rows=2, cols=2, step_px=8, tile_h=16, tile_w=16)
    fig.savefig(tmp_path / "overlay.png", bbox_inches="tight")
    assert (tmp_path / "overlay.png").stat().st_size > 0
