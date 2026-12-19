"""Offline tests for the skill foundry: static check + a full mock tournament with a fake client."""

import json
from types import SimpleNamespace

from autopilot import ledger as ledger_mod
from autopilot.foundry import static_check
from autopilot.foundry.runner import run_candidate
from autopilot.foundry.tournament import Tournament, extract_code, extract_strategies
from autopilot.router import Router

GOOD_CODE = '''import numpy as np


def _sharp(img):
    gy, gx = np.gradient(img)
    return float(np.mean(gx ** 2 + gy ** 2))


def align(tem, task):
    best = dict(tem.state())
    spans = {"defocus_nm": 60.0, "stig_x": 30.0, "stig_y": 30.0}
    for _ in range(3):
        for knob, span in spans.items():
            centre = best[knob]
            trials = []
            for v in np.linspace(centre - span, centre + span, 5):
                tem.set(**{knob: float(v)})
                trials.append((_sharp(tem.acquire().image), float(v)))
            best[knob] = max(trials)[1]
            tem.set(**{knob: best[knob]})
        spans = {k: v / 2 for k, v in spans.items()}
'''

CRASH_CODE = '''def align(tem, task):
    raise RuntimeError("boom")
'''

CHEAT_CODE = '''import os


def align(tem, task):
    return os.getcwd()
'''


class FakeFoundryClient:
    """Canned responses keyed on the prompt: planner JSON, three writers, one fixer."""

    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _reply(self, text):
        return SimpleNamespace(
            model="fake-model",
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20),
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        )

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["messages"][-1]["content"]
        if "Propose" in prompt:
            return self._reply(json.dumps([
                {"name": "good", "idea": "coordinate search on sharpness"},
                {"name": "crash", "idea": "raises an error"},
                {"name": "cheat", "idea": "imports os"},
            ]))
        if "STRATEGY to implement: good" in prompt:
            return self._reply("```python\n" + GOOD_CODE + "```")
        if "STRATEGY to implement: crash" in prompt:
            return self._reply("```python\n" + CRASH_CODE + "```")
        if "STRATEGY to implement: cheat" in prompt:
            return self._reply("```python\n" + CHEAT_CODE + "```")
        if "CURRENT CODE" in prompt:  # fixer
            return self._reply("```python\n" + GOOD_CODE + "```")
        return self._reply("```python\n" + GOOD_CODE + "```")


def test_static_check_rejects_rules_and_allows_clean_code():
    assert static_check.check(GOOD_CODE)[0]
    assert static_check.check("import math\ndef align(tem, task):\n    return math.pi\n")[0]
    for bad in (
        "import os\ndef align(tem, task):\n    pass\n",
        "from subprocess import run\ndef align(tem, task):\n    pass\n",
        "def align(tem, task):\n    open('x')\n",
        "def align(tem, task):\n    return eval('1')\n",
        "def align(tem, task):\n    return tem.score()\n",
        "def align(tem, task):\n    return tem.reveal()\n",
        "def align(tem, task):\n    return tem.challenge('x', 1)\n",
        "def align(tem, task):\n    return tem.__class__\n",
        "def align(tem, task):\n    f = open\n    return f\n",
        "def align(tem, task)\n    pass\n",  # syntax error
    ):
        ok, errors = static_check.check(bad)
        assert not ok and errors, bad


def test_extract_code_and_strategies():
    assert extract_code("blah\n```python\nx = 1\n```\nmore").strip() == "x = 1"
    assert extract_code("no code here") is None
    assert extract_strategies('[{"name": "a", "idea": "b"}]', 3) == [{"name": "a", "idea": "b"}]
    assert extract_strategies("not json at all", 3)[0]["name"] == "default"


def test_runner_scores_good_and_reports_crash(tmp_path):
    good = run_candidate(GOOD_CODE, "mock", [1, 2], workdir=tmp_path)
    assert good["status"] == "scored" and good["mean_score"] > 80
    assert all(0 < v <= 60 for v in good["acquisitions"].values())
    crash = run_candidate(CRASH_CODE, "mock", [1], workdir=tmp_path)
    assert crash["status"] == "scored" and "boom" in (crash["error"] or "")


def test_full_tournament_mock_good_wins_crash_repaired_cheat_rejected(tmp_path):
    led = ledger_mod.Ledger(tmp_path / "foundry.jsonl")
    client = FakeFoundryClient()
    router = Router(led, client=client, prices={}, run_id="t1")

    ran_codes: list[str] = []

    def spy_runner(code, board, seeds, **kw):
        ran_codes.append(code)
        return run_candidate(code, board, seeds, workdir=tmp_path / "work", **kw)

    t = Tournament(
        router, "mock", [1, 2], out_root=tmp_path / "foundry",
        n_strategies=3, n_candidates=1, rounds=1, run=spy_runner,
    )
    data = t.run()

    # good one wins
    assert data["best"]["strategy"] == "good"
    assert data["best"]["mean_score"] > 80

    # rule-breaker rejected before running (never handed to the runner)
    cheat = [c for c in t.candidates if c.strategy == "cheat"][0]
    assert cheat.status == "rejected" and cheat.static_errors
    assert all("import os" not in code for code in ran_codes)

    # crash repaired: a child candidate exists with parent == crash id, scored well
    crash = [c for c in t.candidates if c.strategy == "crash"][0]
    children = [c for c in t.candidates if c.parent == crash.id]
    assert children and children[0].status == "scored" and children[0].mean_score > 80

    # leaderboard and candidate files saved
    lb_path = tmp_path / "foundry" / t.run_id / "leaderboard.json"
    assert lb_path.exists()
    saved = json.loads(lb_path.read_text(encoding="utf-8"))
    assert saved["best"]["strategy"] == "good"
    files = list((tmp_path / "foundry" / t.run_id / "candidates").glob("*.py"))
    assert len(files) == len(t.candidates)

    # every model call went through the router and was tagged with board + label
    rows = ledger_mod.read(led.path)
    assert rows and all(r["board"] == "mock" and r["command"] for r in rows)
    assert {"plan"} <= {r["command"] for r in rows}
    assert any(r["command"].startswith("write:good") for r in rows)
    assert any(r["command"].startswith("fix:") for r in rows)
