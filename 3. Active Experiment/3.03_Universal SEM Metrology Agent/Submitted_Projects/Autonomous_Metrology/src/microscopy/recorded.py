"""Settings recorded in an earlier run of the same challenge, for a warm start.

WHY: the track is the same for every operator (organisers' guide, "Challenges, runs and the clock"), so the column
knobs and the focus that one run found are probably right for the next run of that challenge on another key. Setting
them in one write replaces about 19 requests of alignment and 11 focus images. "Probably" is not "surely", so nothing
here is trusted blindly: align_column(start=...) reads the meters after the write and aligns as usual if they are off.

Off unless config.USE_RECORDED_SETTINGS is set. The table is data/recorded_settings.json (see its _source and _note).
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

from microscopy import config

TABLE = Path(__file__).with_name("data") / "recorded_settings.json"


@cache
def _table() -> dict:
    return json.loads(TABLE.read_text())["challenges"] if TABLE.exists() else {}


def settings(challenge_id: str) -> dict | None:
    """Recorded settings for this challenge, or None when the warm start is off or nothing was recorded.

    Keys: column (gtX..scY), focus (m), beam (hv, detector), target ({"x", "y"} in m), target_verified (the server
    accepted the value measured there).
    """
    if not config.USE_RECORDED_SETTINGS:
        return None
    return _table().get(challenge_id)
