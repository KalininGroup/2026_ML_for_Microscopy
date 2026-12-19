"""Read-only check before a scored run: what each operator key has left, per challenge.

    uv run python scripts/preflight_scored.py                      # SEMTWIN_KEY
    uv run python scripts/preflight_scored.py SEMTWIN_KEY2 SEMTWIN_KEY3

Calls only GET endpoints (the challenge track and the open sessions). It never starts a challenge, never submits
and never prints a key. A challenge is free for a key when `attempts_left` is 1 and no run was started on it.
"""

from __future__ import annotations

import os
import sys

from microscopy import challenges
from microscopy.instrument.client import client, retry_setup


def rows(key_name: str) -> tuple[list[dict], list[str]]:
    """(track entries for this key, challenge ids of its open scored sessions)."""
    os.environ["SEMTWIN_KEY_NAME"] = key_name
    c = client()
    track = retry_setup(c.challenges, "list challenges")
    open_runs = [s.challenge["id"] if isinstance(s.challenge, dict) else str(s.challenge)
                 for s in retry_setup(c.sessions, "list sessions") if s.challenge is not None]
    return track, open_runs


def main(argv: list[str]) -> int:
    names = argv or ["SEMTWIN_KEY"]
    known = set(challenges.challenge_ids())
    for name in names:
        track, open_runs = rows(name)
        by_id = {e["id"]: e for e in track}
        print(f"\n{name}: {sum(1 for e in track if e.get('attempts_left'))} of {len(track)} attempts left, "
              f"score {sum(float(e.get('score') or 0) for e in track):.0f}, open scored runs: {open_runs or 'none'}")
        print(f"  {'challenge':26s} {'status':16s} {'left':>4s} {'score':>6s}")
        for cid in sorted(by_id):
            e = by_id[cid]
            flag = "" if cid in known else "  (not in docs/challenges.json)"
            print(f"  {cid:26s} {e.get('status')!s:16s} {e.get('attempts_left')!s:>4s} "
                  f"{float(e.get('score') or 0):6.0f}{flag}")
        missing = known - set(by_id)
        if missing:
            print(f"  not on the server's track: {sorted(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
