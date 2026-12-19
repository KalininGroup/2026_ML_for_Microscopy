#!/usr/bin/env python3
"""Freeze the method and unlock the held-out acquisitions: writes hillclimb/HOLDOUT_UNLOCKED with the
fingerprint of code, parameters, weights and calibration.  Refuses to overwrite an existing freeze."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fillgaps import freeze

if freeze.LATCH.exists():
    raise SystemExit(f"already frozen: {freeze.LATCH}")
freeze.LATCH.write_text(json.dumps(dict(frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), files=freeze.fingerprint()), indent=1))
print("frozen ->", freeze.LATCH)
