"""Smoke test: open a sandbox, grab one image, print key readouts, close.

Closes any sandbox you already have open (e.g. in the browser viewer).
Saves the image to runs/smoke.png and the control list to runs/schema.json.

Run: uv run python scripts/smoke.py
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from microscopy.instrument import connect

out = Path("runs")
out.mkdir(exist_ok=True)

inst = connect(specimen="mems", seed=7)
try:
    schema = inst.schema()
    (out / "schema.json").write_text(json.dumps(schema, indent=2))
    print("controls:", sorted(c["key"] for c in schema["controls"]))
    print("actions:", schema["actions"])
    img, ro = inst.acquire()
    Image.fromarray((img >> 8).astype(np.uint8)).save(out / "smoke.png")
    print("image", img.shape, img.dtype, "min/max", img.min(), img.max(), "-> runs/smoke.png")
    print({k: ro.get(k) for k in ("mag", "hfw", "pixel", "focus", "wdMin", "touchAlarm", "frameTime")})
    print("ledger:", inst.ledger.requests, "requests,", inst.ledger.images, "images")
    print("\nOK: you're connected.")
finally:
    inst.s.close()
