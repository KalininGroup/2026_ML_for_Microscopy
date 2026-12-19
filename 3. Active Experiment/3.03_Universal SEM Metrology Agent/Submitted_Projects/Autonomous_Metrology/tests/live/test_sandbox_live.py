"""Live checks against YOUR sandbox. Skipped by default; run: uv run pytest -m live"""

import pytest

from microscopy.instrument.panel import parse_panel

pytestmark = pytest.mark.live


def test_sandbox_acquire_and_panel():
    from microscopy.instrument import connect

    inst = connect(specimen="soimems", seed=1)
    try:
        img, ro = inst.acquire()
        assert img.shape == (768, 1024)
        assert parse_panel(ro)["gun_pct"] is not None
        assert set(inst.controls()) >= {"focus", "stigX", "stageX", "res"}
    finally:
        inst.s.close()
