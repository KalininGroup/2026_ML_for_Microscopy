"""Regenerate the dashboard's shipped example trace (offline, deterministic, no key).

    uv run python scripts/make_example_trace.py            # scripted pipeline
    uv run python scripts/make_example_trace.py --agent    # Claude agent replayed from the recorded cassette
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from microscopy import challenges, orchestrator, trace
from microscopy.instrument.fake import FakeInstrument

OUT = Path(__file__).resolve().parents[1] / "src" / "microscopy" / "dashboard" / "example"
CID = "um-asic-pad"


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", action="store_true")
    a = p.parse_args(argv)
    shutil.rmtree(OUT, ignore_errors=True)
    tracer = trace.FileTracer(OUT, run_id="example", image_max_px=256)
    prev = trace.set_current(tracer)
    try:
        inst = FakeInstrument.for_challenge(CID, seed=1)
        if a.agent:
            from microscopy.orchestrator.agent import CASSETTE_DIR, run_agent
            from microscopy.orchestrator.llm import ReplayLLM

            run_agent(inst, challenges.briefing(CID), dry_run=True,
                      llm=ReplayLLM(CASSETTE_DIR / "demo-scripted-um-asic-pad.json"), approve=lambda req: True)
        else:
            orchestrator.run(inst, challenges.briefing(CID))
    finally:
        trace.set_current(prev)
        tracer.close()
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"{OUT}: {tracer.seq} events, {size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
