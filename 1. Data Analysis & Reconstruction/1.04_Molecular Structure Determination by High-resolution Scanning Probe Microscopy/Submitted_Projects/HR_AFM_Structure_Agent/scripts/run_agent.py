"""Run the Claude structure-proposal agent on one frame.

    python scripts/run_agent.py data/raw/frame_001.nc --limit 2
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from hrafm.agent import run_frame  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("image")
p.add_argument("--out", default="results/agent")
p.add_argument("--limit", type=int, default=3, help="largest N molecules in the frame")
p.add_argument("--hard", action="store_true", help="use the stronger (more expensive) model, Opus by default")
a = p.parse_args()

from hrafm.models import pick  # noqa: E402
print(f"model: {pick('hard' if a.hard else 'default')}")
res = run_frame(a.image, a.out, a.limit, hard=a.hard)
out = Path(a.out) / f"{Path(a.image).stem}_summary.json"
out.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
