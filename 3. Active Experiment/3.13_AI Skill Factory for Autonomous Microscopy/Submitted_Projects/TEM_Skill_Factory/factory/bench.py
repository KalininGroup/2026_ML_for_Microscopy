"""Score finished skills like the jury does: the challenge's own bench (mlm3.skills, copied in third_party/), no LLM.

    python factory/bench.py <folder with skills> --seeds 10 --first-seed 7000 [--tasks raster_count]

The bench writes result.json into the folder, so give it a copy of generated_skills/ (raster_count.py uses
eucentric_height.py from the same folder, so copy both).
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402,F401  (puts mlm3 on sys.path and tells it where EDMORE is)

runpy.run_module("mlm3.skills", run_name="__main__", alter_sys=True)
