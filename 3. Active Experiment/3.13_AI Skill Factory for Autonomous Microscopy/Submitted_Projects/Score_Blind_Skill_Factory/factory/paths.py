"""Folder locations and twin ports in one place. Scripts import them from here (never write paths directly)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "external"                        # other people's code: do not modify, do not publish
KIT = EXTERNAL / "repo"                             # the challenge kit (the mlm3 grader, ...)
EDMORE = EXTERNAL / "EDMORE"                        # the digital twin
TWIN_DIR = EDMORE / "vendor" / "talos-twin"
EXAMPLE_SKILLS = KIT / "skill_factory" / "example_skills"
SKILLS = ROOT / "skills"                            # the latest skills (the submission)
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"                             # one record per scoring run
FIGS = RESULTS / "figs"

# Ports of (AutoScript, page link, workbench)
PORTS = {"headless": (7524, 8777, 8780), "fast": (7534, 8787, 8790)}
