"""Where things are, in one place.

    tem/
      tem-skill-factory/                       <- this repo
        factory/                               <- this code
        generated_skills/                      <- the skills it made, its state, attempts and logs
        third_party/mlm3_challenges/           <- the challenge's bench `mlm3` + challenge README (copied, Apache 2.0)
      EDMORE/                                  <- the TEM digital twin (clone it next to this repo, or set $EDMORE)

Importing this module puts the copied `mlm3` on sys.path (so `from mlm3 import skills` works) and tells it where
EDMORE is. Set $MLM3 to use another copy of MLM3_Challenges instead.
"""
import os
import sys
from pathlib import Path

FACTORY = Path(__file__).resolve().parent              # factory/
HOME = FACTORY.parent                                  # the repo
OUT = HOME / "generated_skills"                        # finished skills, state, attempts and logs

MLM3 = (Path(os.environ["MLM3"]).resolve() if os.environ.get("MLM3")
        else HOME / "third_party" / "mlm3_challenges")
if not (MLM3 / "mlm3" / "skills.py").is_file():
    raise SystemExit(f"Cannot find the challenge's bench (mlm3/skills.py) in {MLM3}.")
if str(MLM3) not in sys.path:
    sys.path.insert(0, str(MLM3))

# mlm3 looks for EDMORE in $EDMORE or next to its own folder; here EDMORE sits next to this repo
if not os.environ.get("EDMORE") and (HOME.parent / "EDMORE").is_dir():
    os.environ["EDMORE"] = str(HOME.parent / "EDMORE")
