"""Challenge 2.5, main task. python -m mlm3.hrtem_desc solution.py

The amorphous texture is generated from the specimen's seed (description["spec"]); see solution_meso.py for the variant
that takes it from the mesoscale exit wave only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hkgen  # noqa: E402

hkgen.TEXTURE = "procedural"
generate = hkgen.generate
