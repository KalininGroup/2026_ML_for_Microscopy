"""Challenge 2.5, main task, stricter variant: film texture only from hd.patch_input's mesoscale exit wave."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hkgen  # noqa: E402

hkgen.TEXTURE = "meso"
generate = hkgen.generate
