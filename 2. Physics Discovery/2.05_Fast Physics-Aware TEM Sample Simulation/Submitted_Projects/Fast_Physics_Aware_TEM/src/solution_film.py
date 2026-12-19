"""Challenge 2.5, main task: film texture only from hd.patch_input's mesoscale exit wave, with its sampling undone exactly
and the scattering of the texture that the mesoscale grid cannot hold added as absorption (proportional to the thickness)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hkgen  # noqa: E402

hkgen.TEXTURE, hkgen.FILM = "meso", "exact"
generate = hkgen.generate
