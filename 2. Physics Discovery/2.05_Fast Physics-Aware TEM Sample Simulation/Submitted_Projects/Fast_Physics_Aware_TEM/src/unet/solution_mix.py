"""Challenge 2.5, no texture from seeds for particles and films: physics for crystals and grains, the plain U-Net for the rest."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nngen  # noqa: E402

CRYSTALS = ("Si_wedge_dislocations", "SrTiO3_ion_milled", "Si_bicrystal_glued", "HEA_film", "Si3N4_ceramic_IGF", "steel_P_segregation")


def generate(desc):
    if desc["sample"] in CRYSTALS:
        nngen.G.TEXTURE = "meso"
        return nngen.G.generate(desc)
    return nngen.generate(desc)
