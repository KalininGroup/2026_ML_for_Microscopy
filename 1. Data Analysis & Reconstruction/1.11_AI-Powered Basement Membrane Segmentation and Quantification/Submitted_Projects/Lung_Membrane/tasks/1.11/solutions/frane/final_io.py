"""All input images as (name, uint8 array, nm per pixel)."""
import glob, re
import tifffile
from common import R
def stack():
    L = []
    for f in sorted(glob.glob(str(R / "dl_nomad/TEM_TIF_files/*.TIF"))):
        with tifffile.TiffFile(f) as t: n, d = t.pages[0].tags["XResolution"].value; L.append(("TEM_" + re.search(r"_(\d+)\.TIF", f)[1], t.pages[0].asarray()[:2048], d / n * 1e7))
    for f in sorted(glob.glob(str(R / "dl_nomad/SBFSEM TIF_Files/*Hackathon00??.tif"))):
        a = tifffile.imread(f); L.append(("SBF_" + re.search(r"(00\d\d)\.tif", f)[1], a[..., 0] if a.ndim == 3 else a, 7.0))
    return L
