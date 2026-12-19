"""Do patches of the organisers' NOMAD set equal what the twin computes here, i.e. our own training data's source?"""
import os, urllib.request, numpy as np
from pathlib import Path
from mlm3 import hrtem_desc as hd, hrtem_nxs as nx
B = "https://nomad.physik.hu-berlin.de/backend/api/v1/uploads/i_n2aBjSSZS7o2lFk0Q63A/raw/"
O = Path(os.environ["HK"], "data/nomad_sample"); O.mkdir(parents=True, exist_ok=True)
for s in ("Au_on_holey_carbon", "SrTiO3_ion_milled", "steel_P_segregation"):
    f = nx.download(B + "%s/%s_s03027_f000_300kV_p0256_0256.nxs" % (s, s), O / (s + ".nxs")); p = nx.read_patch(f); fr, o = p["frame"], p["frame_optics"]
    d = hd.frame_description(p["spec"], fr["x_nm"], fr["y_nm"], fr["n"], fr["px_nm"], None, o["kv"], o["cs_mm"], o["defocus_nm"])
    q = hd.patch_input(d, p["patch"]["i0"], p["patch"]["j0"], 256, atomic=True)
    print(s, "seed", p["spec"]["seed"], "target: max diff %.1e (signal %.3f)" % (np.abs(q["atomic"] - p["atomic"]).max(), p["atomic"].std()), "| meso max diff %.1e" % np.abs(q["meso_image"] - p["meso_image"]).max(), "| wave", p["wave"]["psi"].shape, "max diff %.1e" % np.abs(q["wave"]["psi"] - p["wave"]["psi"]).max(), flush=True)
