"""Send the fills in outputs/1.27/fills_NAME.npz to the organisers' scoring server and save the metrics (no account, no token).
The error maps contain the true images: they are NOT requested (maps = 0). python submit.py NAME   (needs gradio_client)"""
import glob, json, os, sys
import numpy as np
ROOT = os.environ.get("ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")))
sys.path.insert(0, glob.glob(f"{ROOT}/ext/2026_ML_for_Microscopy/1.*/1.27_*")[0])
import scoring_client as ch

name = sys.argv[1]; z = np.load(f"{ROOT}/outputs/1.27/fills_{name}.npz"); res = {}
for d in ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem"]:
    data, _ = ch.load_data(d, f"{ROOT}/data/1.27/masked")
    res[d] = ch.check({i: dict(mean=z[i + "__mean"], std=z[i + "__std"]) for i in data}, d, f"{ROOT}/data/1.27/masked", show_maps=False)
    res[d].pop("maps", None)
json.dump(res, open(f"{ROOT}/outputs/1.27/server_{name}.json", "w"), indent=1)
