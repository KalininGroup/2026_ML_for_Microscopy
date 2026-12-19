import json
import sys
from gradio_client import Client, handle_file

# --- settings ---
SPACE = "adityaraghavan98/mic-hackathon-1.27-scoring"
PRED = sys.argv[1] if len(sys.argv) > 1 else "preds/final/"
DATASETS = ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem"]
OUT = "results/scores_rescored.json"

client = Client(SPACE, verbose=False)
scores = {}
for ds in DATASETS:
    r = client.predict(handle_file(PRED + ds + ".npz"), ds, 0, api_name="/score")
    r = json.loads(r) if isinstance(r, str) else r
    scores[ds] = r
    o = r["overall"]
    print("%-14s CRPS %.4f  NRMSE %.4f  cov90 %.3f  calib %.3f" % (ds, o["crps"], o["nrmse"], o["coverage_90"], o["calib_error"]))
json.dump(scores, open(OUT, "w"), indent=1)
