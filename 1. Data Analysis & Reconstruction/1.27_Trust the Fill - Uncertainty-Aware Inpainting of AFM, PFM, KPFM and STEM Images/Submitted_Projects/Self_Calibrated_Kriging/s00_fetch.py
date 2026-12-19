import os
import zipfile
from gradio_client import Client

# --- settings ---
SPACE = "adityaraghavan98/mic-hackathon-1.27-scoring"   # official Challenge 1.27 scoring server
DATASETS = ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem"]
OUT = "data"

os.makedirs(OUT, exist_ok=True)
client = Client(SPACE, verbose=False)
for ds in DATASETS:
    if os.path.exists(os.path.join(OUT, ds + ".npz")):
        print(ds, "already here")
        continue
    path = client.predict(ds, api_name="/get_data")
    with zipfile.ZipFile(path) as z:
        z.extractall(OUT)
    print(ds, "downloaded")
