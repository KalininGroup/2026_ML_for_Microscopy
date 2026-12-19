"""Install the pinned public checkpoint and one optional demonstration tile."""
from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen

MODELS = Path(__file__).resolve().parent / "models"
WEIGHTS = MODELS / "1024-YOLOv11-ULDM.pt"
DEMO = MODELS / "demo.jpg"
FILES = {
    WEIGHTS: ("https://huggingface.co/LynnMass/1024-YOLOv11-ULDM/resolve/9a81909bd480d3c25fc44e789837e80c51d231aa/1024-YOLOv11-ULDM.pt",
              "f0c90bd65dc42f40873f48a67feee41aad3aa7841437c009759a800e13980e36"),
    DEMO: ("https://huggingface.co/datasets/LynnMass/tilebac-ULDM-benchmark-dataset/resolve/1545f0662c8fc85783793b05627b87435e7df79e/annotated/1024p-YOLO/BCET%20Montage%202048-Tile.v8i.yolov11/test/images/Tile_30576761_28_dyn_s_MPSglu_3-png_patch_1_0_s_MPSglu_3_png.rf.dc1e3653517457027b8ebe5e39e0be5d.jpg",
           "776555ff9672ebb950e9009946bf82e9e1b846232adba76964194c6326bd1c0c"),
}


def verified(path):
    return path.is_file() and sha256(path.read_bytes()).hexdigest() == FILES[path][1]


if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True)
    for path, (url, checksum) in FILES.items():
        if not verified(path):
            with urlopen(url, timeout=90) as response:
                data = response.read()
            if sha256(data).hexdigest() != checksum:
                raise ValueError(f"Checksum mismatch for {path.name}")
            path.write_bytes(data)
        print(f"Verified {path.name}")
