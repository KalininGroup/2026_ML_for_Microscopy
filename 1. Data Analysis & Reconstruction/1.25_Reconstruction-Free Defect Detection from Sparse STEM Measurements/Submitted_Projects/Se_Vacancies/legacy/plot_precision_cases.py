"""Fixed-location, post hoc overlays; full images were used for inference."""
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image

root=Path(__file__).resolve().parent
font_path=Path(os.environ.get("TNR_FONT_DIR", "C:/Windows/Fonts"))/"times.ttf"
assert font_path.exists(), "Times New Roman is required; set TNR_FONT_DIR."
font_manager.fontManager.addfont(font_path)
plt.rcParams.update({"font.family":"Times New Roman","font.size":12})
calibration=json.loads((root/"precision_calibration.json").read_text())
out=root/"results"/"precision_comparison"
for image_id,count in [("6",1),("6",13),("25",13)]:
    raw=np.array(Image.open(root/"data"/f"atomic_defects__WSe2__image__{image_id}.png"))
    boxes=np.loadtxt(root/"data"/f"atomic_defects__WSe2__bbox__{image_id}.txt",ndmin=2)
    truth=boxes[:,[2,1]]*1024-.5
    fig,axes=plt.subplots(1,4,figsize=(16,4.8))
    for ax,method,title in zip(axes,[None,"lattice_site_direct","nearest_lattice_sites","harmonic_lattice_sites"],["Reference + targets","Direct lattice sites","Nearest reconstruction","Harmonic reconstruction"]):
        ax.imshow(raw,cmap="gray",vmin=0,vmax=255)
        ax.scatter(truth[:,1],truth[:,0],s=45,facecolors="none",edgecolors="cyan")
        if method:
            saved=np.load(root/"results"/"precision_expanded"/f"candidates_image{image_id}_{method}_k{count}.npz")
            threshold=[c["threshold"] for c in calibration["choices"] if c["method"]==method and c["pixels_per_8x8"]==count][0]
            points=saved["coordinates_yx"][saved["scores"]>=threshold]
            ax.scatter(points[:,1],points[:,0],s=35,marker="x",color="lime")
        ax.set_xlim(384,640)
        ax.set_ylim(640,384)
        ax.set_title(title,fontsize=12)
    fig.suptitle(f"Provisional frame {image_id}, {count}/64 pixels: fixed central crop for display only; cyan targets, lime predictions",fontsize=12)
    fig.tight_layout()
    fig.savefig(out/f"fixed_crop_frame{image_id}_k{count}.png",dpi=160)
    plt.close(fig)
print("Saved three predefined qualitative overlays")
