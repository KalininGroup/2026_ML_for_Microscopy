"""Show how a frame is segmented: which blobs the agent would analyse, largest first.
  python scripts/show_segmentation.py data/raw/HRAFM-exp-images/H2Pc/<file>-Freq.nc  [more files]
-> results/debug/<name>_seg.png  (left: preprocessed frame, right: molecules found, numbered by size)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
from hrafm.io import load_image  # noqa: E402
from hrafm.analysis import preprocess, segment, zahl_log, frame_molecules, scan_window  # noqa: E402

out = Path("results/debug"); out.mkdir(parents=True, exist_ok=True)
for f in sys.argv[1:]:
    raw = load_image(f)
    rs, cs = scan_window(raw)
    img, mols = frame_molecules(raw)
    labels, _ = segment(img)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
    ax[0].imshow(img, cmap="gray", origin="lower"); ax[0].set_title(f"scan window {img.shape[1]}x{img.shape[0]} px (of {raw.shape[1]}x{raw.shape[0]})")
    ax[1].imshow(zahl_log(img), cmap="gray", origin="lower"); ax[1].set_title("LoG filtered (as experts)")
    ax[2].imshow(labels > 0, cmap="Blues", origin="lower"); ax[2].set_title(f"{len(mols)} blobs (agent takes #1: nearest centre)")
    for rank, m in enumerate(mols[:8], 1):
        r0, c0, r1, c1 = m.bbox; y, x = (r0 + r1) / 2, (c0 + c1) / 2
        ax[2].add_patch(plt.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec="red", lw=1))
        ax[2].text(x, y, f"#{rank}\nid{m.id}\n{m.area_px}px", color="red", fontsize=8, ha="center")
    for a in ax: a.set_xticks([]); a.set_yticks([])
    fig.suptitle(Path(f).name, fontsize=9); fig.tight_layout()
    p = out / f"{Path(f).stem}_seg.png"; fig.savefig(p, dpi=110); plt.close(fig)
    print(p, "| blobs (id, area px):", [(m.id, m.area_px) for m in mols[:6]])
