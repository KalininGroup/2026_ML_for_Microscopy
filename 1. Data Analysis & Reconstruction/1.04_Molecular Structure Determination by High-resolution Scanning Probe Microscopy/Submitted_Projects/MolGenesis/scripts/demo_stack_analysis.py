"""See what alignment and noise estimation do on one molecule's image folder.

    python scripts/demo_stack_analysis.py data/raw/HRAFM-exp-images/TOAT_exp

Frames are ordered by the number in their filename. PNG exports may carry a red
height label burned into the pixels; it is replaced by the local median here
(a placeholder until the shared preprocessing is ready).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from molgenesis.preprocessing.alignment import align_stack
from molgenesis.preprocessing.loading import frame_number, load_frame
from molgenesis.preprocessing.noise import estimate_noise, molecule_mask


def main(folder):
    paths = sorted((p for p in Path(folder).iterdir()
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg"}), key=frame_number)
    if len(paths) < 2:
        sys.exit(f"need at least 2 images in {folder}")

    loaded = [load_frame(p) for p in paths]
    frames = [f for f, _ in loaded]
    shapes = {f.shape for f in frames}

    aligned, shifts = align_stack(frames)
    raw = np.stack([f[:aligned.shape[1], :aligned.shape[2]] for f in frames])  # unaligned, same crop

    print(f"{len(paths)} frames from {folder}")
    print(f"frame shapes: {sorted(shapes)}  -> cropped to {aligned.shape[1:]}")
    print(f"{'frame':<40}{'label px':>9}{'dy':>8}{'dx':>8}{'noise':>8}{'r(next)':>9}")
    for i, p in enumerate(paths):
        noise = estimate_noise(aligned[i])
        r = np.corrcoef(aligned[i].ravel(), aligned[i + 1].ravel())[0, 1] if i + 1 < len(paths) else np.nan
        print(f"{p.name[:39]:<40}{loaded[i][1]:>9}{shifts[i, 0]:>8.2f}{shifts[i, 1]:>8.2f}"
              f"{noise:>8.2f}{r:>9.2f}")
    print("r(next) < 0 means the next frame has inverted contrast; near 0 means it may be "
          "a different view or a tip change.")

    # Plot: drift, noise, and a before/after check of alignment
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    ax[0, 0].plot(shifts[:, 1], shifts[:, 0], "o-")
    for i, (dy, dx) in enumerate(shifts):
        ax[0, 0].annotate(str(i), (dx, dy))
    ax[0, 0].set(title="Drift path (pixels)", xlabel="dx", ylabel="dy")
    ax[0, 0].invert_yaxis()

    ax[0, 1].plot([estimate_noise(a) for a in aligned], "o-")
    ax[0, 1].set(title="Noise per frame (grey levels)", xlabel="frame")

    ax[0, 2].imshow(molecule_mask(aligned[len(aligned) // 2]), cmap="gray")
    ax[0, 2].set_title("Molecule mask (white); noise measured on black")

    def std(a):
        return (a - a.mean()) / a.std()

    ax[1, 0].imshow(aligned[len(aligned) // 2], cmap="gray")
    ax[1, 0].set_title("Middle frame, aligned")
    ax[1, 1].imshow(np.abs(std(raw[0]) - std(raw[-1])), cmap="magma")
    ax[1, 1].set_title("|first - last| BEFORE alignment")
    ax[1, 2].imshow(np.abs(std(aligned[0]) - std(aligned[-1])), cmap="magma")
    ax[1, 2].set_title("|first - last| AFTER alignment")
    for a in ax[1]:
        a.axis("off")
    fig.suptitle(Path(folder).name)
    fig.tight_layout()
    out = Path("figures") / f"demo_{Path(folder).name}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"figure saved to {out}")
    plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/HRAFM-exp-images/PTCDA")
