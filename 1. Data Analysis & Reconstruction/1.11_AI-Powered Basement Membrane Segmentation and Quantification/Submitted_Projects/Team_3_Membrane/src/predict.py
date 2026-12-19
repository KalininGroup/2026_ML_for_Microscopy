"""Find the membrane with the trained model, and score the model on the test images.

uv run python src/predict.py  writes scores and pictures to results/test/
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries
from skimage.transform import resize

from clean import remove_specks
from data import RAW_DIR, clean_paths, load_image, load_mask, mask_paths, rescale
from kidney_net import KidneyNet, normalize
from metrics import segmentation_metrics
from train import PIXEL_SIZE_NM, TEST, TILE_PX

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "membrane.pt"
OVERLAY_PX = 1024  # width and height of the saved pictures


def tile_starts(length: int) -> list[int]:
    """Start positions of half-overlapping tiles that cover `length` exactly."""
    return [*range(0, length - TILE_PX, TILE_PX // 2), length - TILE_PX]


@torch.no_grad()
def predict(model: KidneyNet, image: np.ndarray, pixel_size_nm: float) -> np.ndarray:
    """Return the membrane mask on the pixel grid of `image`.

    The image is resampled to the pixel size used in training, predicted in overlapping tiles, and resampled back.
    """
    resampled = normalize(rescale(image, pixel_size_nm / PIXEL_SIZE_NM))
    height, width = resampled.shape
    resampled = np.pad(resampled, [(0, max(0, TILE_PX - n)) for n in resampled.shape], mode="reflect")
    window = np.sin(np.linspace(0, np.pi, TILE_PX + 2)[1:-1]) ** 2 + 1e-3  # tiles fade out at their edges
    window = np.outer(window, window).astype(np.float32)
    total, weight = np.zeros_like(resampled), np.zeros_like(resampled)
    for top in tile_starts(resampled.shape[0]):
        for left in tile_starts(resampled.shape[1]):
            tile = (slice(top, top + TILE_PX), slice(left, left + TILE_PX))
            x = torch.from_numpy(resampled[tile])[None, None].to(next(model.parameters()).device)
            # Average over the tile and its two mirror images.
            views = [model(x), model(x.flip(-1)).flip(-1), model(x.flip(-2)).flip(-2)]
            total[tile] += torch.stack(views).sigmoid().mean(0)[0, 0].cpu().numpy() * window
            weight[tile] += window
    probability = resize((total / weight)[:height, :width], image.shape, order=1)
    return remove_specks(probability > 0.5, pixel_size_nm)


def load_model(path: Path = MODEL_PATH, device: str = "cuda") -> KidneyNet:
    """Load a trained model, ready to predict."""
    model = KidneyNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def save_overlay(path: Path, image: np.ndarray, pred: np.ndarray, true: np.ndarray | None = None) -> None:
    """Save a small picture with the model in red and the expert's outline in green."""
    grey = np.repeat((image * 255)[..., None], 3, axis=2)
    grey[pred] = 0.45 * grey[pred] + 0.55 * np.array([255, 0, 0])
    if true is not None:
        grey[ndi.binary_dilation(find_boundaries(true), iterations=2)] = (0, 255, 0)
    small = cv2.resize(grey.astype(np.uint8), (OVERLAY_PX, OVERLAY_PX), interpolation=cv2.INTER_AREA)
    Image.fromarray(small).save(path, quality=88)


def main() -> None:
    """Score the model on the test images, which it was not trained on."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "test")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model, "cuda" if torch.cuda.is_available() else "cpu")

    images, masks = clean_paths("TEM", args.raw_dir), mask_paths("TEM", args.raw_dir)
    scores = {}
    for name in TEST:
        image, pixel_size_nm = load_image(images[name])
        true = load_mask(masks[name])
        pred = predict(model, image, pixel_size_nm)
        save_overlay(args.out_dir / f"{name}.jpg", image, pred, true)
        scores[name] = segmentation_metrics(pred, true)
    scores["mean"] = {k: float(np.mean([scores[n][k] for n in TEST])) for k in scores[TEST[0]]}
    for name, values in scores.items():
        print(name, {k: round(v, 3) for k, v in values.items()})
    (args.out_dir / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
