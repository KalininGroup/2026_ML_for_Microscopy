"""S5: SAM 2.1 Hiera-Tiny prompted by classical (v0) region centroids. SAM 2.1 was PRETRAINED WITH HUMAN/MODEL MASK ANNOTATIONS
(SA-1B / SA-V): this method is NOT label-free; no fine-tuning on our data. Official facebookresearch/sam2 code (Apache-2.0).
Overlap rule: each pixel goes to the covering mask with the highest predicted IoU; pixels covered by no mask are 0."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from ..segmentation.physical_runner import to_uint8
from ..segmentation.watershed_methods import _remove_small_labels

MODELS = __import__("pathlib").Path.home() / "models" / "grainfuse"


class Sam:
    def __init__(self, threads=6):
        import torch
        torch.set_num_threads(threads)
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.torch = torch
        net = build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", str(MODELS / "weights" / "sam2.1_hiera_tiny.pt"), device="cpu")
        self.pred = SAM2ImagePredictor(net)

    def embed(self, img):
        """Image embedding is reused when the same image is embedded again (S5 modes, v4/v5 on one fused image)."""
        key = hash(np.ascontiguousarray(img).tobytes())
        if getattr(self, "_key", None) == key:
            return
        self._key = key
        u = to_uint8(img)[0]
        with self.torch.inference_mode():
            self.pred.set_image(np.stack([u] * 3, -1))

    def segment(self, prompt_labels, mode="point", chunk=8, min_area=16):   # chunk 8: SAM 2 repeats image features per prompt (chunk 64 exceeded 2.5 GB)
        """prompt_labels: label image whose regions give prompts. mode: point (centroid) | point_box (centroid + bounding box)."""
        ids = [r for r in np.unique(prompt_labels) if r > 0]
        if not ids:
            return np.zeros(prompt_labels.shape, np.int32), 0
        cms = ndi.center_of_mass(np.ones_like(prompt_labels), prompt_labels, ids)
        objs = ndi.find_objects(prompt_labels)
        best = np.full(prompt_labels.shape, -np.inf); out = np.zeros(prompt_labels.shape, np.int32)
        for s in range(0, len(ids), chunk):
            sel = ids[s:s + chunk]
            pts = np.array([[cms[ids.index(r)][1], cms[ids.index(r)][0]] for r in sel])[:, None, :]
            kw = dict(point_coords=pts, point_labels=np.ones((len(sel), 1)), multimask_output=False)
            if mode == "point_box":
                kw["box"] = np.array([[objs[r - 1][1].start, objs[r - 1][0].start, objs[r - 1][1].stop, objs[r - 1][0].stop] for r in sel], float)
            with self.torch.inference_mode():
                masks, scores, _ = self.pred.predict(**kw)
            masks = masks.reshape(len(sel), *prompt_labels.shape) > 0; scores = scores.reshape(len(sel))
            for i, r in enumerate(sel):
                upd = masks[i] & (scores[i] > best)
                out[upd] = r; best[upd] = scores[i]
        return _remove_small_labels(out, min_area), len(ids)
