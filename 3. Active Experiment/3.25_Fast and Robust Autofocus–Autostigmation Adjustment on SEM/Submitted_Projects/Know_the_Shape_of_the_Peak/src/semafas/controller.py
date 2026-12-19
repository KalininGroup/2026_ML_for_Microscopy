"""Closed-loop controller for the kit's simulator: predict the jump, take it, look again, stop."""

from __future__ import annotations

import numpy as np
import torch

from semafas.model import SetRegressor, offsets_from_logits
from semafas.train import MAX_SET


class SetController:
    """``controller(sim)`` for ``sem_fastgym.evaluate_controller``.

    Each move is one acquisition. The model sees the last ``MAX_SET`` images and their lattice
    displacements. It stops when it predicts zero offset from at least ``min_images`` images; if
    it predicts zero from the start image alone it first takes one probe step in focus.
    """

    def __init__(self, weights, device: str = "cuda:0", crop: int = 224, max_moves: int = 8, min_images: int = 2):
        self.model = SetRegressor().to(device).eval()
        self.model.load_state_dict(torch.load(weights, map_location=device))
        self.device, self.crop, self.max_moves, self.min_images = device, crop, max_moves, min_images

    def embed(self, image: np.ndarray) -> torch.Tensor:
        h, w = image.shape
        top, left = (h - self.crop) // 2, (w - self.crop) // 2
        x = torch.from_numpy(image[top: top + self.crop, left: left + self.crop].astype(np.float32) / 255.0)
        return self.model.embed(x[None, None].to(self.device))[0]

    @torch.no_grad()
    def __call__(self, sim) -> None:
        history: list[tuple[tuple[int, int, int], torch.Tensor]] = [(tuple(sim.rel_pos), self.embed(sim.image))]
        for _ in range(self.max_moves):
            if sim.steps_remaining <= 0:
                break
            pos = np.asarray(history[-1][0])
            recent = history[::-1][:MAX_SET]  # current first; an earlier visit of the same place is dropped below
            seen, items = set(), []
            for p, e in recent:
                if p not in seen:
                    seen.add(p)
                    items.append((p, e))
            emb = torch.stack([e for _, e in items])[None]
            rel = torch.tensor([[np.asarray(p) - pos for p, _ in items]], dtype=torch.float32, device=self.device)
            mask = torch.ones(1, len(items), dtype=torch.bool, device=self.device)
            offset, _ = offsets_from_logits(self.model.fuse(emb, rel, mask))
            offset = offset[0].cpu().numpy()
            if not offset.any():
                if len(items) >= self.min_images:
                    break
                target = pos + np.array([1, 0, 0])  # probe step in focus to fix sign and scale
            else:
                target = pos - offset
            image, done, _ = sim.move_to(*(int(v) for v in target))
            if done:
                return
            history.append((tuple(int(v) for v in target), self.embed(image)))
        sim.stop()
