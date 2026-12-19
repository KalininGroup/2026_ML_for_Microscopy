"""The training loss: Dice + cross-entropy + soft clDice (Shit et al., CVPR 2021).

Dice and cross-entropy compare areas. clDice compares centre lines, so that thin membranes are not broken up.

Adapted from https://github.com/roanenicki/membraneai-mic-hackathon3 (MIT, Copyright (c) 2026 roanenicki)
"""

import torch
import torch.nn.functional as F

CLDICE_WEIGHT = 0.3
SKELETON_STEPS = 10  # lines up to about 20 px wide are thinned completely
MEMBRANE_WEIGHT = 3.0  # membrane covers only a few percent of the pixels


def erode(x: torch.Tensor) -> torch.Tensor:
    """Shrink bright areas by one pixel."""
    return torch.min(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def opened(x: torch.Tensor) -> torch.Tensor:
    """Shrink and grow back, which removes thin lines."""
    return F.max_pool2d(erode(x), 3, 1, 1)


def soft_skeleton(x: torch.Tensor) -> torch.Tensor:
    """Centre lines of the bright areas, in a form that the network can learn from."""
    skeleton = F.relu(x - opened(x))
    for _ in range(SKELETON_STEPS):
        x = erode(x)
        delta = F.relu(x - opened(x))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


def share(part: torch.Tensor, whole: torch.Tensor) -> torch.Tensor:
    """Sum of `part` / sum of `whole` for each tile. The +1 avoids dividing by zero."""
    return (part.sum((2, 3)) + 1) / (whole.sum((2, 3)) + 1)


def membrane_loss(logits: torch.Tensor, target: torch.Tensor, use_cldice: bool) -> torch.Tensor:
    """`target` is the expert mask: 1 = membrane, 0 = not membrane."""
    probability = torch.sigmoid(logits)
    dice = 1 - share(2 * probability * target, probability + target).mean()
    weight = torch.tensor([MEMBRANE_WEIGHT], device=logits.device)
    loss = dice + F.binary_cross_entropy_with_logits(logits, target, pos_weight=weight)
    if not use_cldice:
        return loss
    predicted_line, true_line = soft_skeleton(probability), soft_skeleton(target)
    precision = share(predicted_line * target, predicted_line)
    recall = share(true_line * probability, true_line)
    cldice = 1 - (2 * precision * recall / (precision + recall)).mean()
    return (1 - CLDICE_WEIGHT) * loss + CLDICE_WEIGHT * cldice
