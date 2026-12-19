from torch import Tensor, nn
from torch.nn import functional as F


class GridClassifier(nn.Module):
    def __init__(self, feature_count: int, cascade_count: int):
        super().__init__()
        self.to_logits = nn.Sequential(nn.SiLU(), nn.Linear(feature_count, cascade_count))

    def loss(self, features: Tensor, cascades: Tensor) -> Tensor:
        return F.cross_entropy(self.to_logits(features), cascades)

    def log_posterior(self, features: Tensor) -> Tensor:
        return self.to_logits(features).log_softmax(dim=-1)
