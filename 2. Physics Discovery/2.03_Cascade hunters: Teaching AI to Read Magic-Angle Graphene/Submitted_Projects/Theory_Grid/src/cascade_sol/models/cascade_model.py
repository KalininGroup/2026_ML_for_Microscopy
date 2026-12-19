import torch
from torch import Tensor, nn

from cascade_sol.config import Config
from cascade_sol.models.classifier import GridClassifier
from cascade_sol.models.encoder import Encoder
from cascade_sol.models.nfm import NormalizingFlowMap


class CascadeModel(nn.Module):
    def __init__(self, config: Config, map_shape: tuple[int, int], grid_labels: Tensor):
        super().__init__()
        feature_count = config.encoder.feature_count
        self.encoder = Encoder(config.encoder, map_shape)
        if config.head == "nfm":
            self.head = NormalizingFlowMap(config.flow, feature_count, grid_labels)
        else:
            self.head = GridClassifier(feature_count, len(grid_labels))

    def extract_features(self, maps: Tensor) -> Tensor:
        with torch.autocast(maps.device.type, torch.bfloat16):
            features = self.encoder(maps)
        return features.float()

    def loss(self, maps: Tensor, cascades: Tensor) -> Tensor:
        return self.head.loss(self.extract_features(maps), cascades)

    def log_posterior(self, maps: Tensor) -> Tensor:
        return self.head.log_posterior(self.extract_features(maps))
