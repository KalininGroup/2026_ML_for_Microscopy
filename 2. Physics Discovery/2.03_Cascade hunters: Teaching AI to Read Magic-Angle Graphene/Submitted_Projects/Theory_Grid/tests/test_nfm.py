import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from cascade_sol.config import FlowConfig
from cascade_sol.data.labels import GRID_POINTS, to_labels
from cascade_sol.models.nfm import NormalizingFlowMap
from cascade_sol.posterior import DEVICE

OBSERVATION_NOISE = 0.7
STEPS = 1500


def test_learns_the_posterior_that_bayes_rule_gives():
    torch.manual_seed(0)
    grid_labels = torch.tensor(to_labels(GRID_POINTS), dtype=torch.float32, device=DEVICE)
    config = FlowConfig(noise_draws_per_map=4)
    head = NormalizingFlowMap(config, feature_count=3, grid_labels=grid_labels).to(DEVICE)

    def observe(count):
        cascades = torch.randint(len(grid_labels), (count,), device=DEVICE)
        noise = OBSERVATION_NOISE * torch.randn(count, 3, device=DEVICE)
        return grid_labels[cascades] + noise, cascades

    optimizer = AdamW(head.parameters(), lr=2e-3)
    schedule = OneCycleLR(optimizer, max_lr=2e-3, total_steps=STEPS)
    for _ in range(STEPS):
        optimizer.zero_grad()
        head.loss(*observe(1024)).backward()
        optimizer.step()
        schedule.step()

    observations, _ = observe(2000)
    squared_distances = torch.cdist(observations, grid_labels) ** 2
    exact = (-squared_distances / (2 * OBSERVATION_NOISE**2)).log_softmax(dim=-1)
    with torch.no_grad():
        learned = head.log_posterior(observations)
    divergence = (exact.exp() * (exact - learned)).sum(dim=-1).mean()
    assert divergence < 0.05
