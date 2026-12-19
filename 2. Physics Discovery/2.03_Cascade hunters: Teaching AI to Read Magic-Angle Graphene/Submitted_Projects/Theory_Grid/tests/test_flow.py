import pytest
import torch
from torch.func import jacrev, vmap

from cascade_sol.config import FlowConfig
from cascade_sol.models.flow import SplineFlow

CONTEXT_SIZE = 8
CONFIG = FlowConfig(blocks=4, hidden_units=32, spline_segments=8, spline_bound=3.0)


@pytest.fixture
def flow() -> SplineFlow:
    torch.manual_seed(0)
    flow = SplineFlow(dimensions=3, context_size=CONTEXT_SIZE, config=CONFIG).double()
    for parameter in flow.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    return flow


def test_decode_inverts_encode_inside_and_outside_the_spline(flow):
    labels = 3 * torch.randn(500, 3).double()
    context = torch.randn(500, CONTEXT_SIZE).double()
    noise, _ = flow.encode(labels, context)
    assert (labels.abs() > CONFIG.spline_bound).any()
    assert torch.allclose(flow.decode(noise, context), labels, atol=1e-9)


def test_log_determinant_equals_the_autograd_jacobian(flow):
    labels = 2 * torch.randn(100, 3).double()
    context = torch.randn(100, CONTEXT_SIZE).double()
    _, log_determinant = flow.encode(labels, context)

    def encode_one(label, label_context):
        return flow.encode(label, label_context)[0]

    jacobian = vmap(jacrev(encode_one))(labels, context)
    expected = torch.linalg.slogdet(jacobian).logabsdet
    assert torch.allclose(log_determinant, expected, atol=1e-9)
