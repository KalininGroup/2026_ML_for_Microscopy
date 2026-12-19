import cascade_hunters as ch
import pytest
import torch
from cascade_hunters.baseline import Baseline
from cascade_hunters.score import score


def test_baseline_reproduces_published_dev_score():
    baseline = Baseline()
    dev_answers = ch.dev_answers()
    submission = {}
    for name in dev_answers:
        experiment = ch.load_pseudo(name)
        submission[name] = baseline.predict(experiment["didv"], experiment["gate"])
    assert score(submission, dev_answers)["overall"] == pytest.approx(0.833, abs=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_matches_cpu():
    convolution, maps = torch.nn.Conv2d(1, 8, 3), torch.randn(4, 1, 64, 64)
    cpu_result = convolution(maps)
    gpu_result = convolution.cuda()(maps.cuda()).cpu()
    assert torch.allclose(gpu_result, cpu_result, atol=1e-5)
