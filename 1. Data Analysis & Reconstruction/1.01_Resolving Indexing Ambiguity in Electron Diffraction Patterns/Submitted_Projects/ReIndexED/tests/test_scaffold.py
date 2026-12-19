import reindexed
from reindexed.config import Cell, Experiment


def test_defaults():
    assert reindexed.__version__ == "0.1.0"
    assert Cell().beta == 95.750
    assert Experiment().wavelength == 0.02508
