import numpy as np

from find_it_measure_it.core import Transform, state_from_fraction, format_number


def test_state_from_fraction():
    assert [state_from_fraction(f) for f in (1.0, 0.95, 0.949, 0.70, 0.699)] == [
        "established",
        "established",
        "probable",
        "probable",
        "undecidable",
    ]


def test_format_number_with_and_without_decimals():
    assert [format_number(0.0279), format_number(1.115), format_number(np.float64(0.111))] == [
        "0.0279",
        "1.115",
        "0.111",
    ]
    assert [format_number(0.0279 / 0.04, 2), format_number(2.5, 0), format_number(-0.89, 3)] == ["0.70", "2", "-0.890"]


def test_transform_round_trip():
    t = Transform("a", "b", np.array([[1.001, 0.01, 3.0], [-0.01, 0.999, -2.0]]), np.eye(6) * 1e-4, {})
    p = np.array([[10.0, 20.0], [-5.0, 7.5]])
    assert np.allclose(t.inverse().apply(t.apply(p)), p, atol=1e-9)
