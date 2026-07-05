import numpy as np
from spike.diloco import average_adapters


def test_average_adapters_elementwise_mean():
    A = [np.array([1.0, 2.0]), np.array([[0.0, 0.0]])]
    B = [np.array([3.0, 4.0]), np.array([[2.0, 2.0]])]
    avg = average_adapters([A, B])          # the DiLoCo outer step (FedAvg on adapters)
    assert np.allclose(avg[0], [2.0, 3.0])
    assert np.allclose(avg[1], [[1.0, 1.0]])


def test_average_single_state_is_identity():
    A = [np.array([5.0, 6.0])]
    assert np.allclose(average_adapters([A])[0], [5.0, 6.0])


def test_average_three_nodes():
    states = [[np.array([0.0])], [np.array([3.0])], [np.array([6.0])]]
    assert np.allclose(average_adapters(states)[0], [3.0])


def test_empty_raises():
    import pytest
    with pytest.raises(ValueError):
        average_adapters([])
