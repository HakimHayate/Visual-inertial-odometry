import numpy as np

from vo.image_processing.interpolation import bilinear_interpolation


def test_bilinear_interpolation():
    neighbors = np.array([[20, 30], [10, 66]])

    assert (
        bilinear_interpolation(neighbors, t=0.3, t_prime=0.0)
        == 0.7 * neighbors[0, 0] + 0.3 * neighbors[0, 1]
    )
    assert (
        bilinear_interpolation(neighbors, t=0.0, t_prime=0.4)
        == 0.6 * neighbors[0, 0] + 0.4 * neighbors[1, 0]
    )

    assert bilinear_interpolation(neighbors, t=0.0, t_prime=0.0) == neighbors[0, 0]
    assert bilinear_interpolation(neighbors, t=1.0, t_prime=1.0) == neighbors[1, 1]
