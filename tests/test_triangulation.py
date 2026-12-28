import numpy as np

from vo.geometry.camera import project
from vo.stereo.triangulation import triangulate


def test_triangulate():
    rng = np.random.default_rng(42)

    left = rng.integers(0, 256, (300, 300), dtype=np.uint8)
    right = np.zeros_like(left)

    d = 14

    right[:, :-d] = left[:, d:]

    K = np.array([[300, 0, 150], [0, 300, 150], [0, 0, 1]], dtype=float)

    baseline = 0.12

    Z = K[0, 0] * baseline / d

    cloud, pixels, desc = triangulate(left, right, K, baseline)

    assert np.allclose(cloud[:, -1], Z, rtol=1e-3)
    assert len(cloud) == len(pixels) == len(desc)

    # Test reprojection
    pixels_reprojected = project(cloud, K)
    assert np.allclose(pixels, pixels_reprojected)
