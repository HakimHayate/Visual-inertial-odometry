import numpy as np

from vo.odometry.pose_estimate import estimate_pose, estimate_transformation
from vo.utils import euler_to_R


def test_pose_estimation():
    target = np.random.random((100, 3))
    roll, pitch, yaw = 50, 40, 80

    R = euler_to_R(roll, pitch, yaw)
    t = np.array([1.5, 0.6, 9.0])

    source = target @ R.T + t

    R_est, t_est = estimate_transformation(source, target)
    assert np.allclose(R_est, R)
    assert np.allclose(t_est, t)
    assert np.allclose(R_est.T @ R_est, np.eye(3))
    assert np.isclose(np.linalg.det(R_est), 1)
    assert np.allclose(target @ R_est.T + t_est, source)

    R_est, t_est, _nb_inliers, _best_mask = estimate_pose(source, target)
    assert np.allclose(R_est, R)
    assert np.allclose(t_est, t)
    assert np.allclose(R_est.T @ R_est, np.eye(3))
    assert np.isclose(np.linalg.det(R_est), 1)
    assert np.allclose(target @ R_est.T + t_est, source)
