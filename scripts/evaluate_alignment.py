import numpy as np

from vo.odometry.pose_estimate import (
    estimate_pose,
    estimate_pose_epipolar,
    estimate_transformation,
)
from vo.utils import R_to_euler, euler_to_R


def main():
    # Generate a repeatable point cloud and a known target-to-source transform.
    rng = np.random.default_rng(40)
    target = rng.uniform(-100, 100, size=(1000, 3))

    roll, pitch, yaw = 50, 40, 80

    R = euler_to_R(roll, pitch, yaw)
    t = np.array([1.5, 0.6, 9.0])

    noise = rng.normal(0, 0.1, size=len(target))
    print(noise.shape)
    source = target @ R.T + t
    source[:, -1] += noise
    # Corrupt correspondences by shuffling 20% of the source points.
    count = int(0.20 * len(source))
    indices = rng.choice(len(source), size=count, replace=False)

    source[indices] = source[rng.permutation(indices)]

    # Replace another independently selected 20%; the selections can overlap.
    indices = rng.choice(len(source), size=count, replace=False)
    source[indices] = rng.uniform(-100, 100, size=(count, 3))

    # Fit all correspondences and compare against the known transform.
    R_est, t_est = estimate_transformation(source, target)

    roll_est, pitch_est, yaw_est = R_to_euler(R_est)

    # This metric is the norm of Euler-angle differences, in degrees.
    angle_error = np.linalg.norm(
        np.array([roll_est, pitch_est, yaw_est]) - np.array([roll, pitch, yaw])
    )
    translation_error = np.linalg.norm(t - t_est)

    print(f"angle error : {angle_error}°")
    print(f"translation error : {translation_error} meters")

    # Estimate a RANSAC hypothesis and collect its inlier mask.
    R_est_ransac, t_est_ransac, nb_inliers, mask_inliers = estimate_pose(source, target)

    roll_est_ransac, pitch_est_ransac, yaw_est_ransac = R_to_euler(R_est_ransac)

    angle_error_ransac = np.linalg.norm(
        np.array([roll_est_ransac, pitch_est_ransac, yaw_est_ransac])
        - np.array([roll, pitch, yaw])
    )
    translation_error_ransac = np.linalg.norm(t - t_est_ransac)
    print()
    print(f"angle error RANSAC : {angle_error_ransac}°")
    print(f"translation error RANSAC : {translation_error_ransac} meters")
    print(f"inliers {nb_inliers}")

    # Refit the transform using the winning hypothesis's inliers.
    refined_R, refined_t = estimate_transformation(
        source[mask_inliers], target[mask_inliers]
    )
    roll_est_refined, pitch_est_refined, yaw_est_refined = R_to_euler(refined_R)

    angle_error_refined = np.linalg.norm(
        np.array([roll_est_refined, pitch_est_refined, yaw_est_refined])
        - np.array([roll, pitch, yaw])
    )
    translation_error_refined = np.linalg.norm(t - refined_t)
    print()
    print(f"angle error refined : {angle_error_refined}°")
    print(f"translation error refined : {translation_error_refined} meters")

    R_est_epipolar, t_est_epipolar, nb_inliers, mask_inliers = estimate_pose_epipolar(
        source, target
    )

    roll_est_epipolar, pitch_est_epipolar, yaw_est_epipolar = R_to_euler(R_est_epipolar)

    angle_error_epipolar = np.linalg.norm(
        np.array([roll_est_epipolar, pitch_est_epipolar, yaw_est_epipolar])
        - np.array([roll, pitch, yaw])
    )
    translation_error_epipolar = np.linalg.norm(t - t_est_epipolar)
    print()
    print(f"angle error _epipolar : {angle_error_epipolar}°")
    print(f"translation error _epipolar : {translation_error_epipolar} meters")
    print(f"inliers {nb_inliers}")


main()
