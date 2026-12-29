from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from vo.datasets.euroc import (
    iter_stereo_paths,
    load_calibration,
    load_groundtruth,
    load_image,
)
from vo.odometry.pose_estimate import estimate_transformation
from vo.stereo.rectification import rectification_opencv
from vo.stereo.triangulation import triangulate
from vo.utils import get_T

base = Path(
    r"C:\Users\hakim\Documents\projets\VO\machine_hall\MH_01_easy\MH_01_easy\mav0"
)

calibration_filename0 = base / "cam0/sensor.yaml"
calibration_filename1 = base / "cam1/sensor.yaml"


def main():
    N = 60
    counter = 0
    prev_cloud = None
    prev_desc = None
    T_world_current = None

    T0, K0, distortion_coefficients0 = load_calibration(calibration_filename0)
    T1, K1, distortion_coefficients1 = load_calibration(calibration_filename1)
    distortion_coefficients0, distortion_coefficients1 = (
        np.asarray(distortion_coefficients0),
        np.asarray(distortion_coefficients1),
    )

    T01 = np.linalg.inv(T0) @ T1
    baseline = np.linalg.norm(T01[:3, -1])

    q1 = T01[:3, -1] / baseline
    q2 = np.cross(np.array([0, 0, 1]), q1)
    q2 /= np.linalg.norm(q2)
    q3 = np.cross(q1, q2)
    Q = np.array([q1, q2, q3])

    matcher = cv2.BFMatcher(normType=cv2.NORM_L2)

    trajectory = [np.zeros(3)]  # First camera position defines the origin.

    # Load calibration and calculate rectification parameters once.

    for timestamp, left_path, right_path in iter_stereo_paths(base):
        image_left = load_image(str(left_path))
        image_right = load_image(str(right_path))

        image_left_undistorted = cv2.undistort(image_left, K0, distortion_coefficients0)
        image_right_undistorted = cv2.undistort(
            image_right, K1, distortion_coefficients1
        )

        image_left_rect = rectification_opencv(
            image_left_undistorted, np.eye(3), K0, K0, Q
        )
        image_right_rect = rectification_opencv(
            image_right_undistorted, T01[:3, :3], K1, K0, Q
        )

        cloud, _left_pixels, left_descriptors = triangulate(
            image_left_rect, image_right_rect, K0, baseline
        )
        left_descriptors = np.asarray(left_descriptors, dtype=np.float32)

        if prev_cloud is None:
            prev_cloud = cloud.copy()
            prev_desc = left_descriptors
            T_world_current = np.eye(4)
            continue

        matches = matcher.match(prev_desc, left_descriptors)

        pts_prev = [prev_cloud[m.queryIdx] for m in matches]
        pts_curr = [cloud[m.trainIdx] for m in matches]

        R, t = estimate_transformation(pts_prev, pts_curr)

        T_prev_curr = get_T(R, t)

        T_world_current = T_world_current @ T_prev_curr

        prev_cloud = cloud.copy()
        prev_desc = left_descriptors
        trajectory.append(T_world_current[:3, 3].copy())
        counter += 1

        if counter > N:
            break

    trajectory = np.asarray(trajectory)
    gt_trajectory = [np.zeros(3)]

    gt_poses = load_groundtruth(base / "state_groundtruth_estimate0/data.csv")
    gt_pose_prev = None
    gt_T_world_curr = np.eye(4)

    for i, pose in enumerate(gt_poses):
        if gt_pose_prev is None:
            gt_pose_prev = pose
            continue

        Tdelta = np.linalg.inv(gt_pose_prev) @ pose
        gt_T_world_curr = gt_T_world_curr @ Tdelta
        gt_trajectory.append(gt_T_world_curr[:3, -1])
        gt_pose_prev = pose
        if i > 60000:
            break

    gt_trajectory = np.asarray(gt_trajectory)

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")

    ax.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        trajectory[:, 2],
        label="Estimated trajectory",
    )

    ax.plot(
        gt_trajectory[:, 0],
        gt_trajectory[:, 1],
        gt_trajectory[:, 2],
        color="tab:orange",
        linestyle="--",
        label="Ground truth",
    )
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.legend()
    plt.show()


if __name__ == "__main__":
    main()
