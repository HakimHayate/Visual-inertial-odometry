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
from vo.odometry.pose_estimate import estimate_pose_epipolar_2D, Estimator, estimate_pose_RANSAC_L2, estimate_pose_epipolar
from vo.stereo.rectification import rectification_opencv
from vo.stereo.triangulation import triangulate
from vo.utils import get_T

base = Path(
    r"C:\Users\hakim\Documents\projets\VO\machine_hall\MH_01_easy\MH_01_easy\mav0"
)

calibration_filename0 = base / "cam0/sensor.yaml"
calibration_filename1 = base / "cam1/sensor.yaml"


def main():
    min_inliers = 5
    N = 100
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
    T_rect_cam = get_T(Q, np.zeros(3))

    estimator = Estimator(estimate_pose_RANSAC_L2, T_rect_cam, T0)

    gt_pose_init = None

    trajectory = [np.zeros(3)]  # First camera position defines the origin.
    gt_poses_sync = []

    gt_poses, gt_timestamps = load_groundtruth(
        base / "state_groundtruth_estimate0/data.csv"
    )

    gt_timestamps = np.asarray(gt_timestamps)
    gt_trajectory = [np.zeros(3)]
    
    T_rect_cam = get_T(Q, np.zeros(3))
    T_cam_rect = get_T(Q.T, np.zeros(3))
    # Load calibration and calculate rectification parameters once.

    gt_pose_prev = None
    gt_T_world_curr = np.eye(4)
    for timestamp, left_path, right_path in iter_stereo_paths(base):
        if timestamp < gt_timestamps[0]:
            continue
        if counter < 1300:
            counter += 1
            continue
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
       
        if gt_pose_init is None:
            idx = np.argmin(np.abs(timestamp - gt_timestamps))
            gt_pose_init = gt_poses[idx]
            estimator.estimate_pose(cloud, left_descriptors, eps=.010, eps_epipolar=0.1, max_iter=1000)
            continue

       
        T_world_current, mask = estimator.estimate_pose(cloud, left_descriptors, eps=0.050, eps_epipolar=0.1, max_iter=1000)


        if mask is None:
            counter += 1
            continue

        inliers = np.zeros(len(mask), dtype=np.bool)
        inliers[mask] = True
        num_inliers = np.sum(inliers)

        
        print(f"counter : {counter}, intliers = {num_inliers}\n")

        trajectory.append(T_world_current[:3, 3].copy())
        counter += 1

        idx = np.argmin(np.abs(timestamp - gt_timestamps))
        gt_poses_sync.append(gt_poses[idx])

        T_world_body_gt = np.linalg.inv(gt_pose_init) @ gt_poses[idx]
        gt_trajectory.append(T_world_body_gt[:3, -1])
        
        
        print(f"error = {T_world_body_gt[:3, -1] - T_world_current[:3, 3] }")


    trajectory = np.asarray(trajectory)
    gt_trajectory = np.asarray(gt_trajectory)

    error_vectors = trajectory - gt_trajectory

    print("First error:", error_vectors[0])
    print("Last error: ", error_vectors[-1])
    print("Mean error: ", error_vectors.mean(axis=0))
    print("Std error:  ", error_vectors.std(axis=0))

    for i in range(len(error_vectors)):
        print(f"frame {i:4d}: {error_vectors[i]}")

    error = np.mean(np.abs(gt_trajectory - trajectory))
    print(f"error translation {error}")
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
