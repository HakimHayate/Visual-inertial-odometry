from vo.odometry.pose_estimate import estimate_pose_epipolar, estimate_pose_RANSAC_L2, estimate_transformation, estimate_pose_epipolar_2D

from benchmarks.synthetic.evaluate import evaluate_method
import numpy as np



def main():
    methods = {
        "RANSAC L2" : estimate_pose_RANSAC_L2,
        "RANSAC epipolar" : estimate_pose_epipolar,
        "RANSAC epipolar 2D" : estimate_pose_epipolar_2D
    }

    R_res, t_res, precisions, recalls, num_inliers = evaluate_method(methods, max_iterations=5, sigma_d=0.0, sigma_px=20.0 ,outlier_ratio=0.30)

    for col, name in enumerate(methods):
        num_inlier = num_inliers[:, col]
        rotation_errors = R_res[:, col]
        translation_errors = t_res[:, col]
        p = precisions[:, col]
        r = recalls[:, col]
        successes = np.isfinite(rotation_errors) & np.isfinite(translation_errors) 
        valid = np.isfinite(p) & np.isfinite(r)

        print(f"\n{name}")
        print(f"  Successful trials: {np.sum(successes)}/{len(successes)}")

        if np.any(successes):
            rotation = rotation_errors[successes]
            translation = translation_errors[successes]

            print(f"  Rotation error:    median {np.median(rotation):.4f}°"
                f" | mean {np.mean(rotation):.4f}°")
            print(f"  Translation error: median {np.median(translation):.4f} m"
                f" | mean {np.mean(translation):.4f} m")
            print(f"  Mean inliers:      {np.mean(num_inlier):.1f}")

            if np.any(valid):
                print(f"  Mean precision:    {np.mean(p[valid]):.4f}")
                print(f"  Mean recall:       {np.mean(r[valid]):.4f}")
            

main()