from benchmarks.synthetic.metrics import pose_errors, show_errors, compute_precision_recall
import numpy as np
from benchmarks.synthetic.generator import generate_data

def evaluate_method(methods, sigma_d = 0.1, sigma_px=1,
                    max_iterations=100, min_size=1000, max_size=10000, outlier_ratio=0.4):
    seed = 0
    rng = np.random.default_rng(seed)

    t_results = []
    R_results = []

    precisions = []
    recalls = []
    num_inliers = []
    for _ in range(max_iterations):
        num_inliers_temp = []
        t_temp_res = []
        R_temp_res = []
        precisions_temp = []
        recall_temp = []
        cloud_size = rng.integers(min_size, max_size)
        source, target, gt_R, gt_t, K, inliers_mask = generate_data(rng, N=cloud_size, sigma_px= sigma_px, sigma_d = sigma_d, outlier_ratio=outlier_ratio)
        
        for _, method in methods.items():
            R_est, t_est, inliers_mask_est = method(source, target) 

            precision, recall = compute_precision_recall(inliers_mask, inliers_mask_est)

            num_inliers_temp.append(np.sum(inliers_mask_est))
            precisions_temp.append(precision)
            recall_temp.append(recall)

            if R_est is None or t_est is None:
                R_temp_res.append(np.nan)
                t_temp_res.append(np.nan)
                continue
            
            rotation_error, translation_error = pose_errors(
                R_est, t_est, gt_R, gt_t
            )
            
            t_temp_res.append(translation_error)
            R_temp_res.append(rotation_error)

        t_results.append(t_temp_res)
        R_results.append(R_temp_res)
        precisions.append(precisions_temp)
        recalls.append(recall_temp)
        num_inliers.append(num_inliers_temp)

    return np.asarray(R_results), np.asarray(t_results), np.asarray(precisions), np.asarray(recalls), np.asarray(num_inliers)
    

