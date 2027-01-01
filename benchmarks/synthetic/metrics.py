import numpy as np



def pose_errors(R_est, t_est, R_true, t_true):
    R_diff = R_est @ R_true.T
    cos_angle = (np.trace(R_diff) - 1) / 2
    rotation_error = np.degrees(
        np.arccos(np.clip(cos_angle, -1.0, 1.0))
    )

    translation_error = np.linalg.norm(t_est - t_true)

    return rotation_error, translation_error

def compute_precision_recall(true_inliers_mask, est_inliers_mask):
    if est_inliers_mask is None:
        return np.nan, np.nan
    
    true_outliers = ~true_inliers_mask
    predicted_outliers = ~est_inliers_mask

    true_positives = np.sum(true_outliers & predicted_outliers)
    false_positives = np.sum(~true_outliers & predicted_outliers)
    false_negatives = np.sum(true_outliers & ~predicted_outliers)

    precision = true_positives / (true_positives + false_positives)
    recall = true_positives / (true_positives + false_negatives)
    
    return precision, recall


def show_errors(method_name, rotation_error, translation_error):
    print(f"\nMethod: {method_name}")
    print(f"  Rotation error:    {rotation_error:.4f} degrees")
    print(f"  Translation error: {translation_error:.4f} m\n\n")
