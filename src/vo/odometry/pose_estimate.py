import numpy as np


def estimate_transformation(source, target):
    """
    Return R and t that maps target to source
    """
    center_source = np.mean(source, axis=0)
    center_target = np.mean(target, axis=0)

    source_centered = source - center_source
    target_centered = target - center_target

    H = target_centered.T @ source_centered

    U, _sigma, Vt = np.linalg.svd(H)
    M = np.eye(3)
    if np.linalg.det(Vt.T @ U.T) <= 0:
        M[2, 2] = -1

    R = Vt.T @ M @ U.T

    t = center_source - R @ center_target

    return R, t


def estimate_pose(source, target, eps=0.5, max_iter=100, seed=40):
    """
    source[i] corresponds to target[i]
    """
    rng = np.random.default_rng(seed)

    assert len(source) == len(target)

    best_R = None
    best_t = None
    nb_inliers = 0
    best_mask = None
    for _ in range(max_iter):
        indices = rng.choice(len(source), size=3, replace=False)
        source_matches = source[indices]
        target_matches = target[indices]

        R, t = estimate_transformation(source_matches, target_matches)

        projected_taret = target @ R.T + t

        # Compute the reprojection error

        error = np.linalg.norm(source - projected_taret, axis=1)
        mask = error < eps

        inliers = source[mask]
        if len(inliers) > nb_inliers:
            best_R = R.copy()
            best_t = t.copy()
            best_mask = mask
            nb_inliers = len(inliers)

    return best_R, best_t, nb_inliers, best_mask


def skew(t):
    x, y, z = np.asarray(t).reshape(3)
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def estimate_pose_epipolar(source, target, eps=0.0001, max_iter=100, seed=40):
    """
    source[i] corresponds to target[i]
    """
    rng = np.random.default_rng(seed)

    assert len(source) == len(target)

    best_R = None
    best_t = None
    nb_inliers = 0
    best_mask = None
    best_error = None
    for _ in range(max_iter):
        indices = rng.choice(len(source), size=3, replace=False)
        source_matches = source[indices]
        target_matches = target[indices]

        R, t = estimate_transformation(source_matches, target_matches)
        E = skew(t) @ R
        target @ R.T + t

        # Compute the reprojection error
        X1 = source / source[:, -1:]
        X2 = target / target[:, -1:]

        error = np.abs(np.sum((X1 @ E) * X2, axis=1))  # Epipolar constraint ~ 0

        mask = error < eps

        inliers = source[mask]
        if len(inliers) > nb_inliers:
            best_R = R.copy()
            best_t = t.copy()
            best_mask = mask
            nb_inliers = len(inliers)
            best_error = error

    print(f"Mean:   {np.mean(best_error):.6f}")
    print(f"Median: {np.median(best_error):.6f}")
    print(f"Std:    {np.std(best_error):.6f}")
    print(f"Min:    {np.min(best_error):.6f}")
    print(f"Max:    {np.max(best_error):.6f}")
    print(f"RMSE:   {np.sqrt(np.mean(best_error**2)):.6f}")
    print(f"Inliers : {nb_inliers}")

    return best_R, best_t, nb_inliers, best_mask
