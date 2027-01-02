import numpy as np
import cv2
from vo.utils import get_T, transform

class Estimator:
    def __init__(self, method, T_rect_cam, T0, max_size_map=1000):
        self.method = method
        self.local_cloud = []
        self.local_descriptors = []
        self.matcher = cv2.BFMatcher(normType=cv2.NORM_L2)
        self.T_world_body = np.eye(4)
        self.max_size_map = max_size_map

        self.T0 = T0
        self.T0_inv = np.linalg.inv(T0)
        self.T_rect_cam = T_rect_cam
        self.T_cam_rect = np.linalg.inv(T_rect_cam)

    def estimate_pose(self, current_cloud_rect, current_descriptors, eps=.10, eps_epipolar=0.1, max_iter=1000):
        current_cloud_body = transform(current_cloud_rect, self.T0 @ self.T_cam_rect)
        print(f"keypoints size = {len(current_cloud_body)}")

        if len(self.local_cloud) == 0:
            for c, d in zip(current_cloud_body, current_descriptors):
                self.local_cloud.append(c)
                self.local_descriptors.append(d)
            return self.T_world_body, None

        pairs = self.matcher.knnMatch(np.asarray(self.local_descriptors), np.asarray(current_descriptors), k=2)
        
        ratio = 0.75
        matches = []

        for pair in pairs:
            if len(pair) < 2:
                continue

            best, second = pair

            if best.distance < ratio * second.distance:
                matches.append(best)
        best_by_current = {}

        for m in matches:
            previous_best = best_by_current.get(m.trainIdx)

            if previous_best is None or m.distance < previous_best.distance:
                best_by_current[m.trainIdx] = m

        matches = list(best_by_current.values())

        local_pts_world_body = np.asarray([self.local_cloud[m.queryIdx] for m in matches])
        current_pts_body_current = np.asarray([current_cloud_body[m.trainIdx] for m in matches])
        print(f"matched size = {len(local_pts_world_body)}")
        R_current_world_body, t_current_world_body, mask = self.method(local_pts_world_body, current_pts_body_current, eps=eps, eps_epipolar=eps_epipolar, max_iter=max_iter)

        self.T_world_body = get_T(R_current_world_body, t_current_world_body)

        condidate_mask = np.ones(len(current_cloud_body), dtype=bool)
        for m in matches:
            condidate_mask[m.trainIdx] = False

        condidates_local_body = np.asarray(current_cloud_body[condidate_mask])
        condidates_world = transform(condidates_local_body, self.T_world_body)
        condidates_descriptors = np.asarray(current_descriptors[condidate_mask])

        for condidate, descriptor in zip(condidates_world, condidates_descriptors):
            self.local_cloud.append(condidate)
            self.local_descriptors.append(descriptor)

        if len(self.local_cloud) > self.max_size_map:
            pass # Randomly remove points 

            print(f"local map size = {len(self.local_cloud)}")
        return self.T_world_body, mask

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

def estimate_pose_RANSAC_L2(source, target, eps=0.001, refine=True, max_iter=1000, seed=40):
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

        if len(source_matches) < 3:
            continue
        R, t = estimate_transformation(source_matches, target_matches)

        projected_taret = target @ R.T + t

        # Compute the reprojection error

        error = np.linalg.norm(source - projected_taret, axis=1)
        mask = error < eps

        
        


        depth = projected_taret[:, 2]
        depth_mask = (depth > 0)
        combined_mask = mask &  depth_mask
        inliers = source[combined_mask]

        if len(inliers) > nb_inliers:
            best_R = R.copy()
            best_t = t.copy()
            best_mask = combined_mask
            nb_inliers = len(inliers)

        

    if refine:
        if len(source[best_mask]) >= 3:
            best_R, best_t = estimate_transformation(source[best_mask], target[best_mask])

    return best_R, best_t, best_mask


def skew(t):
    x, y, z = np.asarray(t).reshape(3)
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def estimate_pose_epipolar(source, target, refine=True, eps=0.001, max_iter=100, seed=40):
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

    if refine:
        best_R, best_t = estimate_transformation(source[best_mask], target[best_mask])

    return best_R, best_t, best_mask



def estimate_pose_epipolar_2D(source_cloud, target_cloud, threshold=1e-2):
    """
    Estimate R, t mapping target to source using epipolar
    outlier rejection followed by Kabsch estimation.

    source_cloud, target_cloud: (N, 3) camera-frame coordinates.
    threshold: RANSAC threshold in normalized image coordinates.
    """
    src = np.asarray(source_cloud, dtype=np.float64)
    tgt = np.asarray(target_cloud, dtype=np.float64)

    if src.shape != tgt.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("Both clouds must have the same (N, 3) shape")

    # Remove invalid correspondences
    valid = (
        np.isfinite(src).all(axis=1)
        & np.isfinite(tgt).all(axis=1)
        & (src[:, 2] > 0)
        & (tgt[:, 2] > 0)
    )

    src, tgt = src[valid], tgt[valid]

    if len(src) < 5:
        raise ValueError("Need at least five valid correspondences")

    # Normalized image coordinates
    xs = src[:, :2] / src[:, 2:]
    xt = tgt[:, :2] / tgt[:, 2:]

    # Epipolar outlier rejection
    E, mask = cv2.findEssentialMat(
        xt,
        xs,
        np.eye(3),
        method=cv2.RANSAC,
        prob=0.6,
        threshold=threshold,
    )

    if E is None or mask is None:
        raise RuntimeError("Essential matrix estimation failed")

    mask = mask.ravel().astype(bool)

    if mask.sum() < 3:
        raise RuntimeError("Too few inliers for Kabsch")

    # Metric pose estimation
    R, t = estimate_transformation(src[mask], tgt[mask])
    return R, t, mask