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

    U, sigma, Vt = np.linalg.svd(H)
    M = np.eye(3)
    if np.linalg.det(Vt.T @ U.T) <= 0:
        M[2, 2] = -1

    R = Vt.T @ M @ U.T

    t = center_source - R @ center_target
    
    return R, t