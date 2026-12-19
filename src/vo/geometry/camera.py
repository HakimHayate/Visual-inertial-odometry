import numpy as np

def backproject(pixels, depth, K):
    """
        Returns the 3D points associated with each pixel
        Input
            Pixels : Nx2
            depth : Nx1
            K : 3x3
        out :
            cloud : Nx3    
    """
    N = len(pixels)

    if pixels.shape != (N, 2) or depth.shape != (N, 1):
        raise ValueError("Pixels shape or depth shape not as expected")
    
    if K.shape != (3, 3):
        raise ValueError(f"K doesnt have the right shape : {K.shape}")

    p_tield = np.concatenate(pixels, np.ones(N), axis=1)

    return depth * (np.linalg.inv(K) @ p_tield)


def project(points, K):
    pixels = []
    for pt in points:
        ray = pt / pt[2] 
        pixels.append((K @ ray)[:2])

    return np.array(pixels).reshape((-1, 2))