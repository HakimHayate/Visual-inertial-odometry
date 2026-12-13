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


def rectification(image, R, K, K_rect, Q):
    """
        Image assumed to be undistorted
        
        K : intrinsic of the camera
        K_rect : intrinsic of the virtual image
        Q : rotation to the virtual frame from current frame after applying R

    """

    rectified_image = np.zeros(image.shape, dtype=image.dtype)
    K_rect_inv = np.linalg.inv(K_rect)

    H, W = image.shape

    for v in range(rectified_image.shape[0]):
        for u in range(rectified_image.shape[1]):

            p_tield_prime = np.array([u, v, 1])

            p_tield = K @ R.T @ Q.T  @ K_rect_inv @ p_tield_prime

            if p_tield < 0:
                continue

            p_tield /= p_tield[2]

            x, y, _ = int(round(p_tield[1])), int(round(p_tield[0]))

            if 0 <= x < W and 0 <= y < H:
                rectified_image[v, u] = image[x, y]

    return rectified_image

