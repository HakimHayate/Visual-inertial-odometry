import cv2
import numpy as np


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

            p_tield = K @ R.T @ Q.T @ K_rect_inv @ p_tield_prime

            if p_tield[2] <= 0:
                continue

            p_tield /= p_tield[2]

            x, y = round(p_tield[0]), round(p_tield[1])

            if 0 <= x < W and 0 <= y < H:
                rectified_image[v, u] = image[y, x]

    return rectified_image


def stereo_matching(image1_rect, image2_rect, B, K_rect):

    sift = cv2.SIFT_create()

    # Compute SIFT on both images
    kp1, des1 = sift.detectAndCompute(image1_rect, None)
    kp2, des2 = sift.detectAndCompute(image2_rect, None)

    results = []

    # For each descriptor in image1
    for i, descriptor1 in enumerate(des1):
        u1, v1 = kp1[i].pt

        best_distance = float("inf")
        best_match = None

        # Search for corresponding descriptors on the same row
        for j, descriptor2 in enumerate(des2):
            u2, v2 = kp2[j].pt

            if round(v1) != round(v2):
                continue

            distance = np.linalg.norm(descriptor1 - descriptor2)

            if distance < best_distance:
                best_distance = distance
                best_match = j

        if best_match is not None:
            u2, v2 = kp2[best_match].pt

            # Compute disparity
            disparity = u1 - u2

            if disparity == 0:
                continue

            # Compute depth
            Z = K_rect[0, 0] * B / disparity

            results.append((u1, v1, u2, v2, Z))

    return results


def rectification_opencv(image, R, K, K_rect, Q):
    height, width = image.shape[:2]

    # Output pixel → input pixel, exactly as in your loop.
    H_inverse = K @ R.T @ Q.T @ np.linalg.inv(K_rect)

    return cv2.warpPerspective(
        image,
        H_inverse,
        (width, height),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
