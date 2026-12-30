import cv2
import numpy as np

from vo.geometry.camera import backproject


def triangulate(image_left, image_right, K, Baseline, eps=2):
    """

    Returns cloud, pixels, and descriptors

    Hypothesis:
        The images left and right are assumed to be rectified.
        They have the same K.
        Left_pixels and right_pixels shpape are : Nx2
    """

    sift = cv2.SIFT_create()

    left_kp, left_desc = sift.detectAndCompute(image_left, mask=None)
    right_kp, right_desc = sift.detectAndCompute(image_right, mask=None)

    matcher = cv2.BFMatcher(normType=cv2.NORM_L2)

    matches = matcher.match(left_desc, right_desc)

    left_pixels = []
    left_descriptors = []
    Z = []

    for m in matches:
        left = left_kp[m.queryIdx].pt
        right = right_kp[m.trainIdx].pt

        error = np.abs(left[1] - right[1])
        if error > eps:  # Epipolar contraint to remove outliers
            continue

        d = left[0] - right[0]
        if d < 0:
            continue
        Z.append(K[0, 0] * Baseline / d)

        left_pixels.append(left)

        left_descriptors.append(left_desc[m.queryIdx])

    left_pixels = np.array(left_pixels)
    Z = np.array(Z)[:, None]
    cloud = backproject(left_pixels, Z, K)

    return cloud, left_pixels, left_descriptors
