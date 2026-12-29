import numpy as np


def get_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, -1] = t
    return T
