import numpy as np


def get_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, -1] = t
    return T


def euler_to_R(roll, pitch, yaw):
    """Convert Euler angles (degrees) to a 3x3 rotation matrix."""
    roll, pitch, yaw = np.deg2rad(roll), np.deg2rad(pitch), np.deg2rad(yaw)

    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def R_to_euler(R):
    """Convert a 3x3 rotation matrix to Euler angles (degrees)."""
    R = np.asarray(R)
    cp = np.hypot(R[0, 0], R[1, 0])

    pitch = np.arctan2(-R[2, 0], cp)

    if cp > 1e-8:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:  # Gimbal lock
        roll = 0.0
        yaw = np.arctan2(-R[0, 1], R[1, 1])

    return np.rad2deg([roll, pitch, yaw])

def transform(pts, T):
    R = T[:3, :3]
    t = T[:3, -1]

    return pts @ R.T + t