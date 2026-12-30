from pathlib import Path

import cv2
import numpy as np
import yaml


def load_calibration(filename):

    if not Path(filename).is_file():
        raise FileNotFoundError(f"File missing {filename}")

    with open(filename, "r", encoding="utf-8") as f:
        calibration = yaml.safe_load(f)

    T = np.array(calibration["T_BS"]["data"]).reshape((4, 4))

    fu, fv, cu, cv = calibration["intrinsics"]

    K = np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1]])

    distortion_coefficients = calibration["distortion_coefficients"]

    return T, K, distortion_coefficients


def load_image(filename):
    image = cv2.imread(filename, flags=cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError("Unable to load image")

    return image


def iter_stereo_paths(base):
    left_files = {int(path.stem): path for path in (base / "cam0/data").glob("*.png")}
    right_files = {int(path.stem): path for path in (base / "cam1/data").glob("*.png")}

    timestamps = sorted(left_files.keys() & right_files.keys())

    for timestamp in timestamps:
        yield timestamp, left_files[timestamp], right_files[timestamp]


import csv


def load_groundtruth(filename):
    """Return timestamps and T_reference_body poses."""
    timestamps = []
    poses = []

    with open(filename, newline="", encoding="utf-8") as file:
        for row in csv.reader(file):
            if not row or row[0].lstrip().startswith("#"):
                continue

            position = np.array(row[1:4], dtype=float)
            quaternion = np.array(row[4:8], dtype=float)

            norm = np.linalg.norm(quaternion)
            if norm == 0:
                raise ValueError(f"Invalid quaternion at timestamp {row[0]}")

            w, x, y, z = quaternion / norm

            R = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                ]
            )

            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = position

            timestamps.append(int(row[0]))
            poses.append(T)

    return poses, timestamps
