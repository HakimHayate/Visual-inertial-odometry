import cv2
import numpy as np
from pathlib import Path
import yaml

def load_calibration(filename):

    if not Path(filename).is_file():
        raise FileNotFoundError(f'File missing {filename}')

    with open(filename, "r", encoding='utf-8') as f:
        calibration = yaml.safe_load(f)

    T = np.array(calibration["T_BS"]['data']).reshape((4,4))

    fu, fv, cu, cv = calibration["intrinsics"]

    K = np.array([[fu, 0, cu],
                  [0, fv, cv],
                  [0, 0, 1]])

    distortion_coefficients = calibration["distortion_coefficients"]

    return T, K, distortion_coefficients


def load_image(filename):
    image = cv2.imread(filename, flags=cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError("Unable to load image")

    return image


