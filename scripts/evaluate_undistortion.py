from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from vo.datasets.euroc import load_calibration, load_image
from vo.stereo.undistortion import undistort_image

base = Path(
    r"C:\Users\hakim\Documents\projets\VO\machine_hall\MH_01_easy\MH_01_easy\mav0\cam0"
)
image_filename = base / "data/1403636752813555456.png"
calibration_filename = base / "sensor.yaml"


def main():
    image = load_image(image_filename)
    _T, K, distortion_coefficients = load_calibration(calibration_filename)
    image_undistorted = undistort_image(image, K, distortion_coefficients)
    image_undistorted_opencv = cv2.undistort(
        image, K, np.asarray(distortion_coefficients)
    )

    _fig, axes = plt.subplots(1, 3, figsize=(12, 5))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(image_undistorted, cmap="gray")
    axes[1].set_title("Undistorted (custom)")
    axes[1].axis("off")

    axes[2].imshow(image_undistorted_opencv, cmap="gray")
    axes[2].set_title("Undistorted (OpenCV)")
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()

    diff = cv2.absdiff(image_undistorted, image_undistorted_opencv)

    print("MAE:", np.mean(diff))
    print("Max error:", np.max(diff))
    print("RMSE:", np.sqrt(np.mean(diff.astype(np.float64) ** 2)))

    plt.imshow(diff, cmap="hot")
    plt.colorbar()
    plt.title("Absolute pixel error")
    plt.show()


if __name__ == "__main__":
    main()
