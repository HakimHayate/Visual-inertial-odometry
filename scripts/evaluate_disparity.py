import numpy as np
import cv2
from vo.datasets.euroc import load_calibration, load_image
from vo.stereo.undistortion import undistort_image
from pathlib import Path
import matplotlib.pyplot as plt
from vo.stereo.rectification import rectification
from vo.stereo.extract_features import compute_disparity_opencv, extract_cloud
import open3d as o3d

base = Path(r"C:\Users\hakim\Documents\projets\VO\machine_hall\MH_01_easy\MH_01_easy\mav0")
image_filename0 = base / "cam0/data/1403636579763555584.png"
image_filename1 = base / "cam1/data/1403636579763555584.png"

calibration_filename0 = base / "cam0/sensor.yaml"
calibration_filename1 = base / "cam1/sensor.yaml"



def main():
    image0 = load_image(image_filename0)
    image1 = load_image(image_filename1)

    T0, K0, distortion_coefficients0 = load_calibration(calibration_filename0)
    T1, K1, distortion_coefficients1 = load_calibration(calibration_filename1)
    
    T01 = np.linalg.inv(T0) @ T1
    image_undistorted0 = undistort_image(image0, K0, distortion_coefficients0)
    image_undistorted1 = undistort_image(image1, K1, distortion_coefficients1)

    q1 = T01[:3, -1]/np.linalg.norm(T01[:3, -1])
    q2 = np.cross(np.array([0, 0, 1]), q1)
    q2 /= np.linalg.norm(q2)
    q3 = np.cross(q1, q2)
    Q = np.array([q1, q2, q3])   

    recified_image0 = rectification(image_undistorted0, np.eye(3), K0, K0, Q)
    recified_image1 = rectification(image_undistorted1, T01[:3,:3], K1, K0, Q)

    disparity = compute_disparity_opencv(recified_image0, recified_image1)
    B = np.linalg.norm(T01[:3, -1])

    local_cloud, depth = extract_cloud(disparity, K0, B)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(local_cloud)

    o3d.visualization.draw_geometries([pcd])

    plt.imshow(image0)
    plt.show()

main()