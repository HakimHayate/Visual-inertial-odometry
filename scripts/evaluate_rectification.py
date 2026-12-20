import numpy as np
import cv2
from vo.datasets.euroc import load_calibration, load_image
from vo.stereo.undistortion import undistort_image
from pathlib import Path
import matplotlib.pyplot as plt
from vo.stereo.rectification import rectification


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

   

    fig, axes = plt.subplots(2, 2, figsize=(12, 5))
    
    axes[0,0].imshow(image0, cmap="gray")
    axes[0,0].set_title("Original 0")
    axes[0,0].axis("off")

    axes[0,1].imshow(image1, cmap="gray")
    axes[0,1].set_title("Original 1")
    axes[0,1].axis("off")
    

    axes[1,0].imshow(recified_image0, cmap="gray")
    axes[1,0].set_title("rectified 0")
    axes[1,0].axis("off")

    axes[1,1].imshow(recified_image1, cmap="gray")
    axes[1,1].set_title("rectified 1")
    axes[1,1].axis("off")

    sift = cv2.SIFT_create()
    kp0, dt0 = sift.detectAndCompute(image_undistorted0, None)
    kp1, dt1 = sift.detectAndCompute(image_undistorted1, None)
    
    matcher = cv2.BFMatcher(normType=cv2.NORM_L2)
    matches = matcher.knnMatch(dt0, dt1, k=2)
    
    good_matches = []
    
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)
    
    pt0 = np.array([kp0[m.queryIdx].pt for m in good_matches])
    pt1 = np.array([kp1[m.trainIdx].pt for m in good_matches])

    # Vertical alignment error
    vertical_error = np.abs(pt0[:, 1] - pt1[:, 1])
    print('Without rectification')
    print(f"Left keypoints: {len(kp0)}")
    print(f"Right keypoints: {len(kp1)}")
    print(f"Good matches: {len(good_matches)}")
    print(f"Mean vertical error: {np.mean(vertical_error):.4f} px")
    print(f"Median vertical error: {np.median(vertical_error):.4f} px")
    print(f"Std vertical error: {np.std(vertical_error):.4f} px")
    print(f"95th percentile: {np.percentile(vertical_error, 95):.4f} px")
    print(f"Max vertical error: {np.max(vertical_error):.4f} px")
    print("\n\n\n")

    kp0, dt0 = sift.detectAndCompute(recified_image0, None)
    kp1, dt1 = sift.detectAndCompute(recified_image1, None)
    
    matcher = cv2.BFMatcher(normType=cv2.NORM_L2)
    matches = matcher.knnMatch(dt0, dt1, k=2)
    
    good_matches = []
    
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)
    
    pt0 = np.array([kp0[m.queryIdx].pt for m in good_matches])
    pt1 = np.array([kp1[m.trainIdx].pt for m in good_matches])


    matched_image = cv2.drawMatches(
        recified_image0, kp0,
        recified_image1, kp1,
        good_matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    # Vertical alignment error
    vertical_error_rectified = np.abs(pt0[:, 1] - pt1[:, 1])

    # Statistics
    print('With rectification')
    print(f"Left keypoints: {len(kp0)}")
    print(f"Right keypoints: {len(kp1)}")
    print(f"Good matches: {len(good_matches)}")
    print(f"Mean vertical error: {np.mean(vertical_error_rectified):.4f} px")
    print(f"Median vertical error: {np.median(vertical_error_rectified):.4f} px")
    print(f"Std vertical error: {np.std(vertical_error_rectified):.4f} px")
    print(f"95th percentile: {np.percentile(vertical_error_rectified, 95):.4f} px")
    print(f"Max vertical error: {np.max(vertical_error_rectified):.4f} px")

    plt.figure(figsize=(16, 8))
    plt.imshow(cv2.cvtColor(matched_image, cv2.COLOR_BGR2RGB))
    plt.title("SIFT stereo correspondences")
    plt.axis("off")


    plt.show()
main()