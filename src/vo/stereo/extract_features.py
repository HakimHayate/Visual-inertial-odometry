import numpy as np
import cv2

def compute_disparity(image1, image2):

    if image1.shape[:2] != image2.shape[:2]:
        raise ValueError('Image shapes dont match !')
    
    H, W = image1.shape
    disparity = np.zeros_like(image1)
    for v in range(1, H-1):
        
        for u in range(1, W-1):
            # Look for correspondance of (u, v) 
            best_u = -1
            best_score = np.inf
            neighbors1 = image1[v-1: v+2, u-1:u+2]
            u_min, u_max = max(1, u - 20), min(W-1, u+20)
            for u_prime in range(u_min, u_max):
                neighbors2 = image2[v-1: v+2, u_prime-1:u_prime+2] 
                score = np.mean(np.abs(neighbors1 - neighbors2))

                if score < best_score:
                    best_score = score
                    best_u = u_prime

            disparity[v, u] = np.abs(best_u - u)

    return disparity
                
def compute_disparity_opencv(image_left, image_right):

    block_size = 5
    min_disparity = 5
    num_disparities = 192

    stereo = cv2.StereoSGBM_create(
        minDisparity=min_disparity,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * block_size**2,
        P2=32 * block_size**2,
        disp12MaxDiff=1,
        preFilterCap=31,
        uniquenessRatio=10,
        speckleWindowSize=0,
        speckleRange=0,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )

    disparity = stereo.compute(image_left, image_right)

    disparity = disparity.astype(np.float32) / 16.0
    disparity[disparity < min_disparity] = np.nan

    return disparity

def compute_disparity_optimized(image_left, image_right):
    image_left = image_left.astype(np.float32)
    image_right = image_right.astype(np.float32)
    disparity = None
    prev_cost = None
    H, W = image_left.shape

    K = np.ones((30,30))
    for d in range(50, 200):
        temp = np.zeros_like(image_left)
        temp[:, d:] = image_right[:, :W-d]
        diff = np.abs(image_left - temp)

        cost = cv2.filter2D(diff, ddepth=-1, kernel=K)

        if prev_cost is None:
            disparity = np.ones_like(image_right) * d
            prev_cost = cost
            continue

        mask = prev_cost > cost
        disparity[mask] = d

        prev_cost[mask] = cost[mask]
    return disparity

def extract_cloud(disparity, K, B):
    H, W = disparity.shape[:2]
    disparity = disparity.reshape((-1, 1))
    depth = np.zeros_like(disparity)
    
    mask = disparity>0
    depth[mask] = K[0, 0] * B / disparity[mask]
    
    rows, cols = np.indices((H, W))

    pixels = np.column_stack((
        cols.ravel(),
        rows.ravel(),
        np.ones(H * W)
    ))

    cloud = depth * pixels @ np.linalg.inv(K).T

    return cloud, depth

