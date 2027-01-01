import numpy as np

from vo.utils import euler_to_R


def generate_random_K(rng, width=640, height=480):
    fx = rng.uniform(300, 700)
    fy = fx

    cx = (width - 1) / 2
    cy = (height - 1) / 2

    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])


def generate_cloud(K, N, rng):
    width, height = K[0, -1] * 2, K[1, -1] * 2
    u = rng.uniform(0, width, N)
    v = rng.uniform(0, height, N)
    Z = rng.uniform(2, 30, N)

    X = (u - K[0, 2]) * Z / K[0, 0]
    Y = (v - K[1, 2]) * Z / K[1, 1]

    return np.column_stack((X, Y, Z))


def add_depth_noise(cloud, K, baseline, sigma_d, rng):
    Z = cloud[:, -1]

    sigma_z = sigma_d * Z**2 / (K[0, 0] * baseline)
    noise = rng.normal(0, sigma_z)
    Z_noisy = Z + noise

    return cloud * (Z_noisy / Z)[:, None]


def add_mismatch(cloud, outlier_ratio, rng):
    count = int(outlier_ratio * len(cloud))

    indices = rng.choice(len(cloud), count, replace=False)

    corrupted = cloud.copy()
    corrupted[indices] = corrupted[np.roll(indices, 1)]
    inliers_mask = np.ones(len(cloud), dtype=np.bool)
    inliers_mask[indices] = False


    return corrupted, inliers_mask


def generate_random_pose(rng, max_angle=5.0, max_translation=0.2):
    # Euler angles in degrees
    roll, pitch, yaw = rng.uniform(-max_angle, max_angle, size=3)

    R = euler_to_R(roll, pitch, yaw)

    # Translation in meters
    t = rng.uniform(-max_translation, max_translation, size=3)

    return R, t


def visible_points(cloud, K, width=640, height=480):
    X, Y, Z = cloud.T

    u = K[0, 0] * X / Z + K[0, 2]
    v = K[1, 1] * Y / Z + K[1, 2]

    return (Z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)

def add_localization_noise(cloud, K, sigma_px, rng):
    """Add image-coordinate noise, with sigma_px measured in pixels."""
    noisy = cloud.copy()

    du = rng.normal(0, sigma_px, size=len(cloud))
    dv = rng.normal(0, sigma_px, size=len(cloud))

    Z = cloud[:, 2]

    noisy[:, 0] += du * Z / K[0, 0]
    noisy[:, 1] += dv * Z / K[1, 1]

    return noisy

def generate_data(
        rng,
    N=10000,
    baseline=0.15,
    sigma_d=1.20,
    outlier_ratio=0.7,
    sigma_px=0.1
):
    K = generate_random_K(rng)
    gt_R, gt_t = generate_random_pose(rng)

    # Ground truth
    gt_target_cloud = generate_cloud(K, N, rng)
    gt_source_cloud = gt_target_cloud @ gt_R.T + gt_t

    # Visibility
    valid = visible_points(gt_target_cloud, K) & visible_points(gt_source_cloud, K)

    gt_target_cloud = gt_target_cloud[valid]
    gt_source_cloud = gt_source_cloud[valid]

    # Measurement uncertainty
    target_cloud = add_depth_noise(gt_target_cloud, K, baseline, sigma_d, rng)
    source_cloud = add_depth_noise(gt_source_cloud, K, baseline, sigma_d, rng)

    target_cloud = add_localization_noise(target_cloud, K, sigma_px, rng)
    source_cloud = add_localization_noise(source_cloud, K, sigma_px, rng)

    # Reject invalid measurements
    valid = (target_cloud[:, 2] > 0) & (source_cloud[:, 2] > 0)

    target_cloud = target_cloud[valid]
    source_cloud = source_cloud[valid]

    # Temporal mismatches
    source_cloud, inliers_mask = add_mismatch(source_cloud, outlier_ratio, rng)

    return source_cloud, target_cloud, gt_R, gt_t, K, inliers_mask
