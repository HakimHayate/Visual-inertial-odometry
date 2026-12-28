from vo.geometry.camera import backproject
from vo.odometry.pose_estimate import estimate_transformation

def triangulate(pixels_source, depth_source, pixels_target, depth_target, K):
    source_cloud = backproject(pixels_source, depth_source, K)
    target_cloud = backproject(pixels_target, depth_target, K)

    return estimate_transformation(source_cloud, target_cloud)

    