import numpy as np

from vo.image_processing.interpolation import bilinear_interpolation


def Distorsion_model(x, y, coeff_distorsion):
    if len(coeff_distorsion) != 4:
        raise ValueError("Expected number of distorsion coeff : 4")

    k1, k2, p1, p2 = coeff_distorsion

    r = np.sqrt(x**2 + y**2)

    xd = (1 + k1 * r**2 + k2 * r**4) * x + (r**2 * p2 + 2 * (x * p2 + y * p1) * x)
    yd = (1 + k1 * r**2 + k2 * r**4) * y + (r**2 * p1 + 2 * (x * p2 + y * p1) * y)

    return xd, yd


def undistort_image(image, K, coeff_distorsion):
    H, W = image.shape[:2]
    K_inv = np.linalg.inv(K)

    image_undist = image.copy()

    for v in range(H):
        for u in range(W):
            ray = K_inv @ np.array([u, v, 1])

            x, y = ray[:2]

            xd, yd = Distorsion_model(x, y, coeff_distorsion)

            ud, vd, _ = K @ np.array([xd, yd, 1])

            u_min, v_min = int(np.floor(ud)), int(np.floor(vd))
            u_max, v_max = u_min + 1, v_min + 1

            if 0 <= u_min < W and u_max < W and 0 <= v_min < H and v_max < H:
                neighbors = np.array(
                    image[v_min : v_max + 1, u_min : u_max + 1], dtype=np.float32
                )
                image_undist[v, u] = round(
                    bilinear_interpolation(neighbors, t=ud - u_min, t_prime=vd - v_min)
                )

    return image_undist
