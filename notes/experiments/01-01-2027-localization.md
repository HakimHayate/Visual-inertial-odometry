# 2027-01-01 — Localization noise sweep

Five configurations, each with five shared synthetic trials. We varied only
localization noise (`sigma_px`): 0, 0.5, 1, 5 and 20 pixels per coordinate per
view. Each configuration used generator seed `0`, 1,000–9,999 initial points,
30% mismatches, and zero disparity noise. OpenCV's RNG was reset to seed `40`
for each configuration.

All three methods returned finite poses in every trial. Rotation and translation
columns show median errors; precision and recall are means over the five trials,
with outliers as the positive class.

| Noise (px) | Method | Rotation (°) | Translation (m) | Outlier precision | Outlier recall | Mean inliers |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | L2 | 0.000002 | 0.000000 | 1.0000 | 1.0000 | 3569.4 |
| 0 | Epipolar | 0.0601 | 0.0214 | 1.0000 | 0.9916 | 3581.0 |
| 0 | 2D epipolar | 0.1260 | 0.0442 | 0.9550 | 0.9765 | 3545.0 |
| 0.5 | L2 | 0.0084 | 0.0008 | 0.9233 | 1.0000 | 3411.6 |
| 0.5 | Epipolar | 0.0785 | 0.0348 | 0.9761 | 0.9862 | 3549.2 |
| 0.5 | 2D epipolar | 0.0685 | 0.0227 | 0.9348 | 0.9722 | 3508.2 |
| 1 | L2 | 0.0349 | 0.0023 | 0.6322 | 1.0000 | 2569.0 |
| 1 | Epipolar | 0.1120 | 0.0291 | 0.8453 | 0.9820 | 3254.2 |
| 1 | 2D epipolar | 0.0638 | 0.0445 | 0.8746 | 0.9769 | 3424.8 |
| 5 | L2 | 0.5341 | 0.0159 | 0.3386 | 1.0000 | 521.8 |
| 5 | Epipolar | 0.5278 | 0.0905 | 0.4503 | 0.9795 | 1683.8 |
| 5 | 2D epipolar | 0.1722 | 0.0869 | 0.4871 | 0.9721 | 1940.8 |
| 20 | L2 | 2.0272 | 0.1263 | 0.3026 | 1.0000 | 37.8 |
| 20 | Epipolar | 2.8855 | 0.2824 | 0.3246 | 0.9817 | 517.2 |
| 20 | 2D epipolar | 0.9078 | 0.1753 | 0.3369 | 0.9761 | 612.0 |

L2 used `eps=0.1 m`, 1,000 iterations. Custom epipolar used `eps=0.001`, 100
iterations. Both used seed `40` and inlier refinement. OpenCV used `0.01` in
normalized image coordinates and `prob=0.6`, followed by a 3D fit.

Increasing localization noise reduced outlier precision for all methods with
these fixed thresholds. The 2D method had the lowest median rotation error at
5 and 20 px, while L2 had the lowest median translation error across this sweep.
Results are synthetic, use only five trials per setting, and do not compare
depth uncertainty. Thresholds have different meanings; the custom epipolar
residual depends on translation scale, and failure handling remains incomplete.
