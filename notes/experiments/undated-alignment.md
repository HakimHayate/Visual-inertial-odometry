# Alignment experiment — date unrecorded

One synthetic run with corrupted correspondences produced:

| Method | Euler-angle difference norm | Translation error |
| --- | ---: | ---: |
| Direct alignment | 1.0851° | 3.4557 m |
| RANSAC hypothesis | 0.0823° | 0.0887 m |
| Refined on RANSAC inliers | 0.0039° | 0.0057 m |

RANSAC found 648 inliers. The exact settings for this run were not recorded;
the result is illustrative and does not establish performance across datasets.
