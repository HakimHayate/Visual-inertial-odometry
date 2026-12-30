# Synthetic point-cloud alignment

## Goal

Compare direct rigid alignment with a RANSAC hypothesis and a transform refitted
using its inliers, when some point correspondences are incorrect.

## Experiment

The current [evaluation script](../../scripts/evaluate_alignment.py) generates
1,000 target points uniformly in `[-100, 100]` on each axis with seed `40`.
It applies a known rotation and translation, then adds Gaussian noise with a
standard deviation of `0.1` per coordinate. It selects 20% of source rows for
shuffling and independently selects 20% for replacement with random points.
These selections can overlap, and shuffling can leave a row unchanged, so the
total number of incorrect correspondences is not necessarily 40%.

The current pose estimator defaults to a `0.5` distance threshold, 100 RANSAC
iterations, and seed `40`. It returns its best three-point hypothesis and its
inlier mask. The evaluation script refits the transform using that mask.

The reported angle is the Euclidean norm of the differences between the three
Euler angles in degrees. Translation error is the Euclidean distance between
the estimated and known translations, in metres when cloud coordinates are
interpreted in metres.

## Observed result

The following values were supplied from one synthetic run. The script's current
settings above describe the inspected version; the exact settings used for the
reported run have not been independently confirmed.

| Method | Euler-angle difference norm | Translation error |
| --- | ---: | ---: |
| Direct alignment | 1.0851° | 3.4557 m |
| RANSAC hypothesis | 0.0823° | 0.0887 m |
| Refined on RANSAC inliers | 0.0039° | 0.0057 m |

The RANSAC hypothesis reported 648 inliers. In this run, RANSAC reduced the
reported errors, and refitting on its inliers reduced them further. One run
does not establish performance across datasets or random seeds.

## Further evaluation

- Repeat over multiple seeds and outlier fractions, reporting median errors and
  a range or percentile band, along with runtime and failures.
- Preserve the ground-truth correspondence mask to measure accepted outliers and
  rejected correct matches at different thresholds.
- Measure rotation error using the relative rotation angle, which avoids Euler
  angle wrapping, and compare the methods on the same generated data.
- Keep synthetic alignment results separate from EuRoC trajectory evaluation.
