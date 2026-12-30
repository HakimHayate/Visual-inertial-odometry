# Visual Odometry

Stereo visual odometry project in development, using the EuRoC dataset.
Current work focuses on image undistortion, stereo rectification, 3D reconstruction and visual odometry.

## Setup

Requires Python 3.14+ and `uv`.

```sh
uv sync
```

## Structure

```text
src/vo/       Core geometry, image processing, stereo, and dataset modules
scripts/      Evaluation and visualization scripts
tests/        Unit tests
notes/logs/   Development notes
machine_hall/ Local EuRoC data (excluded from Git)
```

## Evaluations

Place the EuRoC data in `machine_hall/` and update the dataset paths in the
evaluation scripts to match your local setup. Run from the repository root:

```sh
uv run python scripts/evaluate_undistortion.py
uv run python scripts/evaluate_rectification.py
```

The synthetic alignment experiment compares direct alignment with RANSAC and
an inlier-refined estimate:

```sh
uv run python scripts/evaluate_alignment.py
```

One synthetic run with corrupted correspondences produced the following results:

| Method | Euler-angle difference norm | Translation error |
| --- | ---: | ---: |
| Direct alignment | 1.0851° | 3.4557 m |
| RANSAC hypothesis | 0.0823° | 0.0887 m |
| Refined on RANSAC inliers | 0.0039° | 0.0057 m |

The RANSAC hypothesis had 648 inliers. These numbers describe a single
synthetic run, not EuRoC odometry accuracy. See the [experiment notes](notes/experiments/alignment.md)
for the setup and limitations.

## Tests

```sh
uv run pytest
```
