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

## Tests

```sh
uv run pytest
```
