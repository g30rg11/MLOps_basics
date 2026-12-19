"""Create and validate the Wine CSV shared with Airflow."""

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine


def export_wine(path: Path) -> None:
    """Publish the complete file atomically so the sensor cannot see partial rows."""
    wine = load_wine()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([*wine.feature_names, "target"])
        for row, label in zip(wine.data, wine.target, strict=True):
            writer.writerow([*row, label])
    temporary.replace(path)


def read_wine(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Require the same feature order and class labels as the training pipeline."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        if next(reader, None) != [*load_wine().feature_names, "target"]:
            raise ValueError("Expected 13 Wine features in order followed by target")
        rows = np.asarray(list(reader), dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != 14 or not np.isfinite(rows).all():
        raise ValueError("Expected non-empty rows of 14 finite numbers")
    labels, counts = np.unique(rows[:, -1], return_counts=True)
    if not np.array_equal(labels, [0, 1, 2]) or counts.min() < 2 or len(rows) < 11:
        raise ValueError(
            "Need at least 11 rows with at least two of each class 0, 1, 2"
        )
    return rows[:, :-1], rows[:, -1].astype(np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "check"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        export_wine(args.path)
    features, _ = read_wine(args.path)
    print(f"{args.path}: {len(features)} rows, {features.shape[1]} features")


if __name__ == "__main__":
    main()
