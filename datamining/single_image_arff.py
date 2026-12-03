"""Single-image bias check: can genuine vs. forged be told apart WITHOUT a reference?

Real verification compares a query with a reference signature of the same
writer. If a classifier can separate genuine from forged images on their own,
with writers it has never seen, the dataset carries collection artifacts
(scan size, pen, paper, resolution) rather than handwriting evidence. This
script turns data/image_features.csv (written by extract_features.py) into
ARFF files for the same Weka pipeline:

    gpds_images.arff        all 8,100 images; first attribute writer_fold
                            (same writer-to-fold mapping as gpds_pairs.arff)
    gpds_images_train.arff  images of the 120 ResT training writers
    gpds_images_test.arff   images of the 30 ResT test writers

It also prints, for each geometry feature, the hold-out accuracy of the best
single threshold (chosen on the training writers) to show which artifacts
carry the signal. Class balance is 24 genuine / 30 forged per writer, so the
majority-class baseline is 55.6%.

Usage:

    python datamining/single_image_arff.py [--data-dir datamining/data]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np


GEOMETRY = [
    "height_px", "width_px", "aspect_ratio", "ink_area_px", "ink_density",
    "centroid_x", "centroid_y", "orientation_deg", "eccentricity",
    "ink_intensity_mean", "ink_intensity_std", "row_transitions", "col_transitions",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    return parser.parse_args()


def write_arff(path: Path, relation: str, names: list[str], rows: list[tuple[str, str, list[str]]],
               folds: dict[str, int] | None, fold_count: int) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"% {relation}: one GPDS image per row, hand-crafted features, no reference signature.\n")
        handle.write("% Bias check only: real verification needs a reference. Remove writer_fold before training.\n")
        handle.write(f"@RELATION {relation}\n\n")
        if folds is not None:
            values = ",".join(str(fold) for fold in range(1, fold_count + 1))
            handle.write(f"@ATTRIBUTE writer_fold {{{values}}}\n")
        for name in names:
            handle.write(f"@ATTRIBUTE {name} NUMERIC\n")
        handle.write("@ATTRIBUTE class {genuine,forged}\n\n@DATA\n")
        for writer, kind, values in rows:
            prefix = f"{folds[writer]}," if folds is not None else ""
            handle.write(f"{prefix}{','.join(values)},{kind}\n")


def best_threshold_accuracy(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray) -> tuple[float, float]:
    """Pick the threshold and direction with the best training accuracy; return (train, test) accuracy."""
    candidates = np.unique(np.quantile(train_x, np.linspace(0, 1, 201)))
    best = (-1.0, 0.0, True)
    for threshold in candidates:
        for above_is_forged in (True, False):
            predicted = (train_x > threshold) if above_is_forged else (train_x <= threshold)
            accuracy = float((predicted == train_y).mean())
            if accuracy > best[0]:
                best = (accuracy, threshold, above_is_forged)
    accuracy, threshold, above_is_forged = best
    predicted = (test_x > threshold) if above_is_forged else (test_x <= threshold)
    return accuracy, float((predicted == test_y).mean())


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    seed, fold_count = summary["seed"], summary["folds"]
    test_writers = set(summary["test_writers"])

    with (data_dir / "image_features.csv").open(encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = [(line[0], line[1], line[3:]) for line in reader]
    names = header[3:]

    # Same writer-to-fold mapping as extract_features.py, so pair and image CV folds agree.
    fold_order = sorted({writer for writer, _, _ in rows})
    random.Random(seed).shuffle(fold_order)
    folds = {writer: index % fold_count + 1 for index, writer in enumerate(fold_order)}

    train_rows = [row for row in rows if row[0] not in test_writers]
    test_rows = [row for row in rows if row[0] in test_writers]
    write_arff(data_dir / "gpds_images.arff", "gpds_images", names, rows, folds, fold_count)
    write_arff(data_dir / "gpds_images_train.arff", "gpds_images_train", names, train_rows, None, fold_count)
    write_arff(data_dir / "gpds_images_test.arff", "gpds_images_test", names, test_rows, None, fold_count)
    print(f"Wrote gpds_images*.arff: {len(rows)} images (train {len(train_rows)}, test {len(test_rows)})")

    def matrix(selected: list[tuple[str, str, list[str]]]) -> tuple[np.ndarray, np.ndarray]:
        x = np.array([[float(v) for v in values] for _, _, values in selected])
        y = np.array([kind == "forged" for _, kind, _ in selected])
        return x, y

    train_x, train_y = matrix(train_rows)
    test_x, test_y = matrix(test_rows)
    print(f"\nMajority baseline (always 'forged'): train {train_y.mean():.1%}, test {test_y.mean():.1%}")
    print("\nSingle-feature threshold (chosen on train writers), geometry features:")
    print(f"{'feature':<20}{'genuine mean':>14}{'forged mean':>14}{'effect d':>10}{'train acc':>11}{'test acc':>10}")
    for name in GEOMETRY:
        i = names.index(name)
        genuine, forged = train_x[~train_y, i], train_x[train_y, i]
        pooled = np.sqrt((genuine.var() + forged.var()) / 2) or 1.0
        effect = (forged.mean() - genuine.mean()) / pooled
        train_acc, test_acc = best_threshold_accuracy(train_x[:, i], train_y, test_x[:, i], test_y)
        print(f"{name:<20}{genuine.mean():>14.3f}{forged.mean():>14.3f}{effect:>10.2f}{train_acc:>11.1%}{test_acc:>10.1%}")


if __name__ == "__main__":
    main()
