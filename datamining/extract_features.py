"""Extract hand-crafted signature features from GPDS and write Weka ARFF files.

This is the pre-processing step (handout Step 1) of the Weka pipeline. Each
image is cleaned the same way ResT cleans it (Gaussian blur, Otsu threshold,
crop to the ink), then described by a fixed-length feature vector:

    geometry      height, width, aspect ratio, ink area/density, centroid,
                  orientation, eccentricity, ink intensity mean/std
    profiles      horizontal (8 bins) and vertical (16 bins) ink projections
    grid          ink density in a 4 x 8 grid
    transitions   mean background-to-ink transitions per row / column
    HOG           9-bin gradient histograms in 4 x 8 cells (64 x 128 image)
    LBP           rotation-invariant uniform LBP(8, 1) histogram over ink

Verification is a pair problem (is the query by the same writer as the
reference?), so every Weka instance is one pair of signatures: the absolute
difference of the two feature vectors plus a few whole-vector distances.
This "dichotomy transformation" keeps the classifier writer-independent, like
ResT, so the Weka models and ResT answer the same question on the same pairs.

Outputs (in --output-dir):

    gpds_pairs.arff        all 150 writers; first attribute writer_fold
                           (1-10) for writer-grouped 10-fold cross-validation.
                           Remove it before training.
    gpds_pairs_train.arff  the 120 ResT training writers
    gpds_pairs_test.arff   the 30 ResT test writers, with exactly the pairs
                           ResT was evaluated on (same seed and sampling)
    image_features.csv     one row per image, for data analysis
    summary.json           counts, timings, and per-class feature statistics

Usage:

    python datamining/extract_features.py --gpds-root "archive (3).zip"
    python datamining/extract_features.py --gpds-root /data/gpds --output-dir out

--gpds-root accepts the Kaggle zip or an extracted folder, as a relative or
absolute path. Only numpy and Pillow are needed.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import time
import zipfile

import numpy as np
from PIL import Image, ImageFilter


# Kept identical to train_gpds_sampled.py so writer ids, the writer split and
# the sampled pairs match the ResT experiment. That module imports torch, so
# the logic is mirrored here instead of imported.
GPDS_PATTERN = re.compile(r"^(cf|c)-(\d+)-(\d+)(?: \(Copy\))?\.[^.]+$", re.I)

NORM_HEIGHT = 64
NORM_WIDTH = 128
GRID_ROWS, GRID_COLS = 4, 8
HOG_CELL = 16
HOG_BINS = 9
H_PROFILE_BINS = 8
V_PROFILE_BINS = 16
LBP_BINS = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpds-root", type=Path, required=True, help="Kaggle GPDS 1-150 zip or extracted folder")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--train-writers", type=int, default=120)
    parser.add_argument("--pairs-per-writer", type=int, default=64, help="balanced pairs per writer (half genuine)")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026, help="must match the ResT run to reproduce its split")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="parallel feature-extraction processes")
    return parser.parse_args()


def scan_gpds(root: Path) -> dict[str, dict[str, list[Path]]]:
    """Mirror of train_gpds_sampled.scan_gpds."""

    if not root.exists():
        raise FileNotFoundError(f"GPDS root does not exist: {root}")

    writers: dict[str, dict[str, list[Path]]] = {}
    seen: set[tuple[str, str, int]] = set()
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        match = GPDS_PATTERN.match(path.name)
        if not match:
            continue
        prefix, writer_text, sample_text = match.groups()
        writer = f"gpds:{int(writer_text):03d}"
        kind = "forged" if prefix.lower() == "cf" else "genuine"
        key = (writer, kind, int(sample_text))
        if key in seen:
            continue
        seen.add(key)
        writers.setdefault(writer, {"genuine": [], "forged": []})[kind].append(path)

    if len(writers) != 150:
        raise RuntimeError(f"Expected 150 GPDS writers, found {len(writers)} at {root}")
    for writer, samples in writers.items():
        samples["genuine"].sort()
        samples["forged"].sort()
        if len(samples["genuine"]) != 24 or len(samples["forged"]) != 30:
            raise RuntimeError(
                f"{writer}: expected 24 genuine/30 forged, found "
                f"{len(samples['genuine'])}/{len(samples['forged'])}"
            )
    return writers


def split_writers(writer_ids: list[str], train_count: int, seed: int) -> tuple[list[str], list[str]]:
    """Mirror of train_gpds_sampled.split_writers."""

    if train_count <= 0 or train_count >= len(writer_ids):
        raise ValueError("--train-writers must be between 1 and 149")
    shuffled = sorted(writer_ids)
    random.Random(seed).shuffle(shuffled)
    return sorted(shuffled[:train_count]), sorted(shuffled[train_count:])


def sample_pairs(
    writers: dict[str, dict[str, list[Path]]], writer_ids: list[str], pairs_per_writer: int, seed: int
) -> list[tuple[str, Path, Path, int]]:
    """Mirror of CedarPairDataset.resample(0); also returns each pair's writer.

    Label 1 = genuine/genuine pair, 0 = genuine/skilled-forgery pair.
    """

    rng = random.Random(seed)
    pairs: list[tuple[str, Path, Path, int]] = []
    positive_count = pairs_per_writer // 2
    negative_count = pairs_per_writer - positive_count
    for writer in writer_ids:
        genuine = writers[writer]["genuine"]
        forged = writers[writer]["forged"]
        for first, second in rng.sample(list(combinations(genuine, 2)), positive_count):
            pairs.append((writer, first, second, 1))
        for first, second in rng.sample(list(product(genuine, forged)), negative_count):
            pairs.append((writer, first, second, 0))
    rng.shuffle(pairs)
    return pairs


def otsu_threshold(image: np.ndarray) -> int:
    """Vectorised equivalent of train_cedar.otsu_threshold."""

    histogram = np.bincount(image.reshape(-1), minlength=256).astype(np.float64)
    levels = np.arange(256, dtype=np.float64)
    background_weight = np.cumsum(histogram)
    foreground_weight = image.size - background_weight
    background_sum = np.cumsum(levels * histogram)
    total_sum = background_sum[-1]
    valid = (background_weight > 0) & (foreground_weight > 0)
    if not valid.any():
        return 127
    background_mean = np.divide(background_sum, background_weight, out=np.zeros(256), where=valid)
    foreground_mean = np.divide(total_sum - background_sum, foreground_weight, out=np.zeros(256), where=valid)
    variance = np.where(valid, background_weight * foreground_weight * (background_mean - foreground_mean) ** 2, -1.0)
    return int(np.argmax(variance))


def feature_names() -> list[str]:
    names = [
        "height_px", "width_px", "aspect_ratio", "ink_area_px", "ink_density",
        "centroid_x", "centroid_y", "orientation_deg", "eccentricity",
        "ink_intensity_mean", "ink_intensity_std",
    ]
    names += [f"hprofile_{i}" for i in range(H_PROFILE_BINS)]
    names += [f"vprofile_{i}" for i in range(V_PROFILE_BINS)]
    names += [f"grid_r{r}c{c}" for r in range(GRID_ROWS) for c in range(GRID_COLS)]
    names += ["row_transitions", "col_transitions"]
    names += [
        f"hog_r{r}c{c}_b{b}"
        for r in range(NORM_HEIGHT // HOG_CELL)
        for c in range(NORM_WIDTH // HOG_CELL)
        for b in range(HOG_BINS)
    ]
    names += [f"lbp_{i}" for i in range(LBP_BINS)]
    return names


FEATURE_NAMES = feature_names()
HOG_SLICE = slice(FEATURE_NAMES.index("hog_r0c0_b0"), FEATURE_NAMES.index("lbp_0"))
LBP_SLICE = slice(FEATURE_NAMES.index("lbp_0"), len(FEATURE_NAMES))
GRID_SLICE = slice(FEATURE_NAMES.index("grid_r0c0"), FEATURE_NAMES.index("row_transitions"))
PAIR_DISTANCE_NAMES = ["dist_all_l1", "dist_hog_cosine", "dist_lbp_chi2", "dist_grid_l1"]


def binned(profile: np.ndarray, bins: int) -> np.ndarray:
    return np.array([chunk.sum() for chunk in np.array_split(profile, bins)])


def hog(image: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(image)
    gy = np.zeros_like(image)
    gx[:, 1:-1] = image[:, 2:] - image[:, :-2]
    gy[1:-1, :] = image[2:, :] - image[:-2, :]
    magnitude = np.hypot(gx, gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0
    bins = (angle // (180.0 / HOG_BINS)).astype(np.int64) % HOG_BINS
    rows, cols = image.shape[0] // HOG_CELL, image.shape[1] // HOG_CELL
    cell_row = np.arange(image.shape[0])[:, None] // HOG_CELL
    cell_col = np.arange(image.shape[1])[None, :] // HOG_CELL
    index = (cell_row * cols + cell_col) * HOG_BINS + bins
    histogram = np.bincount(index.ravel(), weights=magnitude.ravel(), minlength=rows * cols * HOG_BINS)
    histogram = histogram.reshape(rows * cols, HOG_BINS)
    histogram /= np.linalg.norm(histogram, axis=1, keepdims=True) + 1e-6
    return histogram.ravel()


def lbp_riu2(gray: np.ndarray, ink: np.ndarray) -> np.ndarray:
    """Rotation-invariant uniform LBP(8, 1) histogram over ink pixels."""

    # Only ink pixels are coded, so gather their neighbours instead of coding the whole crop.
    ys, xs = np.nonzero(ink[1:-1, 1:-1])
    if len(ys) == 0:
        return np.zeros(LBP_BINS)
    ys += 1
    xs += 1
    center = gray[ys, xs]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    bits = np.stack([gray[ys + dy, xs + dx] >= center for dy, dx in offsets]).astype(np.int8)
    transitions = np.abs(bits - np.roll(bits, 1, axis=0)).sum(axis=0)
    codes = np.where(transitions <= 2, bits.sum(axis=0), LBP_BINS - 1)
    histogram = np.bincount(codes, minlength=LBP_BINS).astype(np.float64)
    return histogram / max(histogram.sum(), 1.0)


def image_features(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        grayscale = source.convert("L").filter(ImageFilter.GaussianBlur(0.8))
    pixels = np.asarray(grayscale, dtype=np.uint8)
    ink = pixels <= otsu_threshold(pixels)
    ys, xs = np.nonzero(ink)
    if len(xs) == 0:
        return np.zeros(len(FEATURE_NAMES))

    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ink = ink[top:bottom, left:right]
    gray = pixels[top:bottom, left:right].astype(np.float64)
    height, width = ink.shape
    ys = ys - top
    xs = xs - left

    area = float(len(xs))
    mu20 = np.mean((xs - xs.mean()) ** 2)
    mu02 = np.mean((ys - ys.mean()) ** 2)
    mu11 = np.mean((xs - xs.mean()) * (ys - ys.mean()))
    spread = math.sqrt(4 * mu11**2 + (mu20 - mu02) ** 2)
    major, minor = (mu20 + mu02 + spread) / 2, (mu20 + mu02 - spread) / 2
    intensity = 255.0 - gray[ink]
    geometry = [
        height, width, width / height, area, area / (height * width),
        xs.mean() / width, ys.mean() / height,
        math.degrees(0.5 * math.atan2(2 * mu11, mu20 - mu02)),
        math.sqrt(max(0.0, 1 - minor / major)) if major > 0 else 0.0,
        intensity.mean() / 255.0, intensity.std() / 255.0,
    ]

    # Ink strength on black, stretched to a fixed size, for the layout features.
    strength = np.where(ink, 255.0 - gray, 0.0).astype(np.uint8)
    normalized = Image.fromarray(strength, mode="L").resize((NORM_WIDTH, NORM_HEIGHT), Image.Resampling.BILINEAR)
    norm = np.asarray(normalized, dtype=np.float64) / 255.0
    total = max(norm.sum(), 1e-6)
    h_profile = binned(norm.sum(axis=1), H_PROFILE_BINS) / total
    v_profile = binned(norm.sum(axis=0), V_PROFILE_BINS) / total
    grid = norm.reshape(GRID_ROWS, NORM_HEIGHT // GRID_ROWS, GRID_COLS, NORM_WIDTH // GRID_COLS).mean(axis=(1, 3))
    binary = (norm > 0.2).astype(np.int8)
    row_transitions = (np.diff(binary, axis=1) == 1).sum(axis=1).mean()
    col_transitions = (np.diff(binary, axis=0) == 1).sum(axis=0).mean()

    return np.concatenate(
        [
            geometry, h_profile, v_profile, grid.ravel(), [row_transitions, col_transitions],
            hog(norm), lbp_riu2(gray, ink),
        ]
    )


def pair_vector(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    hog_a, hog_b = first[HOG_SLICE], second[HOG_SLICE]
    lbp_a, lbp_b = first[LBP_SLICE], second[LBP_SLICE]
    cosine = 1 - hog_a @ hog_b / (np.linalg.norm(hog_a) * np.linalg.norm(hog_b) + 1e-12)
    chi2 = 0.5 * np.sum((lbp_a - lbp_b) ** 2 / (lbp_a + lbp_b + 1e-12))
    difference = np.abs(first - second)
    distances = [difference.sum(), cosine, chi2, difference[GRID_SLICE].sum()]
    return np.concatenate([difference, distances])


def write_arff(
    path: Path, relation: str, rows: list[tuple[np.ndarray, int]], folds: list[int] | None, fold_count: int
) -> None:
    attributes = [f"d_{name}" for name in FEATURE_NAMES] + PAIR_DISTANCE_NAMES
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"% {relation}: GPDS signature pairs, |feature(reference) - feature(query)|.\n")
        handle.write("% class genuine = both signatures genuine; forged = query is a skilled forgery.\n")
        if folds is not None:
            handle.write("% writer_fold groups writers for 10-fold CV; remove it before training.\n")
        handle.write(f"@RELATION {relation}\n\n")
        if folds is not None:
            values = ",".join(str(fold) for fold in range(1, fold_count + 1))
            handle.write(f"@ATTRIBUTE writer_fold {{{values}}}\n")
        for name in attributes:
            handle.write(f"@ATTRIBUTE {name} NUMERIC\n")
        handle.write("@ATTRIBUTE class {genuine,forged}\n\n@DATA\n")
        for index, (vector, label) in enumerate(rows):
            values = ",".join(f"{value:.6g}" for value in vector)
            prefix = f"{folds[index]}," if folds is not None else ""
            handle.write(f"{prefix}{values},{'genuine' if label else 'forged'}\n")


def resolve_root(gpds_root: Path, workspace: Path) -> Path:
    gpds_root = gpds_root.expanduser().resolve()
    if gpds_root.is_file() and zipfile.is_zipfile(gpds_root):
        print(f"Extracting {gpds_root.name} to a temporary folder ...")
        with zipfile.ZipFile(gpds_root) as archive:
            archive.extractall(workspace)
        return workspace
    return gpds_root


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="gpds_") as workspace:
        root = resolve_root(args.gpds_root, Path(workspace))
        writers = scan_gpds(root)
        writer_ids = sorted(writers)
        train_writers, test_writers = split_writers(writer_ids, args.train_writers, args.seed)

        # Same seeds as train_gpds_sampled.py: the test pairs are ResT's test pairs.
        train_pairs = sample_pairs(writers, train_writers, args.pairs_per_writer, args.seed)
        test_pairs = sample_pairs(writers, test_writers, args.pairs_per_writer, args.seed + 100_000)

        fold_order = list(writer_ids)
        random.Random(args.seed).shuffle(fold_order)
        writer_fold = {writer: index % args.folds + 1 for index, writer in enumerate(fold_order)}

        images = [(writer, kind, path) for writer in writer_ids for kind in ("genuine", "forged") for path in writers[writer][kind]]
        print(f"Extracting features from {len(images)} images with {args.workers} workers ...")
        extract_started = time.perf_counter()
        features: dict[Path, np.ndarray] = {}
        csv_lines = [",".join(["writer", "kind", "file"] + FEATURE_NAMES)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            vectors = pool.map(image_features, [path for _, _, path in images], chunksize=32)
            for count, ((writer, kind, path), vector) in enumerate(zip(images, vectors), start=1):
                features[path] = vector
                csv_lines.append(",".join([writer, kind, path.name] + [f"{v:.6g}" for v in vector]))
                if count % 1000 == 0:
                    print(f"  {count}/{len(images)} images")
        extract_seconds = time.perf_counter() - extract_started

        def rows(pairs: list[tuple[str, Path, Path, int]]) -> list[tuple[np.ndarray, int]]:
            return [(pair_vector(features[first], features[second]), label) for _, first, second, label in pairs]

        all_pairs = train_pairs + test_pairs
        write_arff(output_dir / "gpds_pairs.arff", "gpds_pairs", rows(all_pairs), [writer_fold[p[0]] for p in all_pairs], args.folds)
        write_arff(output_dir / "gpds_pairs_train.arff", "gpds_pairs_train", rows(train_pairs), None, args.folds)
        write_arff(output_dir / "gpds_pairs_test.arff", "gpds_pairs_test", rows(test_pairs), None, args.folds)
        (output_dir / "image_features.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

        stats = {}
        for kind in ("genuine", "forged"):
            matrix = np.array([features[path] for samples in writers.values() for path in samples[kind]])
            stats[kind] = {
                name: {"mean": float(matrix[:, i].mean()), "std": float(matrix[:, i].std())}
                for i, name in enumerate(FEATURE_NAMES[:11])
            }

    summary = {
        "gpds_root": str(args.gpds_root),
        "seed": args.seed,
        "writers": len(writer_ids),
        "images": len(features),
        "train_writers": train_writers,
        "test_writers": test_writers,
        "pairs_per_writer": args.pairs_per_writer,
        "pairs": {"all": len(all_pairs), "train": len(train_pairs), "test": len(test_pairs)},
        "attributes_per_pair": len(FEATURE_NAMES) + len(PAIR_DISTANCE_NAMES),
        "features_per_image": len(FEATURE_NAMES),
        "folds": args.folds,
        "writers_per_fold": {str(f): sum(1 for v in writer_fold.values() if v == f) for f in range(1, args.folds + 1)},
        "feature_extraction_seconds": round(extract_seconds, 2),
        "total_seconds": round(time.perf_counter() - started, 2),
        "image_geometry_by_class": stats,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Images: {len(features)}  pairs: {len(all_pairs)} (train {len(train_pairs)}, test {len(test_pairs)})")
    print(f"Attributes per pair: {summary['attributes_per_pair']} + class")
    print(f"Feature extraction: {extract_seconds:.1f} s  total: {summary['total_seconds']:.1f} s")
    print(f"Wrote ARFF, CSV and summary to {output_dir}")


if __name__ == "__main__":
    main()
