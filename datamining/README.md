# Weka data mining pipeline (IT160IU)

Hand-crafted features + Weka classifiers for GPDS signature verification. The deep model (ResT, repo root) is the improvement step that these are compared against.

| Step | File | Output |
|---|---|---|
| 1. Pre-processing, features, ARFF | `extract_features.py` | `data/*.arff`, `data/image_features.csv`, `data/summary.json` |
| 2 + 4. Weka classifiers, 10-fold CV, timing | `weka/src/WekaPipeline.java` | `weka/results/*.model`, `results_*.csv`, `results_*.txt` |

## 1. Extract features (Python, numpy + Pillow)

```bash
python datamining/extract_features.py --gpds-root "archive (3).zip"
```

`--gpds-root` takes the Kaggle zip ([GPDS 1-150](https://www.kaggle.com/datasets/adeelajmal/gpds-1150)) or an extracted folder. With the default `--seed 2026` the writer split and the test pairs are the same as in the ResT run, so `gpds_pairs_test.arff` is directly comparable with ResT's reported accuracy.

Each instance is one signature pair: `|features(reference) - features(query)|` for 367 per-image features, plus 4 distances. Class `genuine` = both genuine; `forged` = the query is a skilled forgery.

## 2. Run Weka (Java 11+, Weka 3.8.6)

`weka/lib/` holds `weka-stable-3.8.6.jar` and `bounce-0.18.jar` (from Maven Central). On Linux/macOS use `:` instead of `;` in the class path.

```bash
cd datamining/weka
javac -cp "lib/*" -d classes src/WekaPipeline.java

# all evaluations: writer-grouped 10-fold CV, standard 10-fold CV, hold-out + saved models
java -cp "lib/*;classes" WekaPipeline --data ../data/gpds_pairs.arff \
     --train ../data/gpds_pairs_train.arff --test ../data/gpds_pairs_test.arff \
     --out results --standard-cv

# same without the scan-size attributes (d_height_px, d_width_px, d_ink_area_px)
java -cp "lib/*;classes" WekaPipeline ... --drop-size

# score a saved model on any ARFF with the same header
java -cp "lib/*;classes" WekaPipeline --model results/RANDOMFOREST.model --test ../data/gpds_pairs_test.arff
```

Algorithms (`--algorithms`, default all four): `DECISIONTREE` (J48), `RANDOMFOREST`, `SVM` (linear SVM, hinge-loss SGD), `NAIVEBAYES`. `SMO` (exact SVM, logistic calibration) is also available but takes about 8 minutes per fold on this data.

The whole run takes roughly 10 minutes per feature set on an 8-core CPU; results are written after each model, so a stopped run keeps what finished.

### Which cross-validation to report

- **`grouped_cv`**: each fold holds out 15 whole writers. This matches the real use (new writers) and is the main result.
- **`standard_cv`**: Weka's usual stratified CV. Pairs from the same writer land in both the training and the test folds, so it is optimistic. Report it only to show that effect.
- **`holdout`**: the ResT split (120 train / 30 test writers), for the direct comparison with ResT.

### Known dataset bias

Forged signatures in this copy are on average larger than genuine ones (476 vs 345 px tall). Size differences alone separate about 69% of training pairs, which is likely a collection/scanning artifact rather than handwriting. Results are therefore reported both with all features and with `--drop-size`.

### Single-image bias check

`single_image_arff.py` writes one row per image (no reference signature) to `data/gpds_images*.arff`, with the same writer folds and ResT split, and prints how well each geometry feature separates genuine from forged on its own. Real verification needs a reference, so accuracy well above the 55.6% majority baseline here means the images themselves carry collection artifacts.

```bash
python datamining/single_image_arff.py
cd datamining/weka
java -cp "lib/*;classes" WekaPipeline --data ../data/gpds_images.arff \
     --train ../data/gpds_images_train.arff --test ../data/gpds_images_test.arff \
     --out results_single [--drop-size]
```
