# Plantar Pressure Gait Classification with JEPA

This repository contains the code from an internship project on plantar pressure maps. The goal was to pretrain an encoder without labels and then use its embeddings to separate gait events from two groups: events without neuropathy and events with neuropathy. The code was written during an internship at Chehim, which agreed to share it. The data is not included.

## Pipeline

Each walking event is stored as four 2D pressure maps: `P_contact`, `P_mean`, `P_peak` and `P_PTI`. The maps go through the following steps.

1. **Preprocessing.** Each map is cropped to the contact region and resized to 39 x 20. The foot is then rotated so its principal axis is vertical.
2. **Normalization.** Z-score statistics are computed on the training events of each fold only and applied to both splits.
3. **Self-supervised pretraining.** A transformer encoder is trained with a JEPA objective. The map is split into 3 x 4 patches. Target patches are predicted from context patches, and the regression targets come from an EMA copy of the encoder. No labels are used at this stage.
4. **Classification.** The encoder output is mean-pooled into an embedding for each event. The embedding can be concatenated with standardized tabular features. An RBF SVM or an XGBoost model is trained on top. Predictions are averaged per patient.

Evaluation uses 5-fold `GroupKFold` with the patient ID as the group. A patient never appears in both the training and the test split of the same fold. The reported metrics are the mean and standard deviation across folds.

## Results

Dataset: 54 patients (36 without neuropathy, 18 with), 532 walking events. Every number below is the mean ± standard deviation over 5 patient-grouped folds, with 10 or 11 test patients per fold.

**Main result:** `run5fold_xgboost.py`, patient-level prediction, JEPA embedding (128 values) combined with 20 regional and global pressure features, XGBoost head.

| Masking strategy | AUC | Accuracy | Balanced accuracy | F1 | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| random | 0.775 ± 0.097 | 0.760 ± 0.147 | 0.730 ± 0.140 | 0.609 ± 0.157 | 0.580 ± 0.238 | 0.879 ± 0.068 |
| anatomy | **0.779 ± 0.036** | 0.725 ± 0.112 | 0.720 ± 0.059 | 0.587 ± 0.075 | 0.620 ± 0.221 | 0.819 ± 0.180 |
| mixed | 0.719 ± 0.126 | 0.744 ± 0.103 | 0.698 ± 0.075 | 0.587 ± 0.129 | 0.553 ± 0.069 | 0.842 ± 0.150 |

Confusion matrix for the random strategy, summed over the 5 folds (54 patients):

| | predicted: no neuropathy | predicted: neuropathy |
|---|---|---|
| **true: no neuropathy** | 32 | 4 |
| **true: neuropathy** | 9 | 9 |

**How the setup got there.** Best mean AUC of each earlier configuration:

| Setup | Best AUC |
|---|---|
| JEPA embedding only, one prediction per walking event, RBF SVM | 0.634 ± 0.123 (random) |
| JEPA embedding only, one prediction per walking event, XGBoost | 0.606 ± 0.128 (mixed) |
| JEPA embedding only, one prediction per patient, XGBoost | 0.674 ± 0.271 (mixed) |
| JEPA embedding + 20 pressure features, one prediction per patient, XGBoost | **0.779 ± 0.036** (anatomy) |

**Limits of these results.**

- The dataset is small. With 10 or 11 test patients per fold, one patient changes a fold's accuracy by about 9 points, which is why the standard deviations are wide.
- Sensitivity is the weak point. The model is good at clearing patients without neuropathy (specificity around 0.8 to 0.9) but misses roughly 4 in 10 patients who have it.
- A baseline with the 20 pressure features alone was not run, so how much the JEPA embedding adds on top of those features is still an open question.
- No hyperparameters were tuned. The masking strategies give similar results within the spread, so none of them is clearly best.

## Repository layout

```
preprocessing/
    crop_resize.py          crop to the contact region and resize to 39 x 20
    straighten_fpa.py       rotate each map so the foot axis is vertical
    zscore_normalize.py     patient-grouped folds and z-score normalization
src/
    train_jepa.py           JEPA model, dataset and masking strategies (one mask per batch)
    train_jepa_per_sample.py  same model with an independent mask for each sample
    run5fold_svm.py         5-fold JEPA, tabular features and RBF SVM
    run5fold_xgboost.py     5-fold JEPA, tabular features and XGBoost
```

## Masking strategies

The JEPA pretraining supports three ways of choosing target patches.

- `random`: half of the patches are chosen at random.
- `anatomy`: one foot region is the target. The regions are forefoot, midfoot and rearfoot, defined by patch rows.
- `mixed`: one anatomical region plus 20% of the remaining patches, chosen at random.

The strategy is selected with `--strategy` in the classifier scripts. The value `all` runs the three strategies and prints a comparison table.

## Setup

```
pip install -r requirements.txt
```

Install PyTorch with the build that matches your CUDA version. The official selector is on pytorch.org. The code falls back to CPU when CUDA is not available.

## Data

The data is not part of this repository. The scripts expect the following.

- Event folders named `<patient_id>_Marche<n>_event_<nnn>`, for example `GD_39_Marche1_event_004`. Each folder contains `P_contact.npy`, `P_mean.npy`, `P_peak.npy` and `P_PTI.npy`. Each file is a 2D array.
- The first token of the event name gives the class. `GC` and `GD` are label 0 (no neuropathy). `NL` and `NS` are label 1 (neuropathy).
- For the tabular variant, a CSV file with a `step_id` column that matches the event folder names, a `patient_id` column, a `group` column and numeric feature columns. The `patient_id` and `group` columns are not used as features.

The `__main__` blocks and the path constants at the top of `crop_resize.py` contain the paths from the original machine. Change them before running.

## Usage

Preprocessing. The three scripts are run in this order. The directory names are set inside each script.

```
python preprocessing/crop_resize.py
python preprocessing/straighten_fpa.py
python preprocessing/zscore_normalize.py
```

`straighten_fpa.py` overwrites the `.npy` files in place. Keep a copy of the input folder before running it.

Pretraining a single fold:

```
python src/train_jepa.py --data_root <normalized_dir> --fold 0 --epochs 100
```

Full 5-fold evaluation with the SVM or XGBoost head:

```
python src/run5fold_svm.py --data_root <normalized_dir> --csv_path <features.csv> --strategy anatomy
python src/run5fold_xgboost.py --data_root <normalized_dir> --csv_path <features.csv> --strategy all
```

`<normalized_dir>` is the output folder of `zscore_normalize.py`. It must contain `fold_0` to `fold_4`, each with `train` and `test` subfolders. Metrics and confusion matrices are printed to standard output.

## Notes

- `run5fold_svm.py` and `run5fold_xgboost.py` import the JEPA model and the dataset from `train_jepa.py`. They do not work with `train_jepa_per_sample.py`, because that version uses a different dataset output and a different encoder signature.
- The two classifier scripts use different defaults for `--strategy`. The SVM script defaults to `anatomy`. The XGBoost script defaults to a mixed per-batch run when the flag is omitted.
- The SVM hyperparameters are fixed at `C=1.0` with `gamma="scale"`. A nested cross-validation for `C` was not part of this version.
- The repository does not include trained weights.
