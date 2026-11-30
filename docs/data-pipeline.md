# Data pipeline

This document describes how the raw tables become the inputs of the models. Notebook and section numbers refer to
the notebooks in `notebooks/`.

## 1. Raw tables

| Table | Rows | Key | Used for |
|---|---|---|---|
| `train_operational_readouts` | 1,122,452 readouts, 23,550 vehicles | `vehicle_id`, `time_step` | features, labels |
| `train_specifications` | 23,550 | `vehicle_id` | context features |
| `train_tte` | 23,550 | `vehicle_id` | observation time, repair indicator |
| `validation_*`, `test_*` | 5,046 and 5,045 vehicles | `vehicle_id` | class of the last readout |

`componentx.load` reads a table from the Parquet cache if it exists, otherwise from CSV (casting float64 to
float32), and sorts readouts by vehicle and time only when they are not already sorted.

## 2. Integrity checks (notebook 00, Section 0.2)

* duplicate `(vehicle_id, time_step)` pairs: none;
* non-increasing time steps within a vehicle: none;
* negative jumps of cumulative variables, which would indicate counter resets: seven of about 1.1 million differences,
  all in `171_0` and of rounding magnitude. No correction is applied.

## 3. Missing values (notebooks 00 and 02a)

Values are missing in blocks: a histogram is always missing with all of its bins, and the groups {427, 370, 100}
and {158, 397} are always missing together. After age adjustment (Cochran-Mantel-Haenszel over ten age strata),
readouts in the warning window have missing values less often (OR ≈ 0.70); missingness is therefore not ignorable,
and neither a "missing" indicator nor row deletion is used.

A masking experiment (2 % of the observed values removed, also in blocks of three readouts) compares mean, median,
kNN, LOCF, NOCB, linear interpolation and linear extrapolation. Linear extrapolation is the most accurate method that
uses only the past. Because extrapolating a counter is equivalent to carrying its rate forward, features are computed
on observed readouts only and carried forward (`componentx.features._expand_ffill`); remaining gaps are filled with
the median of the training fold inside each model pipeline.

## 4. Labels (notebook 00, Section 0.5)

For every training readout, `ttend = length_of_study_time_step − time_step`.

| Vehicle | Condition | Label |
|---|---|---|
| repaired | `ttend` in [0, 6], (6, 12], (12, 24], (24, 48] | 4, 3, 2, 1 |
| repaired | `ttend` > 48 | 0 |
| censored | `ttend` > 48 | 0 |
| censored | `ttend` ≤ 48 | −1 (unknown) |

Readouts with label −1 (about 18 %) are excluded from classifiers; survival models use them as censored
observations. The implementation is `componentx.labels.readout_labels`.

## 5. Data split and leakage rules (notebook 00, Section 0.7)

* Five cross-validation folds split by vehicle and stratified by repair status (`processed/folds.parquet`).
* Every step learned from data (imputation, transformation, scaling, PCA, feature selection, resampling, SOM, neuron
  risk) is fitted on the training folds only. The neuron risk of a training readout is cross-fitted on the other
  training folds.
* Features at time *t* use readouts up to and including *t*.
* The validation set is used for model and coding selection, the test set exactly once.

The effect of violating these rules is measured in notebook 02c: random readout folds raise the PR-AUC of the same
model from 0.08 to 0.49, SMOTE before the split to 0.98.

## 6. Intermediate files

| File | Written by | Content |
|---|---|---|
| `processed/labels_train.parquet` | 00 | readout labels, `ttend`, repair flag |
| `processed/folds.parquet` | 00 | fold of every training vehicle |
| `processed/features_train.parquet` | 02a | 48 derived features, specifications, age and a descriptive outlier flag for all training readouts |
| `processed/feature_names.csv` | 02a | names of the 48 derived features |
| `processed/selected_features.csv` | 02b | the 20 features selected on the full training set |

Notebook 02d recomputes the training features with varied parameters. Notebooks 03a–05 compute the validation
features (and notebook 04 the test features) with the same functions and the fleet reference profile of the training
set.
