# Predictive maintenance of Component X in Scania trucks

Survival modelling, cost-optimal decisions and diagnosis on the public
[SCANIA Component X dataset](https://doi.org/10.5878/bnh5-ka77): 1.5 million irregularly sampled operational readouts
of 33,641 heavy trucks, with repair records for the training vehicles.

## Summary

At the last readout of each vehicle, a decision is made whether Component X should be inspected; a missed failure
costs 200–500, an unnecessary inspection 7–10. All raw variables are cumulative and mainly measure age, so the guiding
question is whether the operational data carry information about the component **beyond vehicle age**.

* Usage rates and normalised operating profiles decouple the features from age. Within age deciles, the AUC for the
  48-time-unit warning window rises from 0.53 with age alone to 0.74 with operational features.
* Unsupervised anomaly detection (SOM, PCA, Isolation Forest, conditional and CUSUM variants) barely separates the
  warning window. Scoring the neurons of the same SOM by the share of known failures does: failures occur in common
  but riskier operating states rather than in rare ones.
* The lifetime follows a generalised gamma distribution under right censoring and left truncation; the failure rate
  rises until about 250 time units and then stays constant.
* The validation and test vehicles were cut by a fixed rule that differs from the documented one, and classes 1–4 are
  coded in reverse (χ² p = 2.6 · 10⁻⁴⁴ for the documented coding, p = 0.32 for the reversed one). Training on emulated
  cuts with a Bayes decision rule gives a test cost of **6.65 per vehicle**, 32 % below inspecting every vehicle.
* Surrogate rules with forward and backward chaining, case-based reasoning and SOM localisation explain the individual
  decisions.

A full write-up is in [`report/report.pdf`](report/report.pdf).

## Main results

Test set, evaluated once after model and coding were chosen on the validation set.

| Strategy / model | Cost per vehicle | ROC-AUC |
|---|---:|---:|
| never warn | 11.12 | – |
| inspect every vehicle | 9.85 | – |
| age model (generalised gamma) | 10.50 | 0.43 |
| gradient boosting, emulated cut, age + specification only | 8.24 | 0.67 |
| **gradient boosting, emulated cut (final model)** | **6.65** | **0.77** |
| final model with the documented class coding | 7.51 | – |

| Comparison on the test set | Difference in cost per vehicle | 95 % bootstrap CI |
|---|---:|---|
| final model − inspect every vehicle | −3.194 | −4.306 to −1.994 |
| final model − same model without operational data | −1.589 | −2.682 to −0.535 |

Cross-validation by vehicle (five folds), fleet evaluation A: up to five random readouts per vehicle.

| Model | C-index | Age-stratified AUC | Cost per readout |
|---|---:|---:|---:|
| age model | 0.622 | 0.527 | 8.10 |
| Cox: age + specification | 0.682 | 0.650 | 6.44 |
| Cox: + 20 features | 0.730 | 0.716 | 5.87 |
| similarity model (kNN Kaplan-Meier) | 0.706 | 0.703 | 5.94 |
| gradient boosting | 0.721 | 0.737 | 5.67 |
| ensemble | 0.739 | 0.738 | 5.45 |
| inspect every readout | – | – | 9.90 |

Where each number comes from (cell indices count all cells of the notebook from 0):

| Numbers | Source |
|---|---|
| test costs, ROC-AUC, 32 % saving | `notebooks/04_survival_and_decision.ipynb`, Section 4.5, test table (cell 37) |
| 64 % and 25 % of the vehicles reported, 142 test vehicles in the warning window | same cell, confusion matrix (91 of 142 and 1,244 of 4,903 vehicles) |
| bootstrap differences and CIs | same notebook, Section 4.5, bootstrap table (cell 38) |
| validation cost 6.11 | same notebook, Section 4.5, validation table (cell 34) |
| cross-validation table, age-stratified AUC 0.53 → 0.74 | same notebook, Section 4.3, cross-validation table (cell 24) |
| class-coding χ² tests, 136 validation vehicles in the warning window | same notebook, Section 4.2 (cell 15) |
| generalised gamma fit | same notebook, Section 4.1 (cell 3) |
| failure rate rising until about 250 time units | same notebook, Section 4.1, hazard plot and its discussion (cells 6 and 7) |
| anomaly detectors | `notebooks/03a_anomaly_detection.ipynb` (cells 10 and 20), `notebooks/03b_anomaly_variants.ipynb` (cells 3, 9, 12, 13) |
| vehicles and readouts per set | row counts printed by `scripts/download_data.py --parquet`; training and validation also in `notebooks/00_data_audit.ipynb`, Section 0.1 (cell 1) |
| 2,272 repairs | `notebooks/02c_class_imbalance.ipynb`, Section 2.6.1 (cell 3) |

## Data

The dataset is published by Scania CV AB through the Swedish National Data Service under CC BY 4.0 and is not
redistributed here; `scripts/download_data.py` downloads it (see [`data/README.md`](data/README.md)). This work uses
Version 3 (https://doi.org/10.5878/bnh5-ka77); it differs from Version 2 (https://doi.org/10.5878/jvb5-d390), which
the data descriptor cites, only in its documentation.

| Set | Vehicles | Readouts | Target |
|---|---:|---:|---|
| training | 23,550 | 1,122,452 | observation time and repair indicator (2,272 repairs) |
| validation | 5,046 | 196,227 | class 0–4 of the last readout |
| test | 5,045 | 198,140 | class 0–4 of the last readout |

Each readout holds 8 counters and 6 histograms (105 columns); 8 categorical specifications describe each vehicle.

## Method

1. **Data audit** (notebook 00): integrity, block-wise missingness, meaning of the histograms, readout labels with
   censoring (label −1 for censored readouts less than 48 time units before the end of the study), vehicle-grouped
   folds and leakage rules.
2. **Exploration** (01): cost matrix, Kaplan-Meier survival, specifications, age as confounder.
3. **Preprocessing** (02a–02d): outlier analysis (Mahalanobis, MCD, DBSCAN), comparison of imputation methods,
   usage-rate and Jensen-Shannon profile features, skewness-minimising transformations, fold-wise feature selection
   with an age-stratified AUC, class imbalance and leakage experiments, parameter sensitivity.
4. **Anomaly detection** (03a–03b): SOM, PCA, Isolation Forest, contextual, collective, conditional, CUSUM and profile
   variants, semi-supervised neuron risk.
5. **Survival and decision** (04): lifetime distributions with censoring and truncation, Cox, kNN Kaplan-Meier and
   gradient boosting models, Bayes decision under the cost matrix, analysis and emulation of the validation/test cut,
   degradation-model prerequisites, validation and a single test evaluation.
6. **Diagnosis** (05): surrogate rule base, forward and backward chaining, case-based reasoning, SOM localisation.

Details: [data pipeline](docs/data-pipeline.md), [features](docs/features.md), [models](docs/models.md),
[evaluation](docs/evaluation.md).

## Limitations

* Precision is low: the final model reports 64 % of the vehicles in the warning window but also 25 % of the others.
  The decisions pay off because of the cost asymmetry, not because individual failures are predicted reliably.
* Only 136 validation and 142 test vehicles lie in the warning window, so cost estimates are uncertain; part of the
  validation result (6.11 per vehicle) is optimistic because model and coding were selected on it.
* The reversed class coding is inferred from the data, not documented.
* Variables are anonymised and partly scaled; absolute quantities do not transfer to a real fleet, and the diagnosis
  names conspicuous measurements, not physical causes.
* The stored numbers were obtained in the environment listed under Reproduction. With other library versions, thread
  counts or machines, results that rely on parallel floating-point operations may differ slightly. Between two runs,
  the AUCs of the SOMs trained on regression residuals (notebook 03b) differed in the third decimal.

## Reproduction

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python scripts/download_data.py --parquet                # about 1.5 GiB
python scripts/run_notebooks.py                          # all notebooks in order, outputs stored in place
```

The notebooks must run in order, because 00, 02a and 02b write intermediate files to `processed/`.

The stored outputs come from one run of `scripts/run_notebooks.py` with the default thread counts of the libraries
(about 43 minutes in total) in this environment:

* Python 3.12.11
* numpy 2.0.1, pandas 2.2.3, scipy 1.15.2, scikit-learn 1.7.2, matplotlib 3.10.1, lifelines 0.30.3, MiniSom 2.3.6,
  pyarrow 26.0.1, imbalanced-learn 0.14.2
* 32 logical CPU cores; thread pools: MKL 24, OpenMP 32

With other library versions, thread counts or machines, results that rely on parallel floating-point operations may
differ slightly (see Limitations). `--threads N` fixes the number of BLAS and OpenMP threads.

## Repository structure

```
├── notebooks/            00–05, executed with outputs
├── src/componentx/       helper package (data loading, labels, features, SOM, survival, decision)
├── scripts/              download_data.py, run_notebooks.py, export_figures.py
├── docs/                 data pipeline, features, models, evaluation
├── report/               technical report (LaTeX source, figures, PDF)
└── data/                 download instructions; raw data are not included
```

## License and citation

Code: MIT License (see [`LICENSE`](LICENSE)). The dataset is licensed under CC BY 4.0 by Scania CV AB and is not part
of this repository. If you use the dataset, cite:

* Lindgren, T., Steinert, O., Andersson Reyna, O., Kharazian, Z., & Magnússon, S. (2025). *SCANIA Component X Dataset:
  A Real-World Multivariate Time Series Dataset for Predictive Maintenance* (Version 3). Scania CV AB.
  https://doi.org/10.5878/bnh5-ka77
* Kharazian, Z., Lindgren, T., Magnússon, S., Steinert, O., & Andersson Reyna, O. (2025). SCANIA Component X dataset:
  a real-world multivariate time series dataset for predictive maintenance. *Scientific Data*, 12, 493.
  https://doi.org/10.1038/s41597-025-04802-6

Citation metadata for this repository: [`CITATION.cff`](CITATION.cff).

Maintainer: [yusuaois](https://github.com/yusuaois)
