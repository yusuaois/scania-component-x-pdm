# Evaluation methodology

## Metrics

| Metric | Meaning |
|---|---|
| cost per vehicle / per readout | mean of the cost matrix entries of the decisions; the primary metric |
| ROC-AUC | ranking of warning-window (classes 1–4) against class-0 readouts |
| age-stratified AUC | ROC-AUC within age deciles, weighted by positive-negative pairs; information beyond age |
| PR-AUC | ranking quality under strong imbalance; its baseline is the positive share |
| C-index | share of correctly ordered pairs of remaining times, accounting for censoring |
| Brier score | mean squared error of P(warning window) |
| Cohen's κ | agreement of the surrogate rules with the final model, corrected for chance |

Trivial strategies are always reported: "never warn" (class 0) and "inspect all" (class 4).

## Cross-validation

Five folds split by vehicle and stratified by repair status. Two evaluations are computed from the same models:

* **Evaluation A (fleet):** up to five random readouts per vehicle of the evaluation fold, readouts with known class
  only. It measures the quality of a prediction at an arbitrary time in operation.
* **Evaluation B (challenge cut):** one readout per vehicle cut by the rule found in notebook 04, Section 4.2 (censored
  vehicles at the last readout with remaining time > 48, repaired vehicles at a random readout, five draws with weight
  1/5). It reproduces how the validation and test sets were constructed.

Models are trained on up to eight random readouts per vehicle of the training folds.

## Analysis of the validation and test sets

The dataset documentation states that each validation and test history ends at a random readout and that classes
1–4 correspond to the windows (24, 48], (12, 24], (6, 12], [0, 6]. Notebook 04, Section 4.2 tests both statements:

| Check | Result |
|---|---|
| age at cut of class-0 vehicles vs. candidate cut rules on censored training vehicles | KS distance 0.027 for "last readout with remaining time > 48", 0.44 for "random readout" |
| number of repaired vehicles in the warning window under the random-readout rule | 139 expected, 136 observed |
| class distribution of the warning window, χ² goodness of fit | documented coding χ² = 205.6, p = 2.6 · 10⁻⁴⁴; reversed coding χ² = 3.5, p = 0.32 |

Model and coding are chosen on the validation set; the test set is evaluated once with the chosen combination. For
reference, the final model is also reported with the other coding.

## Uncertainty

* Cross-validation: mean ± standard deviation over the five folds.
* Test set: 95 % bootstrap confidence intervals of cost differences, resampling vehicles.
* Rates: Wilson score intervals (`componentx.evaluation.wilson_ci`).

## Reproducibility

`scripts/run_notebooks.py` executes the notebooks in order with `PYTHONHASHSEED=0`, prints the thread counts of
the BLAS and OpenMP libraries and can fix them with `--threads N`; all random generators use fixed seeds.

The stored outputs were obtained in the environment listed in the README. With other library versions, thread counts
or machines, results that rely on parallel floating-point operations may differ slightly. Between two runs, the AUCs
of the SOMs trained on regression residuals in notebook 03b (conditional SOM and both CUSUM variants) differed in the
third decimal. A possible cause is that small floating-point differences in the residuals are amplified by the
300,000 online updates of the SOM training; this has not been tested separately.
