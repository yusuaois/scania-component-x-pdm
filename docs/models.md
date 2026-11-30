# Models

## Anomaly detection (notebooks 03a and 03b)

| Model | Score | Implementation |
|---|---|---|
| self-organising map, 32 × 32 neurons, 300,000 online steps, PCA initialisation | quantisation error | `componentx.anomaly.train_som`, `quantization_error` |
| contextual SOM | quantisation error relative to median and IQR of normal readouts with the same `Spec_7` | notebook 03a |
| collective SOM | moving mean of the quantisation error over three readouts | notebook 03a |
| PCA (90 % variance) | reconstruction error | scikit-learn |
| Isolation Forest | anomaly score | scikit-learn |
| conditional SOM / Mahalanobis | residuals after ridge regression on age splines and specification | notebook 03b |
| CUSUM | one-sided cumulative sum of the conditional SOM error, fleet or vehicle reference | `componentx.anomaly.cusum_by_vehicle` |
| profile SOM | SOM on the 66 bins of four current profiles | notebook 03b |
| semi-supervised SOM | smoothed share of warning-window readouts per neuron, $(n_w + 20 p_0)/(n + 20)$ | `componentx.anomaly.neuron_risk` |

All detectors are trained on 40,000 random class-0 readouts per fold. The map size follows $M \approx 5\sqrt{N}$.

## Lifetime distribution (notebook 04, Section 4.1)

Maximum likelihood with right censoring and left truncation for the exponential, Weibull, gamma, log-normal,
log-logistic and generalised gamma (Prentice parametrisation, fitted with lifelines) distributions. The generalised
gamma distribution fits best (λ = −1.15); likelihood-ratio tests reject the Weibull and log-normal special cases.
The conditional remaining-life distribution $S(t + w)/S(t)$ gives the class probabilities of the **age model**.

## Models with covariates (notebook 04, Section 4.3)

| Model | Inputs | Output |
|---|---|---|
| Cox proportional hazards, ridge penalty 0.01 | age (splines), specification, 20 features, logit of SOM risk | survival curve per readout |
| similarity model | standardised age (weight √20) and 20 features | Kaplan-Meier curve of the $k = 300$ nearest training readouts (`componentx.survival.knn_kaplan_meier`) |
| gradient boosting (`HistGradientBoostingClassifier`) | age, specification, features, SOM risk | class probabilities; class weights are removed afterwards |
| ensemble | Cox, similarity model, gradient boosting | mean of class probabilities |
| gradient boosting, emulated cut | as above | trained on readouts cut like the validation and test vehicles |

Survival curves are converted to class probabilities at the horizons 6, 12, 24 and 48
(`componentx.survival.class_probs_from_survival`).

## Decision rule

`componentx.decision.bayes_decision` chooses $\arg\min_k \sum_c p_c\,\mathrm{COST}[c, k]$, optionally after the
prior-shift correction $p'_c \propto p_c\,\pi'_c/\pi_c$. Class shares under the cut rule are estimated on the training
folds. For the validation and test sets, the class columns are mapped either as documented or reversed
(`REVERSED = [0, 4, 3, 2, 1]`); the coding is chosen on the validation set.

## Diagnosis (notebook 05)

| Method | Knowledge | Output |
|---|---|---|
| surrogate decision tree (depth 5, chosen by cross-validated Cohen's κ) | decisions of the final model on its training readouts | 30 path rules, four of them alarm rules |
| forward chaining | measurement rules → path rules → action rules | derived facts and the resulting action |
| backward chaining | hypothesis "warning window likely" | satisfied and missing premises, distance to the thresholds in percentile points |
| case-based reasoning | all training vehicles, cut like the validation vehicles | outcomes of the $k = 150$ most similar cases |
| SOM localisation | prototypes and neuron risk of the final map | features that separate the neuron from the nearest neuron with risk ≤ base rate |
