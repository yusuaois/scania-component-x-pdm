# Features

All raw variables are cumulative and therefore grow with age: within a vehicle the median Spearman correlation of a
column with `time_step` is 1.00, and across the fleet 40 % of the columns have ρ > 0.8 (notebook 01, Section 1.2.5).
The features below remove this dependence. Implementations are in `src/componentx/features.py`.

## Usage rates (8 counters × 3)

| Feature | Definition |
|---|---|
| `rate_k_<c>` | $(x_t - x_{t-k}) / (t - t_{t-k})$ over the last $k = 5$ observed readouts |
| `rate_life_<c>` | $x_t / t$ |
| `ratio_<c>` | `rate_k_<c> / rate_life_<c>` |

Rates over spans shorter than `min_dt = 2` time units are set to missing, because division by a small Δt produces
extreme values.

## Operating profiles (6 histograms × 4)

The current profile $p$ is the difference of the cumulative bins over the last five observed readouts, normalised to
sum one. For histograms 272, 158 and 397 the bin sum is proportional to counter `835_0` (ρ ≈ 0.999), so $p$ is the
share of recent operating time in each operating range.

| Feature | Definition |
|---|---|
| `js_fleet_<h>` | Jensen-Shannon divergence (base 2) between $p$ and the mean lifetime profile of the training fleet |
| `js_self_<h>` | Jensen-Shannon divergence between $p$ and the vehicle's cumulative profile at its fifth readout |
| `centroid_<h>` | mean relative bin index of $p$, in [0, 1] |
| `entropy_<h>` | Shannon entropy of $p$ divided by the logarithm of the number of bins |

The fleet profile is computed once from all training vehicles; recomputing it without each fold changes it by four
to five orders of magnitude less than typical feature values (notebook 02a, Section 2.3.1).

## Transformation and scaling

`AutoSkewTransformer` chooses per feature, on the training data only, the transformation with the smallest absolute
skewness among none, square root, logarithm, reciprocal, Box-Cox and Yeo-Johnson; left-skewed features are mirrored
first and all values are shifted into the positive range by a margin relative to their spread. A standard scaler
follows. Distribution fits (notebook 02a, Section 2.4.2) show that no single family describes the rates, which is why
the transformation is chosen per feature instead of applying a logarithm to all of them.

## Selection

Per training fold, four criteria rank the 48 features (notebook 02b):

1. |AUC − 0.5| for "warning window yes/no";
2. mutual information (captures non-monotone relations such as the U-shaped risk of `ratio_309_0`);
3. random-forest impurity importance;
4. age-stratified |AUC − 0.5|: the AUC within age deciles, weighted by the number of positive-negative pairs
   (`componentx.evaluation.stratified_auc`).

Features with an age-stratified |AUC − 0.5| below 0.02 are excluded (mainly the `js_self` features, whose
discrimination is due to age), one feature is kept per redundancy group (hierarchical clustering at |ρ| > 0.9), and
the 20 features with the best mean rank remain. Inside the cross-validation of notebooks 04 and 05, a simplified
version (`componentx.selection.select_features`, mean rank of criteria 1 and 4) is refitted in every fold; the
Jaccard index to the global selection is 0.739–0.905.

## Sensitivity

One-at-a-time variation of `k` ∈ {3, 5, 10}, `min_dt` ∈ {1, 2, 5}, `n_early` ∈ {3, 5, 10} and the number of features
`N` ∈ [3, 48] changes the PR-AUC and the age-stratified AUC of a logistic regression by less than one standard
deviation across folds; the PR-AUC reaches a plateau from about 15 features (notebook 02d).
