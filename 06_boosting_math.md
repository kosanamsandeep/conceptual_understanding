# Boosting: How Weak Learners Build a Strong Model

## Core idea
Boosting trains weak learners sequentially. Each learner focuses on previous errors.

## AdaBoost intuition
- Start with equal sample weights.
- Train weak learner `h_m`.
- Increase weights on misclassified points.
- Final prediction is weighted vote.

Key formulas:
- weighted error:
`eps_m = sum_i w_i * I(y_i != h_m(x_i))`
- learner weight:
`alpha_m = 0.5 * ln((1-eps_m)/eps_m)`
- weight update:
`w_i <- w_i * exp(-alpha_m y_i h_m(x_i))`

## Gradient Boosting intuition
Fit new learner to residual (negative gradient) of loss.

For regression with squared loss:
- residual `r_i = y_i - F_{m-1}(x_i)`
- fit `h_m(x)` to `r_i`
- update `F_m(x) = F_{m-1}(x) + eta * h_m(x)`

## Pseudocode

```text
F0 = constant
for m in 1..M:
  residual = -dL/dF evaluated at F_{m-1}
  h_m = fit_weak_learner(X, residual)
  F_m = F_{m-1} + eta * h_m
return F_M
```

## Worked example: how weak learners become strong

### Toy dataset (binary classification)

Goal: predict loan default (`+1` = default, `-1` = no default)

| id | income_k | late_payments | label y |
|---|---:|---:|---:|
| 1 | 30 | 5 | +1 |
| 2 | 35 | 4 | +1 |
| 3 | 80 | 0 | -1 |
| 4 | 90 | 1 | -1 |
| 5 | 50 | 2 | +1 |
| 6 | 55 | 1 | -1 |

### Step 0: initialize weights
`w_i = 1/6` for all points.

### Weak learner 1
Rule: `h1(x) = +1 if late_payments >= 2 else -1`

Predictions:
- Correct on ids: `1,2,3,4,5`
- Wrong on id: `6`

Weighted error:
`eps1 = 1/6 = 0.1667`

Learner weight:
`alpha1 = 0.5 * ln((1-eps1)/eps1) = 0.5 * ln(5) ~= 0.8047`

Effect:
- Weight of misclassified id `6` increases.
- Next learner will focus more on this hard case.

### Weak learner 2 (after reweighting)
Rule: `h2(x) = +1 if income_k < 52 else -1`

This rule correctly classifies id `6` and may make mistakes on easier points.
Because id `6` now has higher weight, this learner gets useful ensemble weight.

### Final ensemble
`H(x) = sign(alpha1*h1(x) + alpha2*h2(x) + ... )`

Interpretation:
- `h1` captures late-payment pattern.
- `h2` corrects the region where `h1` failed.
- Combined boundary is better than either stump alone.

## Why this becomes a strong model
1. Errors are not ignored; they are amplified via sample weights.
2. Later learners specialize on hard regions.
3. Final weighted vote reduces bias and can reduce variance.
4. Even decision stumps can build complex nonlinear boundaries when added sequentially.

## Mini pseudocode on this dataset

```text
initialize w_i = 1/N
for m in 1..M:
  h_m = fit_stump(X, y, sample_weight=w)
  eps_m = weighted_error(h_m, X, y, w)
  alpha_m = 0.5 * log((1-eps_m)/eps_m)
  w_i = w_i * exp(-alpha_m * y_i * h_m(x_i))
  normalize(w)
predict with sign(sum_m alpha_m * h_m(x))
```
