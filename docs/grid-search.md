# Tuning with GridSearchCV

`ExpectationIsotonicRegression.score()` returns negative mean binary log loss. A higher score indicates better
probabilistic predictions. If `allow_fractional_y=True`, each fractional target contributes the expected loss under
that target probability. The estimator clips predictions away from exactly zero and one before computing logarithms.

Set `on_nonconvergence="warn"` so a fit that reaches its draw budget returns its predictor and emits a
`ConvergenceWarning`. Use explicit multimetric scoring to record both predictive performance and whether the
termination strategy accepted each fit.

```python
import numpy as np
from sklearn.model_selection import GridSearchCV, KFold

from expectation_isotonic import ExpectationIsotonicRegression
from expectation_isotonic.termination import FixedDrawCount


def neg_log_loss(estimator, X, y):
    return estimator.score(X, y)


def converged(estimator, X, y):
    return float(estimator.converged_)


X = np.linspace(-2, 2, 30)
rng = np.random.default_rng(0)
y = rng.binomial(1, 1 / (1 + np.exp(-X)))

search = GridSearchCV(
    ExpectationIsotonicRegression(
        increasing=True,
        on_nonconvergence="warn",
        out_of_bounds="clip",
        termination_method=FixedDrawCount(rounds=60, batch_size=20),
        random_state=0,
    ),
    {"max_draws": [40, 60]},
    scoring={"neg_log_loss": neg_log_loss, "converged": converged},
    refit="neg_log_loss",
    cv=KFold(n_splits=3, shuffle=True, random_state=0),
    error_score="raise",
).fit(X, y)

print(search.cv_results_["split0_test_converged"])
print(search.cv_results_["mean_test_converged"])
print(search.cv_results_["mean_test_neg_log_loss"])
print(search.best_estimator_.converged_)
```

The `splitN_test_converged` columns contain 1 for success and 0 for nonconvergence on each split.
`mean_test_converged` is the fraction of successful splits for each candidate. The example uses
`refit="neg_log_loss"`, so scikit-learn selects the candidate with the highest mean predictive score, fits it
again on all the data, and exposes that estimator as `best_estimator_`. Check its `converged_` separately
because it describes the full-data refit. Choose `refit="converged"` to rank by convergence rate, or pass a
refit callable if your selection rule should use both metrics.

`out_of_bounds="clip"` lets the fold's fitted curve predict at held-out inputs beyond its training range
by using the corresponding endpoint probability.
