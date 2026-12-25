import numpy as np
from gbm import GBM, rmse
from leakage import group_leak, selection_leak
from logreg import LogReg
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.linear_model import LogisticRegression


def test_logreg_matches_sklearn():
    X, y = load_breast_cancer(return_X_y=True)
    X = (X - X.mean(0)) / X.std(0)
    ours = LogReg(steps=8000).fit(X, y)
    ref = LogisticRegression(alpha=len(y) * 0.01, tol=1e-8, max_iter=5000).fit(X, y)
    assert np.abs(ours.w - ref.coef_[0]).max() < 1e-2
    assert all(b <= a + 1e-12 for a, b in zip(ours.history, ours.history[1:]))


def test_leaky_scores_are_inflated():
    wrong, right = selection_leak()
    assert wrong > right + 0.15
    wrong, right = group_leak()
    assert wrong > right + 0.2


def test_boosting_reduces_training_error():
    X, y = load_diabetes(return_X_y=True)
    errs = [rmse(y, p) for p in GBM(50).fit(X, y).staged_predict(X)]
    assert errs[-1] < errs[0]
