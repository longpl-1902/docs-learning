import numpy as np
from bootstrap import bootstrap_ci, wilson
from gradcheck import (logistic_grad, logistic_loss, numerical_grad, rel_error,
                       softmax_ce, softmax_ce_grad)
from pca import pca

rng = np.random.default_rng(0)
X = rng.normal(size=(30, 4))


def test_logistic_gradient():
    y = rng.integers(0, 2, 30).astype(float)
    w = rng.normal(size=4)
    assert rel_error(logistic_grad(w, X, y), numerical_grad(lambda v: logistic_loss(v, X, y), w)) < 1e-7


def test_softmax_gradient():
    y = rng.integers(0, 3, 30)
    W = rng.normal(size=(4, 3))
    assert rel_error(softmax_ce_grad(W, X, y), numerical_grad(lambda v: softmax_ce(v, X, y), W)) < 1e-7


def test_loss_is_stable_for_large_logits():
    assert np.isfinite(logistic_loss(np.array([1e4, 0, 0, 0]), X, np.ones(30)))


def test_pca_full_rank_reconstructs():
    Z, V, mean, _ = pca(X, 4)
    assert np.allclose(Z @ V + mean, X)
    assert np.allclose(V @ V.T, np.eye(4))


def test_ci_contains_mean_and_wilson_stays_in_range():
    m, lo, hi = bootstrap_ci(rng.random(100))
    assert lo < m < hi
    lo, hi = wilson(20, 20)
    assert 0 < lo < 1 and hi <= 1 + 1e-12
