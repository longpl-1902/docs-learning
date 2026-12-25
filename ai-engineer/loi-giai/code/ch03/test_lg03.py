import numpy as np
from lg03_gbm_nhi_phan import BinaryGBM, log_loss, negative_gradient
from lg03_kfold import cross_val, kfold_indices
from lg03_metrics import precision_recall_f1, roc_auc, roc_auc_pairs
from lg03_ro_ri_thoi_gian import accuracy, causal_features, leaky_features, make_price, uses_future
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def test_kfold_matches_sklearn():
    for (tr, te), (tr2, te2) in zip(kfold_indices(103, 5), KFold(5).split(np.zeros(103))):
        assert np.array_equal(tr, tr2) and np.array_equal(te, te2)
    X, y = load_breast_cancer(return_X_y=True)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    assert np.allclose(cross_val(model, X, y), cross_val_score(model, X, y, cv=KFold(5)))


def test_shuffled_folds_cover_each_sample_once():
    tests = np.concatenate([te for _, te in kfold_indices(23, 5, seed=0)])
    assert sorted(tests.tolist()) == list(range(23))


def test_metrics_match_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    score = rng.integers(0, 5, 200)
    assert np.isclose(roc_auc(y, score), roc_auc_score(y, score))
    assert np.isclose(roc_auc_pairs(y, score), roc_auc_score(y, score))
    assert np.isclose(precision_recall_f1(y, score > 2)[2], f1_score(y, score > 2))
    assert precision_recall_f1([1, 0], [0, 0]) == (0.0, 0.0, 0.0)


def test_negative_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    y, F, eps = rng.integers(0, 2, 20).astype(float), rng.normal(size=20), 1e-5
    # log_loss lấy trung bình, nên nhân lại n để ra đạo hàm của từng mẫu
    numeric = [
        -len(y) * (log_loss(y, F + eps * e) - log_loss(y, F - eps * e)) / (2 * eps) for e in np.eye(len(y))
    ]
    assert np.allclose(negative_gradient(y, F), numeric)


def test_binary_gbm_starts_at_log_odds_and_loss_never_increases():
    X, y = load_breast_cancer(return_X_y=True)
    m = BinaryGBM(n_trees=30, lr=0.1).fit(X, y)
    assert abs(negative_gradient(y, np.full(len(y), m.base)).mean()) < 1e-12
    losses = [log_loss(y, np.full(len(y), m.base))] + [log_loss(y, F) for F in m.staged_predict(X)]
    assert all(b < a for a, b in zip(losses, losses[1:]))


def label_as_feature(price):
    """Phản ví dụ: đặc trưng chính là nhãn, kiểu rò rỉ nặng nhất."""
    return np.append(np.diff(price) > 0, False).astype(float)[:, None]


def test_time_leak_is_detected():
    price = make_price()
    moments = range(10, len(price) - 5, 10)
    assert not any(uses_future(causal_features, price, t) for t in moments)
    assert all(uses_future(leaky_features, price, t) for t in moments)
    assert all(uses_future(label_as_feature, price, t) for t in moments)
    assert accuracy(leaky_features, price) > accuracy(causal_features, price) + 0.15
