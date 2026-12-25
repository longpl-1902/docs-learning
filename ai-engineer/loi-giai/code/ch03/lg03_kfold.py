"""Bài 1: k-fold cross-validation từ đầu, so với scikit-learn.

Chạy:  python loi-giai/code/ch03/lg03_kfold.py
"""
import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def kfold_indices(n, k=5, seed=None):
    """seed=None: không xáo, chia giống hệt KFold(k). Có seed: xáo trước khi chia."""
    order = np.arange(n) if seed is None else np.random.default_rng(seed).permutation(n)
    for test in np.array_split(order, k):          # các phần lệch nhau tối đa 1 mẫu
        yield np.setdiff1d(order, test), test


def cross_val(model, X, y, k=5, seed=None):
    scores = []
    for train, test in kfold_indices(len(y), k, seed):
        m = clone(model).fit(X[train], y[train])   # model mới cho mỗi fold
        scores.append(m.score(X[test], y[test]))
    return np.array(scores)


if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    print("tự viết:", cross_val(model, X, y).round(4))
    print("sklearn:", cross_val_score(model, X, y, cv=KFold(5)).round(4))
    s = cross_val(model, X, y, seed=0)
    print(f"có xáo (seed=0): {s.mean():.3f} ± {s.std():.3f}")
