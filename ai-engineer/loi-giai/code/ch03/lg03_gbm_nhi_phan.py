"""Bài 4: gradient boosting cho phân loại nhị phân.

Chạy:  python loi-giai/code/ch03/lg03_gbm_nhi_phan.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch03"))
from gbm import GBM  # noqa: E402


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


def log_loss(y, F):
    return float(np.mean(np.logaddexp(0, F) - y * F))


def negative_gradient(y, F):
    """-dL/dF của log loss, từng mẫu."""
    return y - sigmoid(F)


class BinaryGBM(GBM):
    """F là log-odds. Kế thừa staged_predict của GBM, nó trả về F."""

    def fit(self, X, y):
        p = y.mean()
        self.base, self.trees = np.log(p / (1 - p)), []    # log-odds của tỷ lệ dương
        F = np.full(len(y), self.base)
        for _ in range(self.n_trees):
            residual = negative_gradient(y, F)
            tree = DecisionTreeRegressor(max_depth=self.depth, random_state=0).fit(X, residual)
            F += self.lr * tree.predict(X)
            self.trees.append(tree)
        return self

    def predict_proba(self, X):
        *_, F = self.staged_predict(X)
        return sigmoid(F)


if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    ours = BinaryGBM(n_trees=200, lr=0.1).fit(Xtr, ytr)
    ref = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=2, random_state=0).fit(Xtr, ytr)
    losses = [log_loss(ytr, F) for F in ours.staged_predict(Xtr)]
    print(f"log loss train: 1 cây={losses[0]:.4f}  200 cây={losses[-1]:.4f}")
    print(f"accuracy test : tự viết={((ours.predict_proba(Xte) > .5) == yte).mean():.3f}"
          f"  sklearn={ref.score(Xte, yte):.3f}")
