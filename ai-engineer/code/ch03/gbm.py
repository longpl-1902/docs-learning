"""Gradient boosting cho hồi quy trong khoảng 20 dòng.

Chạy:  python code/ch03/gbm.py
"""
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


class GBM:
    def __init__(self, n_trees=200, lr=0.05, depth=2):
        self.n_trees, self.lr, self.depth = n_trees, lr, depth

    def fit(self, X, y):
        self.base, self.trees = y.mean(), []
        pred = np.full(len(y), self.base)
        for _ in range(self.n_trees):
            residual = y - pred  # chính là gradient âm của 0.5*(y - pred)^2
            tree = DecisionTreeRegressor(max_depth=self.depth, random_state=0).fit(X, residual)
            pred += self.lr * tree.predict(X)
            self.trees.append(tree)
        return self

    def staged_predict(self, X):
        pred = np.full(len(X), self.base)
        for t in self.trees:
            pred = pred + self.lr * t.predict(X)
            yield pred


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


if __name__ == "__main__":
    X, y = load_diabetes(return_X_y=True)
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.3, random_state=0)
    print(f"baseline (đoán trung bình): RMSE={rmse(yva, ytr.mean()):.1f}")
    m = GBM(n_trees=600).fit(Xtr, ytr)
    tr = [rmse(ytr, p) for p in m.staged_predict(Xtr)]
    va = [rmse(yva, p) for p in m.staged_predict(Xva)]
    best = int(np.argmin(va)) + 1
    for k in (1, best, 600):
        print(f"{k:3d} cây: train={tr[k-1]:.1f}  validation={va[k-1]:.1f}")
