"""Hồi quy logistic có L2, chỉ dùng NumPy, so với scikit-learn.

Chạy:  python code/ch03/logreg.py
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))  # tương đương 1/(1+e^-z) nhưng không tràn số


class LogReg:
    def __init__(self, lr=0.5, l2=0.01, steps=5000):
        self.lr, self.l2, self.steps = lr, l2, steps

    def fit(self, X, y):
        n, d = X.shape
        self.w, self.b, self.history = np.zeros(d), 0.0, []
        for _ in range(self.steps):
            z = X @ self.w + self.b
            # tính loss trước khi cập nhật, để z và w trong phần phạt là cùng một bộ tham số
            loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * self.l2 * self.w @ self.w
            self.history.append(loss)
            err = sigmoid(z) - y
            self.w -= self.lr * (X.T @ err / n + self.l2 * self.w)
            self.b -= self.lr * err.mean()  # không phạt bias
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)


if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    mu, sd = Xtr.mean(0), Xtr.std(0)  # chỉ tính trên train
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd

    ours = LogReg().fit(Xtr, ytr)
    # sklearn (từ 1.10) tối thiểu hóa sum(loss) + 0.5*alpha*||w||^2, nên alpha = n*l2
    ref = LogisticRegression(alpha=len(ytr) * 0.01, tol=1e-8, max_iter=5000).fit(Xtr, ytr)

    print(f"loss đầu={ours.history[0]:.4f}  cuối={ours.history[-1]:.4f}")
    print(f"accuracy  tự viết={((ours.predict_proba(Xte) > .5) == yte).mean():.3f}  sklearn={ref.score(Xte, yte):.3f}")
    print(f"lệch trọng số lớn nhất = {np.abs(ours.w - ref.coef_[0]).max():.1e}")
