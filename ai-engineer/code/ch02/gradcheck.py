"""Kiểm tra gradient bằng sai phân trung tâm: công cụ bạn sẽ dùng suốt đời làm nghề.

Chạy:  python code/ch02/gradcheck.py
"""
import numpy as np


def numerical_grad(f, w, eps=1e-5):
    """(f(w+eps) - f(w-eps)) / 2eps cho từng thành phần. Sai số O(eps^2)."""
    w = np.array(w, dtype=float)  # bản sao kiểu float; w kiểu int sẽ làm tròn mất eps
    g = np.zeros_like(w)
    for i in np.ndindex(w.shape):
        old = w[i]
        w[i] = old + eps
        hi = f(w)
        w[i] = old - eps
        lo = f(w)
        w[i] = old
        g[i] = (hi - lo) / (2 * eps)
    return g


def rel_error(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-12)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def logistic_loss(w, X, y):
    """Viết theo softplus để không gặp log(0): loss = softplus(z) - y*z."""
    z = X @ w
    return np.mean(np.logaddexp(0, z) - y * z)


def logistic_grad(w, X, y):
    return X.T @ (sigmoid(X @ w) - y) / len(y)


def softmax_ce(W, X, y):
    z = X @ W
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -logp[np.arange(len(y)), y].mean()


def softmax_ce_grad(W, X, y):
    z = X @ W
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    p[np.arange(len(y)), y] -= 1  # dL/dz = p - onehot(y)
    return X.T @ p / len(y)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4))

    y = rng.integers(0, 2, 50).astype(float)
    w = rng.normal(size=4)
    num = numerical_grad(lambda v: logistic_loss(v, X, y), w)
    print(f"logistic: sai số tương đối = {rel_error(logistic_grad(w, X, y), num):.1e}")

    y3 = rng.integers(0, 3, 50)
    W = rng.normal(size=(4, 3))
    num = numerical_grad(lambda V: softmax_ce(V, X, y3), W)
    print(f"softmax : sai số tương đối = {rel_error(softmax_ce_grad(W, X, y3), num):.1e}")

    wrong = -logistic_grad(w, X, y)  # cố tình sai dấu
    num = numerical_grad(lambda v: logistic_loss(v, X, y), w)
    print(f"sai dấu : sai số tương đối = {rel_error(wrong, num):.1e}")
