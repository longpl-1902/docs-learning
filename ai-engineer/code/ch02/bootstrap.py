"""Khoảng tin cậy cho accuracy, và vì sao so hai model phải so theo cặp.

Chạy:  python code/ch02/bootstrap.py
"""
import numpy as np


def bootstrap_ci(values, n_boot=10_000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    return v.mean(), *np.quantile(means, [alpha / 2, 1 - alpha / 2])


def wilson(k, n, z=1.96):
    """Khoảng Wilson: dùng được cả khi n nhỏ hoặc tỷ lệ gần 0 hay 1."""
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    for n in (50, 200, 1000):
        lo, hi = wilson(round(0.8 * n), n)
        print(f"n={n:4d}  accuracy=80%  95% CI=[{lo:.1%}, {hi:.1%}]")

    # Hai model chấm trên CÙNG 400 câu; B sửa được vài câu của A, hỏng ít câu hơn.
    n = 400
    a = rng.random(n) < 0.80
    b = np.where(a, rng.random(n) > 0.02, rng.random(n) < 0.25)
    print(f"A={a.mean():.1%}  B={b.mean():.1%}")
    print("CI riêng A : [{:.1%}, {:.1%}]".format(*bootstrap_ci(a)[1:]))
    print("CI riêng B : [{:.1%}, {:.1%}]".format(*bootstrap_ci(b)[1:]))
    print("CI hiệu B-A: [{:+.1%}, {:+.1%}]".format(*bootstrap_ci(b.astype(int) - a.astype(int))[1:]))
