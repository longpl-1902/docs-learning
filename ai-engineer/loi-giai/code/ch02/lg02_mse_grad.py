"""Bài 2: gradient của L = ||Xw - y||^2 / n, kiểm tra bằng numerical_grad.

Chạy:  python loi-giai/code/ch02/lg02_mse_grad.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch02"))
from gradcheck import numerical_grad, rel_error  # noqa: E402


def mse(w, X, y):
    return np.sum((X @ w - y) ** 2) / len(y)


def mse_grad(w, X, y):
    return 2 * X.T @ (X @ w - y) / len(y)          # (d,)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X, y, w = rng.normal(size=(50, 4)), rng.normal(size=50), rng.normal(size=4)
    num = numerical_grad(lambda v: mse(v, X, y), w)
    print(f"đúng      : sai số tương đối = {rel_error(mse_grad(w, X, y), num):.1e}")
    print(f"quên số 2 : sai số tương đối = {rel_error(mse_grad(w, X, y) / 2, num):.1e}")
