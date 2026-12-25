"""Bài 2: chuẩn hóa từng cột, xử lý được cột hằng số.

Chạy:  python loi-giai/code/ch01/lg01_standardize.py
"""
import numpy as np


def standardize(X):
    X = np.asarray(X, dtype=float)                 # (n, d)
    mean = X.mean(axis=0)                          # (d,)
    std = X.std(axis=0)                            # (d,)
    # so max với min: std của cột hằng số có thể ra 1e-17 thay vì đúng 0
    std = np.where(X.max(axis=0) == X.min(axis=0), 1.0, std)
    return (X - mean) / std                        # (n, d); đầu vào không bị sửa


if __name__ == "__main__":
    X = np.array([[1.0, 0.1], [2.0, 0.1], [3.0, 0.1]])
    print(f"std của cột hằng số = {X[:, 1].std():.1e}")
    print(standardize(X).round(3))
