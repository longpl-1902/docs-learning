"""Bài 3: softmax theo hàng, không tràn số.

Chạy:  python loi-giai/code/ch01/lg01_softmax.py
"""
import numpy as np


def softmax(Z):
    Z = np.asarray(Z, dtype=float)                 # (n, k)
    Z = Z - Z.max(axis=1, keepdims=True)           # số mũ lớn nhất là 0
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)        # (n, k)


if __name__ == "__main__":
    Z = np.array([[1000.0, 1001.0], [0.0, 1.0]])
    with np.errstate(over="ignore", invalid="ignore"):
        print("cách ngây thơ:", (np.exp(Z) / np.exp(Z).sum(axis=1, keepdims=True))[0])
    print(softmax(Z).round(4))
