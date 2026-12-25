"""PCA bằng SVD, kiểm tra chéo với trị riêng của ma trận hiệp phương sai.

Chạy:  python code/ch02/pca.py
"""
import numpy as np
from sklearn.datasets import load_digits


def pca(X, k):
    mean = X.mean(axis=0)
    _, s, Vt = np.linalg.svd(X - mean, full_matrices=False)
    var = s**2 / (len(X) - 1)
    Z = (X - mean) @ Vt[:k].T  # (n, k)
    return Z, Vt[:k], mean, var


if __name__ == "__main__":
    X = load_digits().data  # 1797 ảnh 8x8
    _, _, _, var = pca(X, 1)
    eig = np.sort(np.linalg.eigvalsh(np.cov(X.T)))[::-1]
    print("SVD khớp trị riêng:", np.allclose(var, eig))
    for k in (2, 10, 20, 40):
        Z, V, mean, _ = pca(X, k)
        mse = ((X - (Z @ V + mean)) ** 2).sum(axis=1).mean()
        print(f"k={k:2d}  phương sai giữ lại={var[:k].sum()/var.sum():.1%}  lỗi tái tạo={mse:.1f}")
