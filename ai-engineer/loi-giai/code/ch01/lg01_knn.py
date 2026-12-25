"""Bài 4: k-NN bằng NumPy, không vòng lặp trên mẫu test, so với scikit-learn.

Chạy:  python loi-giai/code/ch01/lg01_knn.py
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


def pairwise_sq_dist(A, B):
    """Như mục 2.3 của chương."""
    aa = (A**2).sum(axis=1, keepdims=True)         # (n, 1)
    bb = (B**2).sum(axis=1)                        # (m,)
    return np.maximum(aa - 2 * A @ B.T + bb, 0)    # (n, m)


def knn_predict(Xtr, ytr, Xte, k=5):
    """ytr là số nguyên 0..C-1. Hòa phiếu thì chọn lớp nhỏ nhất, giống scikit-learn."""
    D = pairwise_sq_dist(Xte, Xtr)                             # (n_te, n_tr)
    nearest = np.argsort(D, axis=1, kind="stable")[:, :k]      # (n_te, k)
    votes = np.eye(ytr.max() + 1, dtype=int)[ytr[nearest]].sum(axis=1)  # (n_te, C)
    return votes.argmax(axis=1)                                # (n_te,)


if __name__ == "__main__":
    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    ours = knn_predict(Xtr, ytr, Xte)
    ref = KNeighborsClassifier(5, algorithm="brute").fit(Xtr, ytr).predict(Xte)
    print(f"accuracy  tự viết={(ours == yte).mean():.3f}  sklearn={(ref == yte).mean():.3f}")
    print(f"số mẫu test dự đoán khác nhau: {(ours != ref).sum()}/{len(yte)}")
