"""Hai kiểu rò rỉ dữ liệu tạo ra điểm số đẹp nhưng giả.

Chạy:  python code/ch03/leakage.py
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.pipeline import make_pipeline


def selection_leak(seed=0):
    """Nhãn hoàn toàn ngẫu nhiên: accuracy đúng phải quanh 50%."""
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(100, 5000)), rng.integers(0, 2, 100)
    cv = KFold(5, shuffle=True, random_state=0)
    X_leak = SelectKBest(f_classif, k=20).fit_transform(X, y)  # đã nhìn thấy nhãn của mọi fold
    wrong = cross_val_score(LogisticRegression(), X_leak, y, cv=cv).mean()
    right = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression()), X, y, cv=cv).mean()
    return wrong, right


def group_leak(seed=0):
    """Mỗi khách hàng có 10 dòng gần giống nhau; nhãn gắn với khách hàng, không gắn với đặc trưng."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(60), 10)
    X = rng.normal(size=(60, 8))[groups] + 0.1 * rng.normal(size=(600, 8))
    y = rng.integers(0, 2, 60)[groups]
    clf = RandomForestClassifier(50, random_state=0)
    wrong = cross_val_score(clf, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean()
    right = cross_val_score(clf, X, y, cv=GroupKFold(5), groups=groups).mean()
    return wrong, right


if __name__ == "__main__":
    a, b = np.mean([selection_leak(s) for s in range(5)], axis=0)
    print(f"Chọn đặc trưng trước khi chia: sai={a:.1%}  đúng={b:.1%}")
    a, b = np.mean([group_leak(s) for s in range(5)], axis=0)
    print(f"Chia theo dòng thay vì nhóm  : sai={a:.1%}  đúng={b:.1%}")
