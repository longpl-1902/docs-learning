"""Chọn ngưỡng theo chi phí nghiệp vụ, không mặc định 0.5.

Chạy:  python code/ch03/threshold.py
"""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

COST_FP, COST_FN = 1, 20  # báo nhầm tốn 1, bỏ sót tốn 20


def cost(y, p, t):
    pred = p >= t
    return COST_FP * np.sum(pred & (y == 0)) + COST_FN * np.sum(~pred & (y == 1))


if __name__ == "__main__":
    X, y = make_classification(20_000, 20, n_informative=5, weights=[0.97], class_sep=0.8, random_state=0)
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.5, stratify=y, random_state=0)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=0)
    m = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    pva, pte = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]

    grid = np.linspace(0.005, 0.95, 190)
    t = grid[np.argmin([cost(yva, pva, g) for g in grid])]  # chọn trên validation
    print(f"tỷ lệ dương={yte.mean():.1%}  accuracy nếu đoán toàn âm={1 - yte.mean():.1%}")
    print(f"ROC-AUC={roc_auc_score(yte, pte):.3f}  PR-AUC={average_precision_score(yte, pte):.3f}")
    for name, th in [("mặc định", 0.5), ("theo chi phí", t)]:
        pred = pte >= th
        tp = np.sum(pred & (yte == 1))
        print(f"{name:13s} ngưỡng={th:.3f}  precision={tp/max(pred.sum(),1):.2f}  "
              f"recall={tp/yte.sum():.2f}  chi phí={cost(yte, pte, th)}")
    print(f"ngưỡng lý thuyết = FP/(FP+FN) = {COST_FP/(COST_FP+COST_FN):.3f}")
