"""Bài 6: biểu đồ hiệu chỉnh và CalibratedClassifierCV.

Chạy:  python loi-giai/code/ch03/lg03_hieu_chinh.py
Hình lưu vào runs/ (Git bỏ qua).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV, calibration_curve  # noqa: E402
from sklearn.datasets import make_classification  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, log_loss  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

if __name__ == "__main__":
    X, y = make_classification(8000, 20, n_informative=8, class_sep=0.8, random_state=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, stratify=y, random_state=0)
    forest = RandomForestClassifier(50, random_state=0)
    models = {
        "logistic": LogisticRegression(max_iter=1000),
        "forest": forest,
        "forest + isotonic": CalibratedClassifierCV(forest, method="isotonic", cv=5),
        "forest + sigmoid": CalibratedClassifierCV(forest, method="sigmoid", cv=5),
    }
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "k:", label="hoàn hảo")
    for name, model in models.items():
        p = model.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        true_rate, predicted = calibration_curve(yte, p, n_bins=10, strategy="uniform")
        plt.plot(predicted, true_rate, "o-", label=name)
        # cùng cách chia nhóm với calibration_curve, để đếm số mẫu mỗi nhóm
        count = np.bincount(np.searchsorted(np.linspace(0, 1, 11)[1:-1], p), minlength=10)
        print(f"{name:18s} Brier={brier_score_loss(yte, p):.4f}  log loss={log_loss(yte, p):.4f}")
        print("    dự đoán:", " ".join(f"{a:4.2f}" for a in predicted))
        print("    thật   :", " ".join(f"{b:4.2f}" for b in true_rate))
        print("    số mẫu :", " ".join(f"{c:4d}" for c in count[count > 0]))
    out = Path(__file__).resolve().parents[3] / "runs"
    out.mkdir(exist_ok=True)
    plt.xlabel("xác suất dự đoán")
    plt.ylabel("tỷ lệ dương thật")
    plt.legend()
    plt.savefig(out / "lg03_hieu_chinh.png", dpi=120)
    print("đã lưu runs/lg03_hieu_chinh.png")
