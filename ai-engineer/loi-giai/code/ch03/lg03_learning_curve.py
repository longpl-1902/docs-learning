"""Bài 5: learning curve của hai model trên cùng dữ liệu.

Chạy:  python loi-giai/code/ch03/lg03_learning_curve.py
Hình lưu vào runs/ (Git bỏ qua).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.datasets import make_classification  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, learning_curve  # noqa: E402


def curves(model, X, y, sizes=(0.1, 0.2, 0.4, 0.7, 1.0)):
    """Trả về (số mẫu train, lỗi train, lỗi validation, độ lệch giữa các fold), lỗi = 1 - accuracy."""
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    n, train, valid = learning_curve(model, X, y, train_sizes=sizes, cv=cv, shuffle=True, random_state=0)
    return n, 1 - train.mean(axis=1), 1 - valid.mean(axis=1), valid.std(axis=1, ddof=1)


if __name__ == "__main__":
    X, y = make_classification(4000, 20, n_informative=8, class_sep=0.8, random_state=0)
    models = {
        "logistic": LogisticRegression(max_iter=1000),
        "random forest": RandomForestClassifier(50, random_state=0),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (name, model) in zip(axes, models.items()):
        n, train, valid, std = curves(model, X, y)
        print(name)
        for row in zip(n, train, valid, std):
            print("  n={:4d}  lỗi train={:.3f}  lỗi validation={:.3f} ± {:.3f}".format(*row))
        ax.plot(n, train, "o-", label="train")
        ax.plot(n, valid, "o-", label="validation")
        ax.set(title=name, xlabel="số mẫu train", ylabel="lỗi")
        ax.legend()
    out = Path(__file__).resolve().parents[3] / "runs"
    out.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "lg03_learning_curve.png", dpi=120)
    print("đã lưu runs/lg03_learning_curve.png")
