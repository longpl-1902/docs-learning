"""Model mẫu cho cả chương: đoán "bản vẽ có phải sửa lại không" từ 5 đặc trưng số.

Dữ liệu là GIẢ LẬP. Vì tự sinh nên biết trước xác suất thật, từ đó tính được accuracy kỳ vọng
cao nhất có thể (xem ceiling trong drift.py). Đo trên một mẫu hữu hạn vẫn có thể nhỉnh hơn mức đó.

Chạy:  python code/ch08/train_model.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["kinh_nghiem_nam", "do_phuc_tap", "so_doi_tuong_nghin", "ngay_con_lai", "ty_le_yeu_cau_doi"]
N_TRAIN, N_TEST = 4000, 2000
TEST_SEED = 10_000  # mọi phiên bản chấm trên CÙNG một tập test thì mới so được


def true_prob(X, concept=False):
    """Xác suất thật P(phải sửa). concept=True đổi quan hệ: bản vẽ phức tạp lại ÍT phải sửa hơn."""
    he_so_phuc_tap = -0.55 if concept else 0.55
    z = (-0.8
         - 0.25 * (X["kinh_nghiem_nam"] - 5)
         + he_so_phuc_tap * (X["do_phuc_tap"] - 5)
         + 0.15 * (X["so_doi_tuong_nghin"] - 5)
         - 0.03 * (X["ngay_con_lai"] - 30)
         + 6.0 * (X["ty_le_yeu_cau_doi"] - 0.2))
    return 1 / (1 + np.exp(-np.asarray(z)))


def make_data(n, seed, shift=0.0, concept=False):
    """Trả về (X, y).

    shift: đẩy độ phức tạp và số đối tượng lên chừng đó độ lệch chuẩn (lệch đầu vào).
    concept: giữ nguyên phân phối X, đổi cách y phụ thuộc vào X (concept drift).
    """
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "kinh_nghiem_nam": rng.gamma(2.0, 2.5, n),
        "do_phuc_tap": np.clip(rng.normal(5 + 1.8 * shift, 1.8, n), 0, 10),
        "so_doi_tuong_nghin": rng.lognormal(1.5 + 0.5 * shift, 0.5, n),
        "ngay_con_lai": rng.uniform(1, 60, n),
        "ty_le_yeu_cau_doi": rng.beta(2, 8, n),
    })[FEATURES]
    y = (rng.random(n) < true_prob(X, concept)).astype(int)
    return X, y


def build_pipeline(C=1.0):
    # sklearn từ 1.10 bỏ dần C, dùng alpha = 1/C. Scaler nằm trong pipeline nên chỉ fit trên train.
    return Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(alpha=1 / C, max_iter=1000))])


def train(seed, C=1.0):
    """Trả về (pipeline, metrics). Metrics đo trên tập test cố định, tách khỏi train."""
    X, y = make_data(N_TRAIN, seed)
    model = build_pipeline(C).fit(X, y)
    Xte, yte = make_data(N_TEST, TEST_SEED)
    p = model.predict_proba(Xte)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(yte, p > 0.5)),
        "roc_auc": float(roc_auc_score(yte, p)),
        "brier": float(brier_score_loss(yte, p)),
    }
    return model, metrics


def main():
    model, metrics = train(0)
    Xte, yte = make_data(N_TEST, TEST_SEED)
    that = true_prob(Xte)
    print(f"Dữ liệu GIẢ LẬP: train {N_TRAIN}, test {N_TEST}, tỷ lệ phải sửa {yte.mean():.3f}")
    print(f"accuracy={metrics['accuracy']:.4f}  roc_auc={metrics['roc_auc']:.4f}  brier={metrics['brier']:.4f}")
    print(f"mốc so sánh: đoán theo xác suất thật accuracy={accuracy_score(yte, that > 0.5):.4f}, "
          f"luôn đoán 'không sửa' accuracy={1 - yte.mean():.4f}")


if __name__ == "__main__":
    main()
