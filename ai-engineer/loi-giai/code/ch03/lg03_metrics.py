"""Bài 2: precision, recall, F1, ROC-AUC bằng NumPy.

Chạy:  python loi-giai/code/ch03/lg03_metrics.py
"""
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score


def precision_recall_f1(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp = np.sum(y & pred)
    p = tp / pred.sum() if pred.sum() else 0.0     # không báo dương lần nào thì quy ước 0
    r = tp / y.sum() if y.sum() else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return float(p), float(r), float(f1)


def roc_auc_pairs(y, score):
    """Đúng theo định nghĩa: so mọi cặp (dương, âm). Tốn n_dương x n_âm bộ nhớ."""
    y, score = np.asarray(y, bool), np.asarray(score)
    pos, neg = score[y], score[~y]
    return float((pos[:, None] > neg).mean() + 0.5 * (pos[:, None] == neg).mean())


def roc_auc(y, score):
    """Cùng kết quả với roc_auc_pairs, dùng hạng nên chỉ cần O(n log n)."""
    y = np.asarray(y, bool)
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2    # hạng trung bình của nhóm hòa, từ 1
    ranks = avg_rank[inverse]
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"AUC cần cả hai lớp, nhận {n_pos} dương và {n_neg} âm")
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    y = rng.random(1000) < 0.1
    score = np.round(rng.normal(size=1000) + 1.5 * y, 1)   # làm tròn để có nhiều điểm hòa
    pred = score >= 1.0
    ours = precision_recall_f1(y, pred)
    ref = precision_recall_fscore_support(y, pred, average="binary")[:3]
    print("tự viết: P={:.4f} R={:.4f} F1={:.4f}".format(*ours), f"AUC={roc_auc(y, score):.4f}")
    print(f"so mọi cặp: AUC={roc_auc_pairs(y, score):.4f}")
    print("sklearn: P={:.4f} R={:.4f} F1={:.4f}".format(*ref), f"AUC={roc_auc_score(y, score):.4f}")
