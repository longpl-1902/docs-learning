"""Bài 5: thêm Brier score vào gate. Brier càng THẤP càng tốt.

Chạy:  python loi-giai/code/ch08/lg08_brier.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch08"))
from gate import EVAL_SEED, N_EVAL, Finding, check
from train_model import make_data, train


def check_brier(y, p_old, p_new, max_increase=0.005):
    """Theo cặp. d = (lỗi bình phương cũ) - (mới): dương là bản mới tốt hơn.

    Đạt khi cận dưới của khoảng 95% của d lớn hơn -max_increase.
    """
    y, p_old, p_new = map(np.asarray, (y, p_old, p_new))
    d = (p_old - y) ** 2 - (p_new - y) ** 2
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    low, high = -d.mean() - half, -d.mean() + half  # đổi dấu để in theo "mức tăng Brier"
    detail = (f"mới - cũ = {-d.mean():+.4f}, khoảng 95% [{low:+.4f}, {high:+.4f}], "
              f"cần cận trên < {max_increase}, n={len(d)}")
    return Finding("brier", bool(high < max_increase), detail)


def qua_tu_tin(p, he_so=3.0):
    """Nhân logit: xác suất bị đẩy về 0 hoặc 1, còn phía của ngưỡng 0,5 giữ nguyên."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return 1 / (1 + np.exp(-he_so * np.log(p / (1 - p))))


def main():
    old, _ = train(0)
    new, _ = train(1)
    X, y = make_data(N_EVAL, EVAL_SEED)
    p_old, p_new = old.predict_proba(X)[:, 1], new.predict_proba(X)[:, 1]
    for title, p in (("train lại đúng cách", p_new), ("cùng model, xác suất quá tự tin", qua_tu_tin(p_new))):
        print(f"== {title}")
        for f in (check(y, p_old > 0.5, p > 0.5, {})[0], check_brier(y, p_old, p)):
            print(f"[{f.status}] {f.name}: {f.detail}")


if __name__ == "__main__":
    main()
