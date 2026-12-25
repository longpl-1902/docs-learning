"""Bài 7: rò rỉ do thời gian (đặc trưng nhìn thấy tương lai) và test phát hiện.

Chạy:  python loi-giai/code/ch03/lg03_ro_ri_thoi_gian.py
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score


def causal_features(price):
    """Hàng t chỉ dùng price[0..t]."""
    X = np.full((len(price), 2), np.nan)
    for t in range(4, len(price)):
        X[t] = price[t - 4 : t + 1].mean() - price[t], price[t] - price[t - 1]
    return X


def leaky_features(price):
    """Trung bình trượt 'căn giữa' (như rolling(5, center=True)) lấy cả price[t+1], price[t+2]."""
    X = np.full((len(price), 2), np.nan)
    for t in range(2, len(price) - 2):
        X[t] = price[t - 2 : t + 3].mean() - price[t], price[t] - price[t - 1]
    return X


def uses_future(features, price, t):
    """Đổi mọi giá sau t, cả lên lẫn xuống. Đặc trưng tại hàng <= t đổi theo là có nhìn tương lai.

    True thì chắc chắn rò rỉ (với hàm tất định). False chưa chứng minh được là sạch.
    """
    before = features(price)[: t + 1]
    for delta in (1000.0, -1000.0):                # một chiều có thể không lật được dấu
        changed = price.copy()
        changed[t + 1 :] += delta
        if not np.array_equal(before, features(changed)[: t + 1], equal_nan=True):
            return True
    return False


def accuracy(features, price):
    X = features(price)[4:-2]
    y = (np.diff(price) > 0)[4:-1]                 # giá ngày mai có tăng không
    return cross_val_score(LogisticRegression(), X, y, cv=TimeSeriesSplit(5)).mean()


def make_price(n=1500, seed=0):
    """Bước ngẫu nhiên: không ai đoán được hướng ngày mai, accuracy đúng quanh 50%."""
    return np.cumsum(np.random.default_rng(seed).normal(size=n))


if __name__ == "__main__":
    price = make_price()
    moments = range(10, len(price) - 5, 10)        # nhiều mốc t, không chỉ một
    for name, f in [("đúng", causal_features), ("rò rỉ", leaky_features)]:
        hits = sum(uses_future(f, price, t) for t in moments)
        print(f"{name:5s}: accuracy={accuracy(f, price):.1%}  test báo ở {hits}/{len(moments)} mốc")
