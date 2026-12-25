"""Bài 6: phát hiện concept drift khi nhãn về trễ. Dữ liệu GIẢ LẬP, theo ngày.

Chạy:  python loi-giai/code/ch08/lg08_nhan_tre.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch08"))
from train_model import make_data, train

PER_DAY, DAYS, CHANGE_DAY = 200, 80, 30
WINDOW = 7  # số ngày dự đoán gộp lại để đo
MAX_DROP = 0.05  # thấp hơn mốc quá chừng này thì báo


def simulate(delay_pos=14, delay_neg=14):
    """Mỗi ngày: (đúng/sai từng dự đoán, ngày nhãn của từng dự đoán về)."""
    model, metrics = train(0)
    rng = np.random.default_rng(1)
    days = []
    for day in range(DAYS):
        X, y = make_data(PER_DAY, seed=2000 + day, concept=day >= CHANGE_DAY)
        delay = np.where(y == 1, delay_pos, delay_neg) + rng.integers(0, 3, PER_DAY)
        days.append((model.predict(X) == y, day + delay))
    return days, metrics["accuracy"]


def acc_theo_ngay_du_doan(days, today):
    """Cửa sổ WINDOW ngày dự đoán MỚI NHẤT mà mọi nhãn đã về. Trả về (ngày cuối, accuracy)."""
    done = [d for d in range(today + 1) if (days[d][1] <= today).all()]
    if len(done) < WINDOW:
        return None
    window = done[-WINDOW:]
    return window[-1], float(np.mean(np.concatenate([days[d][0] for d in window])))


def acc_theo_nhan_da_ve(days, today):
    """SAI: lấy WINDOW ngày dự đoán gần nhất, chấm những nhãn đã về, không chờ đủ."""
    recent = range(max(0, today - WINDOW + 1), today + 1)
    got = np.concatenate([days[d][0][days[d][1] <= today] for d in recent])
    return float(got.mean()) if len(got) else None


def first_alert(days, baseline, measure):
    for today in range(DAYS):
        value = measure(days, today)
        if value is not None and value < baseline - MAX_DROP:
            return today
    return None


def main():
    days, baseline = simulate()
    dung = lambda d, t: (r := acc_theo_ngay_du_doan(d, t)) and r[1]
    alert = first_alert(days, baseline, dung)
    print(f"Dữ liệu GIẢ LẬP: {PER_DAY} dự đoán mỗi ngày, quan hệ X -> y đổi từ ngày {CHANGE_DAY}.")
    print(f"mốc accuracy={baseline:.4f}, báo khi thấp hơn {baseline - MAX_DROP:.4f}, cửa sổ {WINDOW} ngày dự đoán")
    for today in (40, 46, 50, 55, 60):
        last, acc = acc_theo_ngay_du_doan(days, today)
        print(f"  hôm nay {today}: số mới nhất đủ nhãn là của ngày dự đoán tới {last}, accuracy={acc:.4f}")
    print(f"báo động lần đầu: ngày {alert}, trễ {alert - CHANGE_DAY} ngày sau khi đổi")

    days, baseline = simulate(delay_pos=2, delay_neg=14)
    print("\nNhãn 'phải sửa' về sau khoảng 2 ngày, nhãn 'không sửa' sau khoảng 14 ngày, chưa có drift:")
    today = CHANGE_DAY - 1
    print(f"  chờ đủ nhãn          : accuracy={acc_theo_ngay_du_doan(days, today)[1]:.4f}")
    print(f"  lấy nhãn nào có trước: accuracy={acc_theo_nhan_da_ve(days, today):.4f}")


if __name__ == "__main__":
    main()
