"""Bài 7: mẫu 200 lượt từ traffic có 2% lượt bị báo lỗi. Dữ liệu GIẢ LẬP.

Chạy:  python loi-giai/code/ch08/lg08_mau_200.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch08"))
from sampling import sample_traffic, uoc_luong_co_trong_so

N, N_FLAGGED, SIZE, REPEAT = 10_000, 200, 200, 500


def make_logs(seed=0):
    """Đúng 2% bị báo lỗi (tín hiệu có lúc ghi log). Nhóm đó đúng 40%, còn lại đúng 95%."""
    rng = np.random.default_rng(seed)
    return [{"nhom": "bao_loi" if i < N_FLAGGED else "binh_thuong", "noi_dung": f"Yêu cầu {i}",
             "dung": bool(rng.random() < (0.40 if i < N_FLAGGED else 0.95))} for i in range(N)]


def thu(logs, he_so, repeat=REPEAT):
    """Trả về (số ca báo lỗi trong mẫu, trung bình và độ lệch chuẩn của ước lượng, số ca sai thấy được)."""
    estimates, errors = [], []
    for seed in range(repeat):
        s = sample_traffic(logs, SIZE, {"bao_loi": he_so, "binh_thuong": 1}, seed)
        estimates.append(uoc_luong_co_trong_so(s))
        errors.append(sum(not r["dung"] for r in s))
    flagged = sum(r["nhom"] == "bao_loi" for r in s)
    return flagged, float(np.mean(estimates)), float(np.std(estimates)), float(np.mean(errors))


def main():
    logs = make_logs()
    print(f"Log GIẢ LẬP: {N} lượt, {N_FLAGGED} bị báo lỗi. Tỷ lệ đúng thật = {np.mean([r['dung'] for r in logs]):.4f}")
    print(f"Mẫu {SIZE} lượt, lặp {REPEAT} lần mỗi cách.")
    print(f"{'hệ số':>6}{'ca báo lỗi':>12}{'ước lượng':>11}{'độ lệch chuẩn':>15}{'ca sai để đọc':>15}")
    for he_so in (1, 3, 10, 49):
        flagged, mean, std, errors = thu(logs, he_so)
        print(f"{he_so:>6}{flagged:>12}{mean:>11.4f}{std:>15.4f}{errors:>15.1f}")


if __name__ == "__main__":
    main()
