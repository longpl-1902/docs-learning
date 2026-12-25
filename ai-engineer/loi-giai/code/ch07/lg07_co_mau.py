"""Bài 5: cỡ mẫu để thấy chênh 4 điểm khi hai hệ bất đồng 12%, kiểm bằng mô phỏng.

Chạy:  python loi-giai/code/ch07/lg07_co_mau.py
"""
from math import sqrt

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch07"))

from eval_stats import paired_sample_size, simulated_power


def power_by_loop(n, disagree=0.12, delta=0.04, trials=4000, seed=1):
    """Mô phỏng viết dài: mỗi câu rơi vào 'chỉ mới đúng', 'chỉ cũ đúng' hoặc 'như nhau'."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(trials):
        u = rng.random(n)
        new_only = np.sum(u < (disagree + delta) / 2)
        old_only = np.sum(u < disagree) - new_only
        if new_only + old_only:
            hits += abs(new_only - old_only) / sqrt(new_only + old_only) > 1.96
    return hits / trials


def main():
    n = paired_sample_size(0.12, 0.04)
    print(f"công thức: {n} câu")
    for size in (150, n, 2 * n):
        print(f"n={size:4d}  lực z (vòng lặp) {power_by_loop(size):.1%}  "
              f"lực McNemar chính xác {simulated_power(size, 0.12, 0.04, exact=True):.1%}")


if __name__ == "__main__":
    main()
