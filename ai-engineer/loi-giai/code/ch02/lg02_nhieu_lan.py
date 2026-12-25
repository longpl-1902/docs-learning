"""Bài 7: hai model tốt như nhau, bao nhiêu lần CI 95% của hiệu không chứa 0?

Chạy:  python loi-giai/code/ch02/lg02_nhieu_lan.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch02"))
from bootstrap import bootstrap_ci  # noqa: E402


def false_alarms(trials, n=400, disagree=0.10, n_boot=10_000, seed=0):
    """Mỗi câu: hiệu B-A là -1 hoặc +1 với cùng xác suất disagree/2, còn lại 0."""
    rng = np.random.default_rng(seed)
    count = 0
    for t in range(trials):
        diff = rng.choice([-1, 0, 1], n, p=[disagree / 2, 1 - disagree, disagree / 2])
        _, lo, hi = bootstrap_ci(diff, n_boot=n_boot, seed=t)
        count += bool(lo > 0 or hi < 0)
    return count


if __name__ == "__main__":
    print(f"20 bộ test : {false_alarms(20)} lần khoảng tin cậy không chứa 0")
    k = false_alarms(1000, n_boot=1000, seed=1)
    print(f"1000 bộ test: {k} lần, tỷ lệ {k / 1000:.1%}")
